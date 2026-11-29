//! Integration tests for `/healthz`, `GET /batch`, `POST /batch`, and `PUT /batch`.

use std::{
    net::{Ipv4Addr, SocketAddr, SocketAddrV4, ToSocketAddrs},
    num::NonZeroU32,
    time::Duration,
};

use base64::{
    engine::general_purpose::{STANDARD, URL_SAFE_NO_PAD},
    Engine as _,
};
use bytes::Bytes;
use http::{Method, StatusCode};
use pkarr::{dht::ReportPolicy, Keypair, ResolvePolicy, SignedPacket, Timestamp};
use pkarr_relay::{ClientIdentityConfig, RateLimiterConfig, Relay, RequestCountQuota};
use serde_json::{json, Value};

fn signed_packet_with(keypair: &Keypair, value: &str, timestamp: Timestamp) -> SignedPacket {
    SignedPacket::builder()
        .timestamp(timestamp)
        .txt("_test".try_into().unwrap(), value.try_into().unwrap(), 300)
        .sign(keypair)
        .unwrap()
}

fn bootstrap_v4<T: ToSocketAddrs>(bootstrap: &[T]) -> Vec<SocketAddrV4> {
    bootstrap
        .iter()
        .flat_map(|addr| addr.to_socket_addrs().unwrap())
        .filter_map(|addr| match addr {
            SocketAddr::V4(v4) => Some(v4),
            SocketAddr::V6(_) => None,
        })
        .collect()
}

async fn read_json(response: reqwest::Response) -> Value {
    let bytes = response.bytes().await.unwrap();
    serde_json::from_slice(&bytes).unwrap()
}

#[tokio::test]
async fn healthz_reports_capabilities_and_configured_max_batch_keys() {
    let relay = Relay::run_test::<SocketAddrV4>(&[]).await.unwrap();
    let client = reqwest::Client::new();

    let res = client
        .get(relay.local_url().join("healthz?probe=1").unwrap())
        .send()
        .await
        .unwrap();
    assert_eq!(res.status(), StatusCode::OK);
    assert_eq!(res.headers()["content-type"], "application/json");
    assert_eq!(res.headers()["cache-control"], "no-store");
    assert_eq!(res.headers()["x-content-type-options"], "nosniff");

    let body = read_json(res).await;
    assert_eq!(
        body,
        json!({
            "ok": true,
            "capabilities": {
                "batchGet": true,
                "batchPut": true,
                "pushWs": false,
                "pushSse": false,
                "maxBatchKeys": 64,
            }
        })
    );

    let head = client
        .head(relay.local_url().join("healthz").unwrap())
        .send()
        .await
        .unwrap();
    assert_eq!(head.status(), StatusCode::OK);
    assert!(head.bytes().await.unwrap().is_empty());
    relay.shutdown();

    let storage = std::env::temp_dir().join(format!("pkarr-batch-healthz-{}", Timestamp::now()));
    let mut builder = Relay::builder();
    builder
        .http_port(0)
        .max_batch_keys(16)
        .disable_rate_limiter()
        .storage(storage)
        .dht(|dht| {
            dht.bind_address = Some(Ipv4Addr::LOCALHOST);
            dht
        });
    let custom_relay = unsafe { builder.run().await.unwrap() };
    let custom_res = client
        .get(format!(
            "http://127.0.0.1:{}/healthz",
            custom_relay.relay_address().port()
        ))
        .send()
        .await
        .unwrap();
    let custom_body = read_json(custom_res).await;
    assert_eq!(custom_body["capabilities"]["maxBatchKeys"], json!(16));
    custom_relay.shutdown();
}

#[tokio::test]
async fn batch_get_resolves_cached_and_dht_packets_with_dedup_and_null_misses() {
    let testnet = mainline::Testnet::builder(3).build().unwrap();
    let relay = Relay::run_test(&testnet.bootstrap).await.unwrap();
    let http = reqwest::Client::new();

    let dht_publisher = pkarr::Client::builder()
        .no_default_network()
        .dht(|dht| {
            dht.bootstrap = Some(bootstrap_v4(&testnet.bootstrap));
            dht.bind_address = Some(Ipv4Addr::LOCALHOST);
            dht
        })
        .build()
        .unwrap();

    let kp_cached = Keypair::random();
    let kp_dht_only = Keypair::random();
    let kp_missing = Keypair::random();
    let now = Timestamp::now();

    let pkt_cached = signed_packet_with(&kp_cached, "cached-v1", now);
    let pkt_dht = signed_packet_with(&kp_dht_only, "dht-v1", now);

    // Seed kp_cached via relay PUT /:key and publish kp_dht_only directly to the DHT.
    let put_res = http
        .put(relay.local_url().join(&kp_cached.to_z32()).unwrap())
        .body(pkt_cached.to_relay_payload())
        .send()
        .await
        .unwrap();
    assert_eq!(put_res.status(), StatusCode::NO_CONTENT);
    dht_publisher.publish(&pkt_dht).await.unwrap();

    // POST /batch using CORS-simple text/plain Content-Type and a duplicate key.
    let post_res = http
        .post(relay.local_url().join("batch").unwrap())
        .header("content-type", "text/plain")
        .body(
            json!({
                "keys": [
                    kp_cached.to_z32(),
                    kp_cached.to_z32(),
                    kp_dht_only.to_z32(),
                    kp_missing.to_z32(),
                ]
            })
            .to_string(),
        )
        .send()
        .await
        .unwrap();
    assert_eq!(post_res.status(), StatusCode::OK);
    let post_body = read_json(post_res).await;
    assert!(post_body.get("errors").is_none());

    let packets = post_body["packets"].as_object().unwrap();
    assert_eq!(packets.len(), 3);
    assert_eq!(
        packets[&kp_cached.to_z32()],
        Value::String(STANDARD.encode(pkt_cached.to_relay_payload()))
    );
    assert_eq!(
        packets[&kp_dht_only.to_z32()],
        Value::String(STANDARD.encode(pkt_dht.to_relay_payload()))
    );
    assert_eq!(packets[&kp_missing.to_z32()], Value::Null);

    // Round-trip base64 payload verification with SignedPacket::from_relay_payload.
    let decoded = STANDARD
        .decode(packets[&kp_dht_only.to_z32()].as_str().unwrap())
        .unwrap();
    let verified =
        SignedPacket::from_relay_payload(&kp_dht_only.public_key(), &Bytes::from(decoded)).unwrap();
    assert!(verified.is_same_as(&pkt_dht));

    // GET /batch?keys=...
    let get_url = relay
        .local_url()
        .join(&format!(
            "batch?keys={},{}",
            kp_cached.to_z32(),
            kp_missing.to_z32()
        ))
        .unwrap();
    let get_res = http.get(get_url).send().await.unwrap();
    assert_eq!(get_res.status(), StatusCode::OK);
    let get_body = read_json(get_res).await;
    assert_eq!(
        get_body["packets"][kp_cached.to_z32()],
        Value::String(STANDARD.encode(pkt_cached.to_relay_payload()))
    );
    assert_eq!(get_body["packets"][kp_missing.to_z32()], Value::Null);

    relay.shutdown();
}

#[tokio::test]
async fn batch_get_respects_cache_first_cache_only_and_network_only_policies() {
    let testnet = mainline::Testnet::builder(3).build().unwrap();
    let relay = Relay::run_test(&testnet.bootstrap).await.unwrap();
    let http = reqwest::Client::new();

    let dht_publisher = pkarr::Client::builder()
        .no_default_network()
        .dht(|dht| {
            dht.bootstrap = Some(bootstrap_v4(&testnet.bootstrap));
            dht.bind_address = Some(Ipv4Addr::LOCALHOST);
            dht
        })
        .build()
        .unwrap();

    let kp = Keypair::random();
    let kp_uncached = Keypair::random();
    let t1 = Timestamp::now();
    let t2 = Timestamp::from(t1.as_u64() + 10_000_000);

    let pkt_v1 = signed_packet_with(&kp, "v1", t1);
    let pkt_v2 = signed_packet_with(&kp, "v2", t2);
    let pkt_uncached = signed_packet_with(&kp_uncached, "dht-only", t1);

    http.put(relay.local_url().join(&kp.to_z32()).unwrap())
        .body(pkt_v1.to_relay_payload())
        .send()
        .await
        .unwrap();

    // Publish newer v2 and uncached key directly to DHT without updating the relay cache.
    dht_publisher.publish(&pkt_v2).await.unwrap();
    dht_publisher.publish(&pkt_uncached).await.unwrap();

    // CacheOnly returns v1 for kp and null for kp_uncached without touching the DHT.
    let cache_only = read_json(
        http.post(relay.local_url().join("batch").unwrap())
            .header("content-type", "application/json")
            .body(
                json!({
                    "keys": [kp.to_z32(), kp_uncached.to_z32()],
                    "policy": "CacheOnly",
                })
                .to_string(),
            )
            .send()
            .await
            .unwrap(),
    )
    .await;
    assert_eq!(
        cache_only["packets"][kp.to_z32()],
        Value::String(STANDARD.encode(pkt_v1.to_relay_payload()))
    );
    assert_eq!(cache_only["packets"][kp_uncached.to_z32()], Value::Null);

    // CacheFirst still serves fresh cached v1.
    let cache_first = read_json(
        http.post(relay.local_url().join("batch").unwrap())
            .header("content-type", "application/json")
            .body(
                json!({
                    "keys": [kp.to_z32()],
                    "policy": "CacheFirst",
                })
                .to_string(),
            )
            .send()
            .await
            .unwrap(),
    )
    .await;
    assert_eq!(
        cache_first["packets"][kp.to_z32()],
        Value::String(STANDARD.encode(pkt_v1.to_relay_payload()))
    );

    // NetworkOnly bypasses local cache, fetches v2 from the DHT, and refreshes the cache.
    let net_only = read_json(
        http.post(relay.local_url().join("batch").unwrap())
            .header("content-type", "application/json")
            .body(
                json!({
                    "keys": [kp.to_z32()],
                    "policy": "NetworkOnly",
                })
                .to_string(),
            )
            .send()
            .await
            .unwrap(),
    )
    .await;
    assert_eq!(
        net_only["packets"][kp.to_z32()],
        Value::String(STANDARD.encode(pkt_v2.to_relay_payload()))
    );

    // Subsequent CacheOnly now returns v2.
    let after_refresh = read_json(
        http.get(
            relay
                .local_url()
                .join(&format!("batch?keys={}&policy=CacheOnly", kp.to_z32()))
                .unwrap(),
        )
        .send()
        .await
        .unwrap(),
    )
    .await;
    assert_eq!(
        after_refresh["packets"][kp.to_z32()],
        Value::String(STANDARD.encode(pkt_v2.to_relay_payload()))
    );

    relay.shutdown();
}

#[tokio::test]
async fn batch_get_resolves_25_cached_keys_in_one_call_under_default_burst_and_preserves_dht_quota()
{
    let testnet = mainline::Testnet::builder(3).build().unwrap();
    let storage = std::env::temp_dir().join(format!("pkarr-batch-rl-{}", Timestamp::now()));
    let mut builder = Relay::builder();
    builder
        .http_port(0)
        .storage(storage)
        .report_policy(ReportPolicy::testnet())
        .request_timeout(Duration::from_millis(150))
        .client_identity(ClientIdentityConfig::HttpHeader {
            header: "X-Real-IP".into(),
            trusted_proxies: vec!["127.0.0.1/32".parse().unwrap()],
        })
        .rate_limiter_config(RateLimiterConfig {
            quota: "2r/s".parse::<RequestCountQuota>().unwrap(),
            burst: NonZeroU32::new(10),
            dht_quota: "60r/s".parse::<RequestCountQuota>().unwrap(),
            dht_burst: NonZeroU32::new(200),
            user_dht_quota: "1r/h".parse::<RequestCountQuota>().unwrap(),
            user_dht_burst: NonZeroU32::new(1),
        })
        .dht(|dht| {
            dht.bootstrap = Some(bootstrap_v4(&testnet.bootstrap));
            dht.bind_address = Some(Ipv4Addr::LOCALHOST);
            dht.server_mode = true;
            dht
        });

    let relay = unsafe { builder.run().await.unwrap() };
    let base = format!("http://127.0.0.1:{}", relay.relay_address().port());
    let http = reqwest::Client::new();
    let now = Timestamp::now();

    // Seed 25 distinct keys in the relay cache using 25 separate publisher client IPs.
    let mut seeded = Vec::with_capacity(25);
    for idx in 1..=25u8 {
        let kp = Keypair::random();
        let pkt = signed_packet_with(&kp, &format!("contact-{idx}"), now);
        let res = http
            .put(format!("{base}/{}", kp.to_z32()))
            .header("x-real-ip", format!("198.51.100.{idx}"))
            .body(pkt.to_relay_payload())
            .send()
            .await
            .unwrap();
        assert_eq!(res.status(), StatusCode::NO_CONTENT);
        seeded.push((kp.to_z32(), STANDARD.encode(pkt.to_relay_payload())));
    }

    // A fresh reader IP with burst=10 and user_dht_burst=1 resolves all 25 cached keys in 1 request.
    let reader_ip = "203.0.113.99";
    let key_list: Vec<String> = seeded.iter().map(|(k, _)| k.clone()).collect();
    let batch_res = http
        .post(format!("{base}/batch"))
        .header("x-real-ip", reader_ip)
        .header("content-type", "application/json")
        .body(json!({ "keys": key_list }).to_string())
        .send()
        .await
        .unwrap();
    assert_eq!(batch_res.status(), StatusCode::OK);
    let batch_body = read_json(batch_res).await;
    for (z32, expected_b64) in &seeded {
        assert_eq!(&batch_body["packets"][z32], expected_b64);
    }

    // Because all 25 hits came from cache, reader_ip still has its 1 user_dht_burst token available.
    let uncached_a = Keypair::random().to_z32();
    let uncached_b = Keypair::random().to_z32();
    let mixed_res = http
        .post(format!("{base}/batch"))
        .header("x-real-ip", reader_ip)
        .header("content-type", "application/json")
        .body(
            json!({
                "keys": [seeded[0].0, uncached_a, uncached_b],
            })
            .to_string(),
        )
        .send()
        .await
        .unwrap();
    assert_eq!(mixed_res.status(), StatusCode::OK);
    let mixed_body = read_json(mixed_res).await;
    assert_eq!(mixed_body["packets"][&seeded[0].0], seeded[0].1);

    // Exactly one of the two uncached misses consumed the single user_dht_burst token and returned null;
    // the second miss hit user_dht_quota and is reported in `errors` rather than as `null`.
    let a_null = mixed_body["packets"].get(&uncached_a) == Some(&Value::Null);
    let b_null = mixed_body["packets"].get(&uncached_b) == Some(&Value::Null);
    assert_ne!(a_null, b_null);
    let throttled_key = if a_null { &uncached_b } else { &uncached_a };
    assert!(mixed_body["packets"].get(throttled_key).is_none());
    assert_eq!(mixed_body["errors"][throttled_key], "upstream_overloaded");

    // A batch where every requested key hits user_dht_quota returns HTTP 429.
    let all_throttled = http
        .post(format!("{base}/batch"))
        .header("x-real-ip", reader_ip)
        .header("content-type", "application/json")
        .body(json!({ "keys": [Keypair::random().to_z32()] }).to_string())
        .send()
        .await
        .unwrap();
    assert_eq!(all_throttled.status(), StatusCode::TOO_MANY_REQUESTS);

    relay.shutdown();
}

#[tokio::test]
async fn batch_put_publishes_valid_packets_and_reports_per_key_validation_or_stale_statuses() {
    let testnet = mainline::Testnet::builder(3).build().unwrap();
    let relay = Relay::run_test(&testnet.bootstrap).await.unwrap();
    let http = reqwest::Client::new();

    let dht_reader = pkarr::Client::builder()
        .no_default_network()
        .dht(|dht| {
            dht.bootstrap = Some(bootstrap_v4(&testnet.bootstrap));
            dht.bind_address = Some(Ipv4Addr::LOCALHOST);
            dht
        })
        .build()
        .unwrap();

    let now = Timestamp::now();
    let kp_std = Keypair::random();
    let kp_url = Keypair::random();
    let kp_stale = Keypair::random();
    let kp_bad_sig = Keypair::random();
    let kp_bad_b64 = Keypair::random();
    let kp_short = Keypair::random();
    let kp_cond = Keypair::random();

    let pkt_std = signed_packet_with(&kp_std, "std-b64", now);
    let pkt_url = signed_packet_with(&kp_url, "url-b64", now);
    let pkt_fresh = signed_packet_with(&kp_stale, "newer", Timestamp::from(now.as_u64() + 50_000));
    let pkt_stale = signed_packet_with(&kp_stale, "older", now);
    let pkt_cond = signed_packet_with(&kp_cond, "cond", now);

    let mut tampered_bytes = pkt_std.to_relay_payload().to_vec();
    tampered_bytes[0] ^= 0xff;

    // Seed kp_stale with a newer timestamp first.
    let seed = http
        .put(relay.local_url().join(&kp_stale.to_z32()).unwrap())
        .body(pkt_fresh.to_relay_payload())
        .send()
        .await
        .unwrap();
    assert_eq!(seed.status(), StatusCode::NO_CONTENT);

    let res = http
        .put(relay.local_url().join("batch").unwrap())
        .header("content-type", "application/json")
        .body(
            json!({
                "packets": {
                    kp_std.to_z32(): STANDARD.encode(pkt_std.to_relay_payload()),
                    kp_url.to_z32(): URL_SAFE_NO_PAD.encode(pkt_url.to_relay_payload()),
                    kp_stale.to_z32(): STANDARD.encode(pkt_stale.to_relay_payload()),
                    kp_bad_sig.to_z32(): STANDARD.encode(&tampered_bytes),
                    kp_bad_b64.to_z32(): "!!!not-base64!!!",
                    kp_short.to_z32(): STANDARD.encode([0u8; 40]),
                    kp_cond.to_z32(): STANDARD.encode(pkt_cond.to_relay_payload()),
                    "__proto__": "AAAA",
                },
                "conditions": {
                    kp_cond.to_z32(): "999",
                }
            })
            .to_string(),
        )
        .send()
        .await
        .unwrap();
    assert_eq!(res.status(), StatusCode::OK);
    let body = read_json(res).await;
    let results = &body["results"];

    assert_eq!(
        results[kp_std.to_z32()],
        json!({ "status": "ok", "seq": pkt_std.timestamp().as_u64().to_string() })
    );
    assert_eq!(
        results[kp_url.to_z32()],
        json!({ "status": "ok", "seq": pkt_url.timestamp().as_u64().to_string() })
    );
    assert_eq!(results[kp_stale.to_z32()], json!({ "status": "stale" }));
    assert_eq!(
        results[kp_bad_sig.to_z32()]["status"],
        json!("invalid_signature")
    );
    assert_eq!(
        results[kp_bad_b64.to_z32()]["status"],
        json!("invalid_packet")
    );
    assert_eq!(
        results[kp_short.to_z32()]["status"],
        json!("packet_too_short")
    );
    assert_eq!(
        results[kp_cond.to_z32()],
        json!({ "status": "precondition_failed" })
    );
    assert_eq!(results["__proto__"]["status"], json!("invalid_key"));

    // Verify published packets reached both the relay cache and the Mainline DHT.
    let resolved_std = dht_reader
        .resolve(&kp_std.public_key(), ResolvePolicy::NetworkOnly)
        .await
        .unwrap();
    assert!(resolved_std.is_same_as(&pkt_std));
    let resolved_url = dht_reader
        .resolve(&kp_url.public_key(), ResolvePolicy::NetworkOnly)
        .await
        .unwrap();
    assert!(resolved_url.is_same_as(&pkt_url));

    // Conditional update with matching If-Match sequence succeeds.
    let pkt_std_v2 = signed_packet_with(
        &kp_std,
        "std-b64-v2",
        Timestamp::from(now.as_u64() + 100_000),
    );
    let cas_ok = read_json(
        http.put(relay.local_url().join("batch").unwrap())
            .header("content-type", "application/json")
            .body(
                json!({
                    "packets": {
                        kp_std.to_z32(): STANDARD.encode(pkt_std_v2.to_relay_payload()),
                    },
                    "conditions": {
                        kp_std.to_z32(): pkt_std.timestamp().as_u64().to_string(),
                    }
                })
                .to_string(),
            )
            .send()
            .await
            .unwrap(),
    )
    .await;
    assert_eq!(
        cas_ok["results"][kp_std.to_z32()],
        json!({ "status": "ok", "seq": pkt_std_v2.timestamp().as_u64().to_string() })
    );

    relay.shutdown();
}

#[tokio::test]
async fn batch_enforces_input_bounds_body_limits_single_put_limit_and_cors_preflight() {
    let testnet = mainline::Testnet::builder(2).build().unwrap();
    let storage = std::env::temp_dir().join(format!("pkarr-batch-bounds-{}", Timestamp::now()));
    let mut builder = Relay::builder();
    builder
        .http_port(0)
        .max_batch_keys(2)
        .disable_rate_limiter()
        .storage(storage)
        .report_policy(ReportPolicy::testnet())
        .request_timeout(Duration::from_millis(100))
        .dht(|dht| {
            dht.bootstrap = Some(bootstrap_v4(&testnet.bootstrap));
            dht.bind_address = Some(Ipv4Addr::LOCALHOST);
            dht.server_mode = true;
            dht
        });

    let relay = unsafe { builder.run().await.unwrap() };
    let base = format!("http://127.0.0.1:{}", relay.relay_address().port());
    let http = reqwest::Client::new();

    // Empty and > max_batch_keys (2) return 400 with structured maxBatchKeys cap.
    for payload in [
        json!({ "keys": [] }),
        json!({
            "keys": [
                Keypair::random().to_z32(),
                Keypair::random().to_z32(),
                Keypair::random().to_z32(),
            ]
        }),
    ] {
        let res = http
            .post(format!("{base}/batch"))
            .header("content-type", "application/json")
            .body(payload.to_string())
            .send()
            .await
            .unwrap();
        assert_eq!(res.status(), StatusCode::BAD_REQUEST);
        let body = read_json(res).await;
        assert_eq!(body["maxBatchKeys"], json!(2));
        assert_eq!(body["error"], json!("Batch size must be between 1 and 2"));
    }

    // Duplicate keys in raw PUT /batch JSON cannot smuggle more than max_batch_keys entries.
    let dup_key = Keypair::random().to_z32();
    let raw_dup_json =
        format!(r#"{{"packets":{{"{dup_key}":"AAAA","{dup_key}":"AAAA","{dup_key}":"AAAA"}}}}"#);
    let dup_res = http
        .put(format!("{base}/batch"))
        .header("content-type", "application/json")
        .body(raw_dup_json)
        .send()
        .await
        .unwrap();
    assert_eq!(dup_res.status(), StatusCode::BAD_REQUEST);

    // Malformed z32 key in POST /batch and GET /batch returns 400.
    let bad_post = http
        .post(format!("{base}/batch"))
        .header("content-type", "application/json")
        .body(json!({ "keys": ["not-a-valid-z32-key"] }).to_string())
        .send()
        .await
        .unwrap();
    assert_eq!(bad_post.status(), StatusCode::BAD_REQUEST);

    let bad_get = http
        .get(format!("{base}/batch?keys=not-a-valid-z32-key"))
        .send()
        .await
        .unwrap();
    assert_eq!(bad_get.status(), StatusCode::BAD_REQUEST);

    // Oversized body on /batch (> 2 * 2048 + 4096 = 8192 bytes) returns 413 Payload Too Large.
    let oversized_batch = format!(r#"{{"padding":"{}"}}"#, "x".repeat(9_000));
    let batch_413 = http
        .post(format!("{base}/batch"))
        .header("content-type", "application/json")
        .body(oversized_batch)
        .send()
        .await
        .unwrap();
    assert_eq!(batch_413.status(), StatusCode::PAYLOAD_TOO_LARGE);

    // Single PUT /:key still enforces its tight 1104-byte DefaultBodyLimit (returns 413),
    // while PUT /batch accepts a multi-packet payload larger than 1104 bytes.
    let single_413 = http
        .put(format!("{base}/{}", Keypair::random().to_z32()))
        .body(vec![0u8; 1105])
        .send()
        .await
        .unwrap();
    assert_eq!(single_413.status(), StatusCode::PAYLOAD_TOO_LARGE);

    let big_txt = "v".repeat(240);
    let kp1 = Keypair::random();
    let kp2 = Keypair::random();
    let p1 = SignedPacket::builder()
        .txt(
            "_a".try_into().unwrap(),
            big_txt.as_str().try_into().unwrap(),
            300,
        )
        .txt(
            "_b".try_into().unwrap(),
            big_txt.as_str().try_into().unwrap(),
            300,
        )
        .sign(&kp1)
        .unwrap();
    let p2 = SignedPacket::builder()
        .txt(
            "_a".try_into().unwrap(),
            big_txt.as_str().try_into().unwrap(),
            300,
        )
        .txt(
            "_b".try_into().unwrap(),
            big_txt.as_str().try_into().unwrap(),
            300,
        )
        .sign(&kp2)
        .unwrap();
    let two_pkt_body = json!({
        "packets": {
            kp1.to_z32(): STANDARD.encode(p1.to_relay_payload()),
            kp2.to_z32(): STANDARD.encode(p2.to_relay_payload()),
        }
    })
    .to_string();
    assert!(two_pkt_body.len() > 1104);
    let batch_ok = http
        .put(format!("{base}/batch"))
        .header("content-type", "application/json")
        .body(two_pkt_body)
        .send()
        .await
        .unwrap();
    assert_eq!(batch_ok.status(), StatusCode::OK);

    // CORS preflight OPTIONS /batch allows POST, Content-Type, and If-Match.
    let preflight = http
        .request(Method::OPTIONS, format!("{base}/batch"))
        .header("Origin", "https://app.example")
        .header("Access-Control-Request-Method", "POST")
        .header("Access-Control-Request-Headers", "content-type, if-match")
        .send()
        .await
        .unwrap();
    assert_eq!(preflight.status(), StatusCode::OK);
    assert_eq!(
        preflight.headers()["access-control-allow-origin"],
        "https://app.example"
    );
    let allow_methods = preflight.headers()["access-control-allow-methods"]
        .to_str()
        .unwrap()
        .to_ascii_uppercase();
    assert!(allow_methods.contains("POST"));
    let allow_headers = preflight.headers()["access-control-allow-headers"]
        .to_str()
        .unwrap()
        .to_ascii_lowercase();
    assert!(allow_headers.contains("content-type"));
    assert!(allow_headers.contains("if-match"));

    relay.shutdown();
}

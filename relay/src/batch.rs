//! Batch resolve (`GET /batch`, `POST /batch`), batch publish (`PUT /batch`),
//! and capability discovery (`GET /healthz`) handlers.

use std::collections::HashSet;
use std::fmt;

use axum::{
    extract::{
        rejection::{BytesRejection, QueryRejection},
        Extension, Query, State,
    },
    http::{header, HeaderMap, HeaderValue, StatusCode},
    response::{IntoResponse, Response},
};
use base64::{
    engine::general_purpose::{STANDARD, STANDARD_NO_PAD},
    Engine as _,
};
use bytes::Bytes;
use pkarr::{errors::SignedPacketVerifyError, PublicKey, ResolvePolicy, SignedPacket};
use serde::{
    de::{MapAccess, Visitor},
    Deserialize, Deserializer, Serialize,
};
use tokio::task::JoinSet;

use crate::real_ip::RealIp;
use crate::AppState;

/// Maximum concurrent in-flight DHT operations spawned by a single `/batch` request.
const MAX_BATCH_DHT_CONCURRENCY: usize = 8;
/// Canonical z-base32 string length for an Ed25519 public key.
const Z32_PUBLIC_KEY_LEN: usize = 52;
/// Smallest valid relay payload: 64-byte signature + 8-byte timestamp + 12-byte DNS header.
const RELAY_PAYLOAD_MIN_BYTES: usize = 64 + 8 + 12;
/// Largest valid relay payload: 64-byte signature + 8-byte timestamp + 1000-byte DNS packet.
const RELAY_PAYLOAD_MAX_BYTES: usize = 64 + 8 + 1000;

/// Health check and static capability discovery response (`GET /healthz`).
pub async fn healthz(State(state): State<AppState>) -> Response {
    let body = HealthzResponse {
        ok: true,
        capabilities: Capabilities {
            batch_get: true,
            batch_put: true,
            push_ws: false,
            push_sse: false,
            max_batch_keys: state.max_batch_keys,
        },
    };
    json_response(StatusCode::OK, &body)
}

/// Resolve multiple Pkarr keys via query string (`GET /batch?keys=...`).
pub async fn batch_get(
    State(state): State<AppState>,
    query: Result<Query<BatchGetQuery>, QueryRejection>,
    real_ip: Option<Extension<RealIp>>,
) -> Response {
    let Query(query) = match query {
        Ok(query) => query,
        Err(rejection) => return json_error(StatusCode::BAD_REQUEST, &rejection.body_text()),
    };

    let policy = query.policy.unwrap_or(ResolvePolicy::CacheFirst);
    let raw_param = query.keys.as_deref().unwrap_or("");
    let raw_keys: Vec<&str> = raw_param
        .split(',')
        .map(str::trim)
        .filter(|segment| !segment.is_empty())
        .take(state.max_batch_keys.saturating_add(1))
        .collect();

    if raw_keys.is_empty() || raw_keys.len() > state.max_batch_keys {
        return batch_size_error(state.max_batch_keys);
    }

    let unique_keys = match validate_and_dedup_keys(raw_keys.into_iter()) {
        Ok(keys) => keys,
        Err(msg) => return json_error(StatusCode::BAD_REQUEST, msg),
    };

    let real_ip = real_ip.map(|extension| extension.0);
    execute_batch_get(&state, unique_keys, policy, real_ip).await
}

/// Resolve multiple Pkarr keys via JSON body (`POST /batch`).
///
/// Accepts any request `Content-Type` (including `application/json` and CORS-safelisted
/// `text/plain`) so browser clients can batch reads without an `OPTIONS` preflight.
pub async fn batch_post(
    State(state): State<AppState>,
    query: Result<Query<BatchPostQuery>, QueryRejection>,
    real_ip: Option<Extension<RealIp>>,
    body: Result<Bytes, BytesRejection>,
) -> Response {
    let Query(query) = match query {
        Ok(query) => query,
        Err(rejection) => return json_error(StatusCode::BAD_REQUEST, &rejection.body_text()),
    };

    let body = match body {
        Ok(body) => body,
        Err(rejection) => return body_rejection_response(rejection),
    };

    let parsed: serde_json::Value = match serde_json::from_slice(&body) {
        Ok(value) => value,
        Err(_) => return json_error(StatusCode::BAD_REQUEST, "Invalid JSON"),
    };

    let Some(obj) = parsed.as_object() else {
        return json_error(
            StatusCode::BAD_REQUEST,
            "Expected JSON object with keys array",
        );
    };

    let Some(raw_keys) = obj.get("keys").and_then(serde_json::Value::as_array) else {
        return json_error(
            StatusCode::BAD_REQUEST,
            "Expected JSON object with keys array",
        );
    };

    let body_policy = match obj.get("policy") {
        None | Some(serde_json::Value::Null) => None,
        Some(serde_json::Value::String(raw_policy)) => match raw_policy.parse::<ResolvePolicy>() {
            Ok(policy) => Some(policy),
            Err(_) => return json_error(StatusCode::BAD_REQUEST, "Invalid resolve policy"),
        },
        Some(_) => return json_error(StatusCode::BAD_REQUEST, "Invalid resolve policy"),
    };

    if raw_keys.is_empty() || raw_keys.len() > state.max_batch_keys {
        return batch_size_error(state.max_batch_keys);
    }

    let mut key_strs = Vec::with_capacity(raw_keys.len());
    for item in raw_keys {
        let Some(key_str) = item.as_str() else {
            return json_error(StatusCode::BAD_REQUEST, "Invalid public key");
        };
        key_strs.push(key_str);
    }

    let unique_keys = match validate_and_dedup_keys(key_strs.into_iter()) {
        Ok(keys) => keys,
        Err(msg) => return json_error(StatusCode::BAD_REQUEST, msg),
    };

    let policy = body_policy
        .or(query.policy)
        .unwrap_or(ResolvePolicy::CacheFirst);
    let real_ip = real_ip.map(|extension| extension.0);
    execute_batch_get(&state, unique_keys, policy, real_ip).await
}

/// Publish multiple signed Pkarr packets (`PUT /batch`).
pub async fn batch_put(
    State(state): State<AppState>,
    real_ip: Option<Extension<RealIp>>,
    body: Result<Bytes, BytesRejection>,
) -> Response {
    let body = match body {
        Ok(body) => body,
        Err(rejection) => return body_rejection_response(rejection),
    };

    let request: BatchPutWire = match serde_json::from_slice(&body) {
        Ok(req) => req,
        Err(err) if err.is_syntax() || err.is_eof() => {
            return json_error(StatusCode::BAD_REQUEST, "Invalid JSON");
        }
        Err(_) => {
            return json_error(
                StatusCode::BAD_REQUEST,
                "Expected JSON object with packets map",
            );
        }
    };

    let Some(packets) = request.packets else {
        return json_error(
            StatusCode::BAD_REQUEST,
            "Expected JSON object with packets map",
        );
    };

    let conditions = match request.conditions {
        None | Some(serde_json::Value::Null) => None,
        Some(serde_json::Value::Object(map)) => Some(map),
        Some(_) => {
            return json_error(
                StatusCode::BAD_REQUEST,
                "Expected conditions to be an object map",
            );
        }
    };

    let raw_entries = packets.0;
    if raw_entries.is_empty() || raw_entries.len() > state.max_batch_keys {
        return batch_size_error(state.max_batch_keys);
    }

    let deduped_entries = dedup_last_wins(raw_entries);
    let mut results = serde_json::Map::with_capacity(deduped_entries.len());
    let mut valid_entries: Vec<(String, SignedPacket)> = Vec::new();

    for (raw_key, raw_value) in deduped_entries {
        let Some(public_key) = parse_strict_z32_key(&raw_key) else {
            results.insert(raw_key, status_error("invalid_key", "Invalid public key"));
            continue;
        };

        let raw_cond = conditions.as_ref().and_then(|map| map.get(&raw_key));
        let if_match = match parse_if_match_condition(raw_cond) {
            Ok(cond) => cond,
            Err(msg) => {
                results.insert(raw_key, status_error("invalid_condition", msg));
                continue;
            }
        };

        let Some(decoded_bytes) = raw_value.as_str().and_then(decode_base64_any) else {
            results.insert(
                raw_key,
                status_error("invalid_packet", "Invalid base64 packet"),
            );
            continue;
        };

        if decoded_bytes.len() < RELAY_PAYLOAD_MIN_BYTES {
            results.insert(
                raw_key,
                status_error("packet_too_short", "Packet too short"),
            );
            continue;
        }
        if decoded_bytes.len() > RELAY_PAYLOAD_MAX_BYTES {
            results.insert(
                raw_key,
                status_error("packet_too_large", "Packet too large"),
            );
            continue;
        }

        let payload = Bytes::from(decoded_bytes);
        let signed_packet = match SignedPacket::from_relay_payload(&public_key, &payload) {
            Ok(packet) => packet,
            Err(SignedPacketVerifyError::SignatureError(_)) => {
                results.insert(
                    raw_key,
                    status_error("invalid_signature", "Invalid signature"),
                );
                continue;
            }
            Err(SignedPacketVerifyError::InvalidSignedPacketBytesLength(_)) => {
                results.insert(
                    raw_key,
                    status_error("packet_too_short", "Packet too short"),
                );
                continue;
            }
            Err(SignedPacketVerifyError::PacketTooLarge(_)) => {
                results.insert(
                    raw_key,
                    status_error("packet_too_large", "Packet too large"),
                );
                continue;
            }
            Err(SignedPacketVerifyError::PublicKeyError(_)) => {
                results.insert(raw_key, status_error("invalid_key", "Invalid public key"));
                continue;
            }
            Err(SignedPacketVerifyError::DnsError(err)) => {
                results.insert(raw_key, status_error("invalid_packet", &err.to_string()));
                continue;
            }
        };

        let cached = state.dht.peek_cached(&public_key);
        if !if_match.matches(cached.as_ref()) {
            results.insert(raw_key, status_only("precondition_failed"));
            continue;
        }
        if let Some(existing) = &cached {
            if existing.more_recent_than(&signed_packet) {
                results.insert(raw_key, status_only("stale"));
                continue;
            }
        }

        valid_entries.push((raw_key, signed_packet));
    }

    let real_ip = real_ip.map(|extension| extension.0);
    let candidate_count = valid_entries.len();
    let mut published_ok = 0usize;
    let mut rate_limited_count = 0usize;

    if !valid_entries.is_empty() {
        let mut iter = valid_entries.into_iter();
        let mut join_set = JoinSet::new();

        for (key_z32, packet) in iter.by_ref().take(MAX_BATCH_DHT_CONCURRENCY) {
            let dht = state.dht.clone();
            let ip = real_ip;
            join_set.spawn(async move {
                let seq = packet.timestamp().as_u64();
                let res = dht.publish(&packet, ip.as_ref()).await;
                (key_z32, seq, res)
            });
        }

        while let Some(joined) = join_set.join_next().await {
            if let Some((key_z32, packet)) = iter.next() {
                let dht = state.dht.clone();
                let ip = real_ip;
                join_set.spawn(async move {
                    let seq = packet.timestamp().as_u64();
                    let res = dht.publish(&packet, ip.as_ref()).await;
                    (key_z32, seq, res)
                });
            }

            match joined {
                Ok((key_z32, seq, Ok(_stored_on))) => {
                    published_ok += 1;
                    results.insert(key_z32, status_ok_with_seq(seq));
                }
                Ok((key_z32, _seq, Err(err))) if err.status() == StatusCode::CONFLICT => {
                    results.insert(key_z32, status_only("stale"));
                }
                Ok((key_z32, _seq, Err(err))) if err.status() == StatusCode::TOO_MANY_REQUESTS => {
                    rate_limited_count += 1;
                    results.insert(key_z32, status_error("error", "upstream_overloaded"));
                }
                Ok((key_z32, _seq, Err(_))) => {
                    results.insert(key_z32, status_error("error", "upstream_unavailable"));
                }
                Err(_) => {}
            }
        }
    }

    if candidate_count > 0 && published_ok == 0 && rate_limited_count == candidate_count {
        return json_error(
            StatusCode::TOO_MANY_REQUESTS,
            "Too many requests to DHT nodes",
        );
    }

    json_response(StatusCode::OK, &BatchPutResponse { results })
}

async fn execute_batch_get(
    state: &AppState,
    unique_keys: Vec<(String, PublicKey)>,
    policy: ResolvePolicy,
    real_ip: Option<RealIp>,
) -> Response {
    let mut packets = serde_json::Map::with_capacity(unique_keys.len());
    let mut errors = serde_json::Map::new();
    let mut misses = Vec::new();
    let mut resolved_count = 0usize;
    let mut rate_limited_count = 0usize;

    // Serve fresh local cache hits (and CacheOnly lookups) without touching DHT quota.
    for (key_z32, public_key) in unique_keys {
        match state.dht.resolve_local_if_fresh(&public_key, policy) {
            Some(Ok(packet)) => {
                resolved_count += 1;
                packets.insert(
                    key_z32,
                    serde_json::Value::String(STANDARD.encode(packet.to_relay_payload())),
                );
            }
            Some(Err(_not_found)) => {
                resolved_count += 1;
                packets.insert(key_z32, serde_json::Value::Null);
            }
            None => misses.push((key_z32, public_key)),
        }
    }

    if !misses.is_empty() {
        let mut iter = misses.into_iter();
        let mut join_set = JoinSet::new();

        for (key_z32, public_key) in iter.by_ref().take(MAX_BATCH_DHT_CONCURRENCY) {
            let dht = state.dht.clone();
            let ip = real_ip;
            join_set.spawn(async move {
                let res = dht.resolve_packet(&public_key, policy, ip.as_ref()).await;
                (key_z32, res)
            });
        }

        while let Some(joined) = join_set.join_next().await {
            if let Some((key_z32, public_key)) = iter.next() {
                let dht = state.dht.clone();
                let ip = real_ip;
                join_set.spawn(async move {
                    let res = dht.resolve_packet(&public_key, policy, ip.as_ref()).await;
                    (key_z32, res)
                });
            }

            match joined {
                Ok((key_z32, Ok(packet))) => {
                    resolved_count += 1;
                    packets.insert(
                        key_z32,
                        serde_json::Value::String(STANDARD.encode(packet.to_relay_payload())),
                    );
                }
                Ok((key_z32, Err(err))) if err.status() == StatusCode::NOT_FOUND => {
                    resolved_count += 1;
                    packets.insert(key_z32, serde_json::Value::Null);
                }
                Ok((key_z32, Err(err))) if err.status() == StatusCode::TOO_MANY_REQUESTS => {
                    rate_limited_count += 1;
                    errors.insert(
                        key_z32,
                        serde_json::Value::String("upstream_overloaded".to_string()),
                    );
                }
                Ok((key_z32, Err(_))) => {
                    errors.insert(
                        key_z32,
                        serde_json::Value::String("upstream_unavailable".to_string()),
                    );
                }
                Err(_) => {}
            }
        }
    }

    if resolved_count == 0 && !errors.is_empty() {
        if rate_limited_count == errors.len() {
            return json_error(
                StatusCode::TOO_MANY_REQUESTS,
                "Too many requests to DHT nodes",
            );
        }
        return json_error(StatusCode::SERVICE_UNAVAILABLE, "DHT unavailable");
    }

    let response = BatchGetResponse {
        packets,
        errors: if errors.is_empty() {
            None
        } else {
            Some(errors)
        },
    };
    json_response(StatusCode::OK, &response)
}

#[derive(Debug, Deserialize)]
pub struct BatchGetQuery {
    keys: Option<String>,
    policy: Option<ResolvePolicy>,
}

#[derive(Debug, Deserialize)]
pub struct BatchPostQuery {
    policy: Option<ResolvePolicy>,
}

#[derive(Debug, Serialize)]
struct HealthzResponse {
    ok: bool,
    capabilities: Capabilities,
}

#[derive(Debug, Serialize)]
#[serde(rename_all = "camelCase")]
struct Capabilities {
    batch_get: bool,
    batch_put: bool,
    push_ws: bool,
    push_sse: bool,
    max_batch_keys: usize,
}

#[derive(Debug, Serialize)]
struct BatchGetResponse {
    packets: serde_json::Map<String, serde_json::Value>,
    #[serde(skip_serializing_if = "Option::is_none")]
    errors: Option<serde_json::Map<String, serde_json::Value>>,
}

#[derive(Debug, Deserialize)]
struct BatchPutWire {
    packets: Option<JsonObjectEntries>,
    #[serde(default)]
    conditions: Option<serde_json::Value>,
}

#[derive(Debug, Serialize)]
struct BatchPutResponse {
    results: serde_json::Map<String, serde_json::Value>,
}

#[derive(Debug, Serialize)]
struct ErrorBody<'a> {
    error: &'a str,
}

#[derive(Debug, Serialize)]
#[serde(rename_all = "camelCase")]
struct BatchSizeErrorBody {
    error: String,
    max_batch_keys: usize,
}

/// Deserializes a JSON map into an ordered list of `(key, value)` pairs without
/// collapsing duplicate keys before entry-count checks.
#[derive(Debug)]
struct JsonObjectEntries(Vec<(String, serde_json::Value)>);

impl<'de> Deserialize<'de> for JsonObjectEntries {
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: Deserializer<'de>,
    {
        struct EntriesVisitor;

        impl<'de> Visitor<'de> for EntriesVisitor {
            type Value = JsonObjectEntries;

            fn expecting(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
                formatter.write_str("a JSON object map")
            }

            fn visit_map<M>(self, mut access: M) -> Result<Self::Value, M::Error>
            where
                M: MapAccess<'de>,
            {
                let mut entries = Vec::with_capacity(access.size_hint().unwrap_or(0).min(64));
                while let Some(entry) = access.next_entry()? {
                    entries.push(entry);
                }
                Ok(JsonObjectEntries(entries))
            }
        }

        deserializer.deserialize_map(EntriesVisitor)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum IfMatchCondition {
    None,
    Any,
    Seq(u64),
}

impl IfMatchCondition {
    fn matches(self, cached: Option<&SignedPacket>) -> bool {
        match self {
            Self::None => true,
            Self::Any => cached.is_some(),
            Self::Seq(expected) => {
                cached.is_some_and(|packet| packet.timestamp().as_u64() == expected)
            }
        }
    }
}

fn parse_if_match_condition(
    raw: Option<&serde_json::Value>,
) -> Result<IfMatchCondition, &'static str> {
    let Some(value) = raw else {
        return Ok(IfMatchCondition::None);
    };
    if value.is_null() {
        return Ok(IfMatchCondition::None);
    }
    let Some(raw_str) = value.as_str() else {
        return Err("Invalid If-Match header");
    };
    let trimmed = raw_str.trim();
    if trimmed == "*" {
        return Ok(IfMatchCondition::Any);
    }
    let unquoted = match trimmed.strip_prefix('"').and_then(|s| s.strip_suffix('"')) {
        Some(inner) => inner,
        None => trimmed,
    };
    if unquoted.is_empty() || unquoted.len() > 20 || !unquoted.bytes().all(|b| b.is_ascii_digit()) {
        return Err("Invalid If-Match header");
    }
    let seq = unquoted
        .parse::<u64>()
        .map_err(|_| "Invalid If-Match header")?;
    Ok(IfMatchCondition::Seq(seq))
}

fn validate_and_dedup_keys<'a>(
    raw_keys: impl Iterator<Item = &'a str>,
) -> Result<Vec<(String, PublicKey)>, &'static str> {
    let mut seen = HashSet::new();
    let mut unique = Vec::new();
    for raw in raw_keys {
        let public_key = parse_strict_z32_key(raw).ok_or("Invalid public key")?;
        if seen.insert(public_key.clone()) {
            unique.push((raw.to_string(), public_key));
        }
    }
    Ok(unique)
}

fn dedup_last_wins(entries: Vec<(String, serde_json::Value)>) -> Vec<(String, serde_json::Value)> {
    let mut seen = HashSet::with_capacity(entries.len());
    let mut reversed_unique = Vec::with_capacity(entries.len());
    for (key, value) in entries.into_iter().rev() {
        if seen.insert(key.clone()) {
            reversed_unique.push((key, value));
        }
    }
    reversed_unique.reverse();
    reversed_unique
}

/// Parse a canonical 52-character lowercase z-base32 Ed25519 public key,
/// rejecting URLs, uppercase spellings, non-zero trailing bits, and small-order points.
fn parse_strict_z32_key(raw: &str) -> Option<PublicKey> {
    if raw.len() != Z32_PUBLIC_KEY_LEN {
        return None;
    }
    if !raw
        .bytes()
        .all(|b| b.is_ascii_lowercase() || b.is_ascii_digit())
    {
        return None;
    }
    let public_key = PublicKey::try_from(raw).ok()?;
    if public_key.verifying_key().is_weak() {
        return None;
    }
    if public_key.to_z32() != raw {
        return None;
    }
    Some(public_key)
}

/// Decode canonical standard base64 or URL-safe base64 (with or without `=` padding).
fn decode_base64_any(raw: &str) -> Option<Vec<u8>> {
    if raw.is_empty() {
        return None;
    }
    let trimmed = raw.trim_end_matches('=');
    let pad_len = raw.len() - trimmed.len();
    if pad_len > 2 {
        return None;
    }
    if pad_len > 0 && raw.len() % 4 != 0 {
        return None;
    }
    if trimmed.len() % 4 == 1 {
        return None;
    }
    let mut normalized = String::with_capacity(trimmed.len());
    for byte in trimmed.bytes() {
        match byte {
            b'A'..=b'Z' | b'a'..=b'z' | b'0'..=b'9' | b'+' | b'/' => {
                normalized.push(byte as char);
            }
            b'-' => normalized.push('+'),
            b'_' => normalized.push('/'),
            _ => return None,
        }
    }
    STANDARD_NO_PAD.decode(normalized.as_bytes()).ok()
}

fn status_only(status: &str) -> serde_json::Value {
    let mut map = serde_json::Map::with_capacity(1);
    map.insert(
        "status".to_string(),
        serde_json::Value::String(status.to_string()),
    );
    serde_json::Value::Object(map)
}

fn status_error(status: &str, error: &str) -> serde_json::Value {
    let mut map = serde_json::Map::with_capacity(2);
    map.insert(
        "status".to_string(),
        serde_json::Value::String(status.to_string()),
    );
    map.insert(
        "error".to_string(),
        serde_json::Value::String(error.to_string()),
    );
    serde_json::Value::Object(map)
}

fn status_ok_with_seq(seq: u64) -> serde_json::Value {
    let mut map = serde_json::Map::with_capacity(2);
    map.insert(
        "status".to_string(),
        serde_json::Value::String("ok".to_string()),
    );
    map.insert(
        "seq".to_string(),
        serde_json::Value::String(seq.to_string()),
    );
    serde_json::Value::Object(map)
}

fn body_rejection_response(rejection: BytesRejection) -> Response {
    let status = rejection.status();
    if status == StatusCode::PAYLOAD_TOO_LARGE {
        json_error(StatusCode::PAYLOAD_TOO_LARGE, "Request too large")
    } else {
        json_error(status, "Failed to read request body")
    }
}

fn batch_size_error(max_batch_keys: usize) -> Response {
    json_response(
        StatusCode::BAD_REQUEST,
        &BatchSizeErrorBody {
            error: format!("Batch size must be between 1 and {max_batch_keys}"),
            max_batch_keys,
        },
    )
}

fn json_error(status: StatusCode, message: &str) -> Response {
    json_response(status, &ErrorBody { error: message })
}

fn json_response<T: Serialize>(status: StatusCode, value: &T) -> Response {
    let mut headers = HeaderMap::with_capacity(3);
    headers.insert(
        header::CONTENT_TYPE,
        HeaderValue::from_static("application/json"),
    );
    headers.insert(header::CACHE_CONTROL, HeaderValue::from_static("no-store"));
    headers.insert(
        header::X_CONTENT_TYPE_OPTIONS,
        HeaderValue::from_static("nosniff"),
    );
    match serde_json::to_vec(value) {
        Ok(body) => (status, headers, body).into_response(),
        Err(_) => StatusCode::INTERNAL_SERVER_ERROR.into_response(),
    }
}

#[cfg(test)]
mod tests {
    use base64::{
        engine::general_purpose::{STANDARD, URL_SAFE_NO_PAD},
        Engine as _,
    };
    use pkarr::Keypair;

    use super::{
        decode_base64_any, parse_if_match_condition, parse_strict_z32_key, IfMatchCondition,
    };

    #[test]
    fn strict_z32_accepts_canonical_keys_and_rejects_non_canonical_or_weak_keys() {
        let keypair = Keypair::random();
        let z32 = keypair.public_key().to_z32();
        assert_eq!(parse_strict_z32_key(&z32), Some(keypair.public_key()));

        // Wrong lengths, URLs, uppercase, invalid alphabet characters.
        assert!(parse_strict_z32_key("").is_none());
        assert!(parse_strict_z32_key(&z32[..51]).is_none());
        assert!(parse_strict_z32_key(&format!("{z32}y")).is_none());
        assert!(parse_strict_z32_key(&format!("pk:{z32}")).is_none());
        assert!(parse_strict_z32_key(&format!("https://{z32}")).is_none());
        assert!(parse_strict_z32_key(&z32.to_uppercase()).is_none());
        assert!(parse_strict_z32_key(&"l".repeat(52)).is_none());

        // Non-canonical trailing 4 bits: 'b' has value 1 in z-base32, leaving non-zero padding bits.
        let non_canonical = format!("{}b", &z32[..51]);
        assert!(parse_strict_z32_key(&non_canonical).is_none());

        // All-zero 32-byte point (52 'y' chars in z-base32) is a small-order torsion point.
        assert!(parse_strict_z32_key(&"y".repeat(52)).is_none());
    }

    #[test]
    fn decode_base64_accepts_standard_and_url_safe_and_rejects_corrupt_inputs() {
        let sample: Vec<u8> = (0u8..=255).collect();
        let std_b64 = STANDARD.encode(&sample);
        let url_b64 = URL_SAFE_NO_PAD.encode(&sample);

        assert_eq!(decode_base64_any(&std_b64).as_deref(), Some(&sample[..]));
        assert_eq!(decode_base64_any(&url_b64).as_deref(), Some(&sample[..]));
        assert_eq!(
            decode_base64_any(std_b64.trim_end_matches('=')).as_deref(),
            Some(&sample[..])
        );

        assert!(decode_base64_any("").is_none());
        assert!(decode_base64_any("A").is_none());
        assert!(decode_base64_any("YQ=").is_none());
        assert!(decode_base64_any("====").is_none());
        // Non-zero trailing bits in 2-char base64 ("AB==").
        assert!(decode_base64_any("AB==").is_none());
        assert!(decode_base64_any("not base64!").is_none());
    }

    #[test]
    fn parse_if_match_supports_none_wildcard_and_quoted_or_unquoted_u64() {
        assert_eq!(parse_if_match_condition(None), Ok(IfMatchCondition::None));
        assert_eq!(
            parse_if_match_condition(Some(&serde_json::Value::Null)),
            Ok(IfMatchCondition::None)
        );
        assert_eq!(
            parse_if_match_condition(Some(&serde_json::json!("*"))),
            Ok(IfMatchCondition::Any)
        );
        assert_eq!(
            parse_if_match_condition(Some(&serde_json::json!("1732800000000000"))),
            Ok(IfMatchCondition::Seq(1_732_800_000_000_000))
        );
        assert_eq!(
            parse_if_match_condition(Some(&serde_json::json!("\"42\""))),
            Ok(IfMatchCondition::Seq(42))
        );

        assert!(parse_if_match_condition(Some(&serde_json::json!(""))).is_err());
        assert!(parse_if_match_condition(Some(&serde_json::json!("-1"))).is_err());
        assert!(parse_if_match_condition(Some(&serde_json::json!(42))).is_err());
        assert!(
            parse_if_match_condition(Some(&serde_json::json!("999999999999999999999"))).is_err()
        );
    }
}

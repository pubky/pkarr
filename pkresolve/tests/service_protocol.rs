//! JSON compatibility and validation at the shared protocol boundary.

#![cfg(feature = "service-protocol")]

use pkarr::Keypair;
use pkresolve::{
    service_protocol::{BundleResolution, ResolveBundle, ResolveRequest, BUNDLE_SCHEMA},
    EndpointCandidates, EndpointFilter, EndpointTarget, HttpProtocol, HttpsEndpoint, Resolution,
    ResolutionRequest,
};
use serde_json::{json, Value};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

fn service_name() -> String {
    format!("app.{}", Keypair::from_secret_key(&[1; 32]).to_z32())
}

fn request_json() -> Value {
    json!({
        "service": service_name(),
        "url_port": 8443,
        "supported_alpn": ["h3", "h2", "http/1.1"],
    })
}

#[test]
fn validation_preserves_protocol_order_and_normalizes_service() {
    let original = request_json();
    let mut input = original.clone();
    input["service"] = json!(format!("{}.", service_name().to_ascii_uppercase()));
    input["supported_alpn"] = json!(["h3", "h2", "http/1.1", "h2"]);
    let wire: ResolveRequest = serde_json::from_value(input).unwrap();
    assert_eq!(serde_json::to_value(&wire).unwrap(), original);
    let validated = ResolutionRequest::from(wire);
    assert_eq!(validated.endpoint_filter(), EndpointFilter::All);
    assert_eq!(
        validated.supported_protocols(),
        &[
            HttpProtocol::Http3,
            HttpProtocol::Http2,
            HttpProtocol::Http11
        ]
    );
    assert_eq!(
        serde_json::to_value(ResolveRequest::from(&validated)).unwrap(),
        original
    );
}

#[test]
fn deserialization_rejects_invalid_requests() {
    for (field, value) in [
        ("service", json!("https://invalid")),
        ("url_port", json!(0)),
        ("url_port", json!(-1)),
        ("url_port", json!(65536)),
        ("supported_alpn", json!([])),
        ("supported_alpn", json!(["unknown"])),
    ] {
        let mut invalid = request_json();
        invalid[field] = value;
        assert!(serde_json::from_value::<ResolveRequest>(invalid).is_err());
    }

    let mut unknown = request_json();
    unknown["endpoint_filter"] = json!("icann_only");
    assert!(serde_json::from_value::<ResolveRequest>(unknown).is_err());
    for field in ["service", "url_port", "supported_alpn"] {
        let mut missing = request_json();
        missing.as_object_mut().unwrap().remove(field);
        assert!(serde_json::from_value::<ResolveRequest>(missing).is_err());
        let mut wrong_type = request_json();
        wrong_type[field] = json!(false);
        assert!(serde_json::from_value::<ResolveRequest>(wrong_type).is_err());
    }
}

#[test]
fn bundle_preserves_wire_format_and_ignores_unknown_fields() {
    let original = json!({
        "schema": 5,
        "packets": ["first", "second"],
        "resolution": {
            "service": service_name(),
            "tls_public_key": Keypair::from_secret_key(&[1; 32]).to_z32(),
            "url_port": 8443,
            "candidates": {"https_records": []},
            "valid_until_unix_ms": 0,
        },
    });
    let mut input = original.clone();
    input["unknown"] = json!(true);
    let bundle: ResolveBundle = serde_json::from_value(input).unwrap();
    assert_eq!(bundle.schema, BUNDLE_SCHEMA);
    assert_eq!(bundle.packets, ["first", "second"]);
    assert_eq!(bundle.resolution.url_port, 8443);
    assert_eq!(serde_json::to_value(bundle).unwrap(), original);
}

#[test]
fn summary_encodes_routes_tls_key_and_expiry() {
    let resolution = Resolution {
        service: service_name().parse().unwrap(),
        url_port: 8443,
        tls_public_key: Some(Keypair::from_secret_key(&[2; 32]).public_key()),
        candidates: EndpointCandidates::HttpsRecords(vec![HttpsEndpoint {
            target: EndpointTarget::DirectTls(vec![
                "203.0.113.10".parse().unwrap(),
                "2001:db8::1".parse().unwrap(),
            ]),
            port: 9443.try_into().unwrap(),
            priority: 1.try_into().unwrap(),
            protocols: vec![HttpProtocol::Http2, HttpProtocol::Http11],
        }]),
        expires_at: Instant::now() - Duration::from_secs(1),
    };
    let before = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap()
        .as_millis();
    let summary = BundleResolution::from(resolution);
    assert!(u128::from(summary.valid_until_unix_ms) <= before);
    let json = serde_json::to_value(&summary).unwrap();
    assert_eq!(
        json,
        json!({
            "service": service_name(),
            "tls_public_key": Keypair::from_secret_key(&[2; 32]).to_z32(),
            "url_port": 8443,
            "candidates": {"https_records": [{
                "kind": "direct_tls",
                "target": ["203.0.113.10", "2001:db8::1"],
                "port": 9443,
                "priority": 1,
                "protocols": ["h2", "http/1.1"],
            }]},
            "valid_until_unix_ms": summary.valid_until_unix_ms,
        })
    );
    let decoded: BundleResolution = serde_json::from_value(json).unwrap();
    assert_eq!(decoded.candidates, summary.candidates);
}

#[test]
fn fallback_wire_format_contains_a_single_unranked_route() {
    let candidates = EndpointCandidates::AddressFallback(pkresolve::DirectAddressEndpoint {
        addresses: vec!["2001:db8::1".parse().unwrap()],
        port: 443.try_into().unwrap(),
    });
    let mut json = json!({"address_fallback": {
        "addresses": ["2001:db8::1"], "port": 443
    }});
    assert_eq!(serde_json::to_value(&candidates).unwrap(), json);
    assert_eq!(
        serde_json::from_value::<EndpointCandidates>(json.clone()).unwrap(),
        candidates
    );
    json["https_records"] = json!([]);
    assert!(serde_json::from_value::<EndpointCandidates>(json).is_err());
}

#[test]
fn icann_summary_round_trips_with_and_without_address_hints() {
    let key = Keypair::from_secret_key(&[1; 32]);
    let endpoint = HttpsEndpoint {
        target: EndpointTarget::Icann {
            hostname: "homeserver.example".into(),
            address_hints: vec![
                "192.0.2.99".parse().unwrap(),
                "2001:db8::99".parse().unwrap(),
            ],
        },
        port: 9443.try_into().unwrap(),
        priority: 10.try_into().unwrap(),
        protocols: vec![HttpProtocol::Http11],
    };
    let resolution = Resolution {
        service: key.to_z32().parse().unwrap(),
        url_port: 8443,
        tls_public_key: Some(key.public_key()),
        candidates: EndpointCandidates::HttpsRecords(vec![endpoint]),
        expires_at: Instant::now() + Duration::from_secs(60),
    };
    let summary = BundleResolution::from(resolution);
    let mut json = serde_json::to_value(&summary).unwrap();
    assert_eq!(
        json["candidates"]["https_records"],
        json!([{
            "kind": "icann",
            "target": {
                "hostname": "homeserver.example",
                "address_hints": ["192.0.2.99", "2001:db8::99"],
            },
            "port": 9443,
            "priority": 10,
            "protocols": ["http/1.1"],
        }])
    );
    let decoded: BundleResolution = serde_json::from_value(json.clone()).unwrap();
    assert_eq!(decoded.candidates, summary.candidates);

    json["candidates"]["https_records"][0]["target"]
        .as_object_mut()
        .unwrap()
        .remove("address_hints");
    let without_hints: BundleResolution = serde_json::from_value(json.clone()).unwrap();
    let EndpointCandidates::HttpsRecords(records) = &without_hints.candidates else {
        panic!("expected HTTPS records")
    };
    assert!(
        matches!(&records[0].target, EndpointTarget::Icann { address_hints, .. } if address_hints.is_empty())
    );
    assert_eq!(serde_json::to_value(without_hints).unwrap(), json);
}

//! JSON compatibility and validation at the shared protocol boundary.

#![cfg(feature = "service-protocol")]

use pkarr::Keypair;
use pkresolve::{
    service_protocol::{BundleResolution, ResolveBundle, BUNDLE_SCHEMA},
    EndpointCandidate, EndpointTarget, HttpProtocol, Resolution, ResolutionRequest,
};
use serde_json::{json, Value};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

fn request() -> Value {
    json!({
        "service": format!("app.{}", Keypair::from_secret_key(&[1; 32]).to_z32()),
        "url_port": 8443,
        "supported_alpn": ["h2", "http/1.1"],
    })
}

#[test]
fn validation_preserves_protocol_order_and_normalizes_service() {
    let original = request();
    let mut input = original.clone();
    input["service"] = json!(format!(
        "{}.",
        original["service"].as_str().unwrap().to_ascii_uppercase()
    ));
    input["supported_alpn"] = json!(["h2", "http/1.1", "h2"]);
    let validated: ResolutionRequest = serde_json::from_value(input).unwrap();
    assert_eq!(
        validated.supported_protocols(),
        &[HttpProtocol::Http2, HttpProtocol::Http11]
    );
    assert_eq!(serde_json::to_value(&validated).unwrap(), original);
    let constructed = ResolutionRequest::new(
        validated.service().clone(),
        validated.url_port(),
        vec![
            HttpProtocol::Http2,
            HttpProtocol::Http11,
            HttpProtocol::Http2,
        ],
    )
    .unwrap();
    assert_eq!(
        constructed.supported_protocols(),
        validated.supported_protocols()
    );
    assert_eq!(serde_json::to_value(constructed).unwrap(), original);
}

#[test]
fn deserialization_rejects_invalid_requests() {
    for (field, value) in [
        ("service", json!("https://invalid")),
        ("url_port", json!(0)),
        ("url_port", json!(-1)),
        ("url_port", json!(65536)),
        ("supported_alpn", json!([])),
        ("supported_alpn", json!(["h3"])),
    ] {
        let mut invalid = request();
        invalid[field] = value;
        assert!(serde_json::from_value::<ResolutionRequest>(invalid).is_err());
    }

    let mut unknown = request();
    unknown["unknown"] = json!(true);
    assert!(serde_json::from_value::<ResolutionRequest>(unknown).is_err());
    for field in ["service", "url_port", "supported_alpn"] {
        let mut missing = request();
        missing.as_object_mut().unwrap().remove(field);
        assert!(serde_json::from_value::<ResolutionRequest>(missing).is_err());
        let mut wrong_type = request();
        wrong_type[field] = json!(false);
        assert!(serde_json::from_value::<ResolutionRequest>(wrong_type).is_err());
    }
}

#[test]
fn bundle_preserves_wire_format_and_ignores_unknown_fields() {
    let original = json!({
        "schema": 2,
        "packets": ["first", "second"],
        "resolution": {
            "service": request()["service"],
            "tls_public_key": Keypair::from_secret_key(&[1; 32]).to_z32(),
            "url_port": 8443,
            "candidates": [],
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
    let request: ResolutionRequest = serde_json::from_value(request()).unwrap();
    let resolution = Resolution {
        service: request.service().clone(),
        url_port: request.url_port(),
        tls_public_key: Keypair::from_secret_key(&[2; 32]).public_key(),
        candidates: vec![EndpointCandidate {
            target: EndpointTarget::DirectTls(vec![
                "203.0.113.10".parse().unwrap(),
                "2001:db8::1".parse().unwrap(),
            ]),
            port: 9443.try_into().unwrap(),
            priority: 1,
            protocols: vec![HttpProtocol::Http2, HttpProtocol::Http11],
        }],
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
            "service": request.service().as_str(),
            "tls_public_key": Keypair::from_secret_key(&[2; 32]).to_z32(),
            "url_port": 8443,
            "candidates": [{
                "kind": "direct_tls",
                "target": ["203.0.113.10", "2001:db8::1"],
                "port": 9443,
                "priority": 1,
                "protocols": ["h2", "http/1.1"],
            }],
            "valid_until_unix_ms": summary.valid_until_unix_ms,
        })
    );
    let decoded: BundleResolution = serde_json::from_value(json).unwrap();
    assert_eq!(decoded.candidates, summary.candidates);
}

#[test]
fn icann_summary_round_trips_with_and_without_address_hints() {
    let request: ResolutionRequest = serde_json::from_value(request()).unwrap();
    let endpoint = EndpointCandidate {
        target: EndpointTarget::Icann {
            hostname: "homeserver.example".into(),
            address_hints: vec![
                "192.0.2.99".parse().unwrap(),
                "2001:db8::99".parse().unwrap(),
            ],
        },
        port: 9443.try_into().unwrap(),
        priority: 10,
        protocols: vec![HttpProtocol::Http11],
    };
    let resolution = Resolution {
        service: request.service().clone(),
        url_port: request.url_port(),
        tls_public_key: request.service().public_key().clone(),
        candidates: vec![endpoint],
        expires_at: Instant::now() + Duration::from_secs(60),
    };
    let summary = BundleResolution::from(resolution);
    let mut json = serde_json::to_value(&summary).unwrap();
    assert_eq!(
        json["candidates"],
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

    json["candidates"][0]["target"]
        .as_object_mut()
        .unwrap()
        .remove("address_hints");
    let without_hints: BundleResolution = serde_json::from_value(json.clone()).unwrap();
    assert!(
        matches!(&without_hints.candidates[0].target, EndpointTarget::Icann { address_hints, .. } if address_hints.is_empty())
    );
    assert_eq!(serde_json::to_value(without_hints).unwrap(), json);
}

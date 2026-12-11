//! Signed packet fixtures covering routing, direct TLS, and freshness.

use std::{
    collections::HashMap,
    net::IpAddr,
    sync::Arc,
    time::{Duration, Instant, SystemTime},
};

use pkarr::{
    dns::{
        rdata::{SVCParam, SVCB},
        Name,
    },
    Keypair, SignedPacket, SignedPacketBuilder,
};
use pkresolve::{
    resolve_https_endpoints, EndpointCandidates, EndpointFilter, EndpointTarget, Error,
    HttpProtocol, HttpsEndpoint, PublicKey, Resolution, ResolutionRequest, ServiceName,
};

const TTL: u32 = 300;

fn https_records(candidates: &EndpointCandidates) -> &[HttpsEndpoint] {
    let EndpointCandidates::HttpsRecords(records) = candidates else {
        panic!("expected advertised HTTPS endpoints, got {candidates:?}");
    };
    records
}

fn now() -> SystemTime {
    SystemTime::now()
}
fn key(seed: u8) -> Keypair {
    Keypair::from_secret_key(&[seed; 32])
}
fn name(input: &str) -> Name<'_> {
    input.try_into().unwrap()
}
fn service(key: &Keypair) -> ServiceName {
    key.to_z32().parse().unwrap()
}
fn request(key: &Keypair) -> ResolutionRequest {
    ResolutionRequest::new(
        service(key),
        443,
        vec![HttpProtocol::Http2, HttpProtocol::Http11],
    )
    .unwrap()
}
fn proof(
    builder: SignedPacketBuilder,
    key: &Keypair,
    signed_age: u64,
    observed_age: u64,
) -> SignedPacket {
    let mut packet = builder
        .timestamp((now() - Duration::from_secs(signed_age)).into())
        .sign(key)
        .unwrap();
    packet.set_last_seen(&(now() - Duration::from_secs(observed_age)).into());
    packet
}
fn route(priority: u16, port: u16) -> SVCB<'static> {
    let mut svc = SVCB::new(priority, name("."));
    svc.set_port(port);
    svc.set_alpn(&["h2".try_into().unwrap()]);
    svc
}
fn direct_builder() -> SignedPacketBuilder {
    SignedPacket::builder()
        .https(name("."), route(1, 443), TTL)
        .address(name("."), "203.0.113.10".parse().unwrap(), TTL)
}
fn packet_cache(packets: &[SignedPacket]) -> HashMap<PublicKey, Arc<SignedPacket>> {
    packets
        .iter()
        .map(|packet| (packet.public_key(), Arc::new(packet.clone())))
        .collect()
}
fn assert_remaining_ttl(resolution: &Resolution, expected_seconds: u64) {
    let remaining = resolution
        .expires_at
        .saturating_duration_since(Instant::now());
    let expected = Duration::from_secs(expected_seconds);
    assert!(remaining <= expected, "{remaining:?} > {expected:?}");
    assert!(
        remaining > expected - Duration::from_secs(1),
        "{remaining:?} too short for {expected:?}"
    );
}

fn resolve(req: &ResolutionRequest, proofs: &[SignedPacket]) -> Result<Resolution, Error> {
    let packets = packet_cache(proofs);
    resolve_https_endpoints(req, &packets)
}

fn tls_owner(port: u16, key: &Keypair) -> String {
    format!("_{port}._tcp.{}", key.to_z32())
}

#[test]
fn fractional_packet_age_does_not_extend_reuse_deadline() {
    let alice = key(1);
    let mut packet = proof(direct_builder(), &alice, 0, 0);
    let observed_age = Duration::from_millis(1500);
    packet.set_last_seen(&(now() - observed_age).into());

    let result = resolve(&request(&alice), &[packet]).unwrap();
    let remaining = result.expires_at.saturating_duration_since(Instant::now());
    let maximum_remaining = Duration::from_secs(u64::from(TTL)) - observed_age;
    assert!(
        remaining <= maximum_remaining,
        "rounding packet age extended its TTL: {remaining:?} > {maximum_remaining:?}"
    );
}

#[test]
fn direct_route_uses_verified_key_and_preserves_original_service() {
    let alice = key(1);
    let req = request(&alice);
    let result = resolve(&req, &[proof(direct_builder(), &alice, 10, 0)]).unwrap();
    let candidate = &https_records(&result.candidates)[0];
    assert_eq!(
        candidate.target,
        EndpointTarget::DirectTls(vec!["203.0.113.10".parse::<IpAddr>().unwrap()])
    );
    assert_eq!(candidate.port.get(), 443);
    assert_eq!(result.service.public_key(), &alice.public_key());
    assert_eq!(result.tls_public_key, Some(alice.public_key()));
    assert_eq!(&result.service, req.service());
    assert_eq!(result.url_port, 443);
    assert_eq!(
        candidate.protocols.as_slice(),
        &[HttpProtocol::Http2, HttpProtocol::Http11]
    );
}

#[test]
fn all_endpoint_ports_use_destination_key_and_ignore_tls_delegation() {
    let alice = key(1);
    let provider = key(2);
    let target = tls_owner(8443, &provider);
    let alice_packet = proof(
        direct_builder()
            .https(name("."), route(2, 8443), TTL)
            .cname(name("_8443._tcp"), name(&target), 120),
        &alice,
        10,
        20,
    );
    let provider_packet = proof(SignedPacket::builder(), &provider, 30, 40);
    for proofs in [
        vec![alice_packet.clone()],
        vec![alice_packet.clone(), provider_packet.clone()],
        vec![provider_packet, alice_packet],
    ] {
        let packets = packet_cache(&proofs);
        let result = resolve_https_endpoints(&request(&alice), &packets).unwrap();
        let candidates = https_records(&result.candidates);
        assert_eq!(candidates.len(), 2);
        assert_eq!(candidates[0].port.get(), 443);
        assert_eq!(result.service.public_key(), &alice.public_key());
        assert_eq!(result.tls_public_key, Some(alice.public_key()));
        assert_eq!(candidates[1].port.get(), 8443);
        assert_eq!(&result.service, &service(&alice));
        // TLS delegation does not change the destination key, but its record
        // still contributes to the whole packet's shortest TTL: 120 - 20.
        assert_remaining_ttl(&result, 100);
    }
}

#[test]
fn scoped_services_also_use_the_destination_key() {
    let alice = key(1);
    let provider = key(2);
    let target = tls_owner(443, &provider);
    let packet = proof(
        direct_builder()
            .https(name("_pubky"), route(1, 443), TTL)
            .address(name("_pubky"), "203.0.113.11".parse().unwrap(), TTL)
            .cname(name("_443._tcp._pubky"), name(&target), TTL),
        &alice,
        0,
        0,
    );
    let req = ResolutionRequest::new(
        format!("_pubky.{}", alice.to_z32()).parse().unwrap(),
        443,
        vec![HttpProtocol::Http11],
    )
    .unwrap();
    let scoped = resolve(&req, std::slice::from_ref(&packet)).unwrap();
    assert_eq!(scoped.service.public_key(), &alice.public_key());
    assert_eq!(&scoped.service, req.service());
    let result = resolve(&request(&alice), &[packet]).unwrap();
    assert_eq!(result.service.public_key(), &alice.public_key());
    assert_eq!(result.tls_public_key, Some(alice.public_key()));
}

#[test]
fn nondefault_url_and_connection_ports_preserve_destination_tls_key() {
    let alice = key(1);
    let provider = key(2);
    let target = tls_owner(9443, &provider);
    let packet = proof(
        SignedPacket::builder()
            .https(name("_8443._https"), route(1, 9443), TTL)
            .address(name("_8443._https"), "203.0.113.10".parse().unwrap(), TTL)
            .cname(name("_9443._tcp"), name(&target), TTL),
        &alice,
        0,
        0,
    );
    let provider_packet = proof(SignedPacket::builder(), &provider, 0, 0);
    let req = ResolutionRequest::new(service(&alice), 8443, vec![HttpProtocol::Http2]).unwrap();
    let result = resolve(&req, &[packet, provider_packet]).unwrap();
    assert_eq!(result.url_port, 8443);
    assert_eq!(https_records(&result.candidates)[0].port.get(), 9443);
    assert_eq!(result.service.public_key(), &alice.public_key());
    assert_eq!(result.tls_public_key, Some(alice.public_key()));
    assert_eq!(&result.service, &service(&alice));
}

#[test]
fn record_ttl_controls_reuse_independently_of_publication_age() {
    let alice = key(1);
    let packet = proof(direct_builder(), &alice, 900_000, 5);
    let verified = packet_cache(&[packet]);
    let result = resolve_https_endpoints(&request(&alice), &verified).unwrap();
    assert_remaining_ttl(&result, 295);
    let packet = proof(direct_builder(), &alice, 10, 40);
    let verified = packet_cache(&[packet]);
    let result = resolve_https_endpoints(&request(&alice), &verified).unwrap();
    assert_remaining_ttl(&result, 260);
}

#[test]
fn address_ttl_can_expire_before_service_record() {
    let alice = key(1);
    let packet = proof(
        SignedPacket::builder()
            .https(name("."), route(1, 443), TTL)
            .address(name("."), "203.0.113.10".parse().unwrap(), 30),
        &alice,
        0,
        30,
    );
    assert!(matches!(
        resolve(&request(&alice), &[packet]),
        Err(Error::ExpiredRecord)
    ));
}

#[test]
fn zero_ttl_is_explicitly_deferred() {
    let alice = key(1);
    let packet = proof(
        SignedPacket::builder()
            .https(name("."), route(1, 443), 0)
            .address(name("."), "203.0.113.10".parse().unwrap(), TTL),
        &alice,
        0,
        0,
    );
    let verified = packet_cache(&[packet]);
    assert!(matches!(
        resolve_https_endpoints(&request(&alice), &verified),
        Err(Error::Unsupported("zero TTL"))
    ));
}

#[test]
fn long_record_ttls_are_not_capped_by_packet_or_cache_age() {
    let alice = key(1);
    let packet = proof(
        SignedPacket::builder()
            .https(name("."), route(1, 443), 3600)
            .address(name("."), "203.0.113.10".parse().unwrap(), 3600),
        &alice,
        900_000,
        1200,
    );
    let packets = packet_cache(&[packet]);
    let result = resolve_https_endpoints(&request(&alice), &packets).unwrap();
    assert_remaining_ttl(&result, 2400);

    let expired = proof(direct_builder(), &alice, 900_000, 600);
    assert!(matches!(
        resolve(&request(&alice), &[expired]),
        Err(Error::ExpiredRecord)
    ));
}

#[test]
fn future_observation_times_do_not_need_a_clock_skew_policy() {
    let alice = key(1);
    for seconds in [5, 6] {
        let mut packet = proof(direct_builder(), &alice, 0, 0);
        packet.set_last_seen(&(now() + Duration::from_secs(seconds)).into());
        let result = resolve(&request(&alice), &[packet]).unwrap();
        assert_remaining_ttl(&result, u64::from(TTL));
        let signed = direct_builder()
            .timestamp((now() + Duration::from_secs(seconds)).into())
            .sign(&alice)
            .unwrap();
        let mut packet = signed;
        packet.set_last_seen(&now().into());
        assert!(resolve(&request(&alice), &[packet]).is_ok());
    }
}

#[test]
fn address_fallback_uses_distinct_apex_addresses() {
    let owner = key(1);
    let v4: IpAddr = "203.0.113.10".parse().unwrap();
    let v6: IpAddr = "2001:db8::1".parse().unwrap();
    let packet = proof(
        SignedPacket::builder()
            .address(name("."), v4, TTL)
            .address(name("."), v6, TTL)
            .address(name("."), v4, TTL),
        &owner,
        0,
        12,
    );
    for filter in [EndpointFilter::All, EndpointFilter::DirectOnly] {
        let req = request(&owner).with_endpoint_filter(filter);
        let result = resolve(&req, std::slice::from_ref(&packet)).unwrap();
        assert_eq!(
            result.candidates,
            EndpointCandidates::AddressFallback(pkresolve::DirectAddressEndpoint {
                addresses: vec![v4, v6],
                port: 443.try_into().unwrap(),
            })
        );
        assert_eq!(result.tls_public_key, Some(owner.public_key()));
        assert_remaining_ttl(&result, u64::from(TTL) - 12);
    }
    let browser = request(&owner).with_endpoint_filter(EndpointFilter::IcannOnly);
    assert!(matches!(
        resolve(&browser, std::slice::from_ref(&packet)),
        Err(Error::NoCompatibleEndpoint)
    ));
    let expired = proof(
        SignedPacket::builder().address(name("."), v4, TTL),
        &owner,
        0,
        TTL.into(),
    );
    assert!(matches!(
        resolve(&request(&owner), &[expired]),
        Err(Error::ExpiredRecord)
    ));
}

#[test]
fn address_fallback_requires_a_tcp_protocol() {
    let owner = key(1);
    let packet = proof(
        SignedPacket::builder().address(name("."), "203.0.113.10".parse().unwrap(), TTL),
        &owner,
        0,
        0,
    );
    let packets = [packet];
    let h3_only = ResolutionRequest::new(service(&owner), 443, vec![HttpProtocol::Http3]).unwrap();
    assert!(matches!(
        resolve(&h3_only, &packets),
        Err(Error::NoCompatibleEndpoint)
    ));

    for tcp in [HttpProtocol::Http2, HttpProtocol::Http11] {
        let mixed =
            ResolutionRequest::new(service(&owner), 443, vec![HttpProtocol::Http3, tcp]).unwrap();
        assert!(matches!(
            resolve(&mixed, &packets).unwrap().candidates,
            EndpointCandidates::AddressFallback(_)
        ));
    }
}

#[test]
fn address_fallback_on_a_nondefault_port_uses_the_url_host() {
    let origin = key(1);
    let req = ResolutionRequest::new(
        format!("blog.{}", origin.to_z32()).parse().unwrap(),
        8443,
        vec![HttpProtocol::Http2],
    )
    .unwrap();
    let ip: IpAddr = "203.0.113.12".parse().unwrap();
    let other: IpAddr = "203.0.113.99".parse().unwrap();
    let builder = SignedPacket::builder()
        .address(name("."), other, TTL)
        .address(name("_8443._https.blog"), other, TTL);
    let unrelated = proof(builder.clone(), &origin, 0, 0);
    assert!(matches!(
        resolve(&req, &[unrelated]),
        Err(Error::NoCompatibleEndpoint)
    ));
    let direct = proof(builder.address(name("BLOG"), ip, TTL), &origin, 0, 0);
    let result = resolve(&req, &[direct]).unwrap();
    assert_eq!(result.service, *req.service());
    assert_eq!(result.tls_public_key, Some(origin.public_key()));
    assert_remaining_ttl(&result, TTL.into());
    let EndpointCandidates::AddressFallback(endpoint) = result.candidates else {
        panic!("expected address fallback");
    };
    assert_eq!(endpoint.addresses, [ip]);
    assert_eq!(endpoint.port.get(), 8443);
}

#[test]
fn address_fallback_after_an_alias_uses_the_exact_target_and_its_signer() {
    let origin = key(1);
    let delegate = key(2);
    let req = request(&origin);
    let ip: IpAddr = "203.0.113.12".parse().unwrap();
    let other: IpAddr = "203.0.113.99".parse().unwrap();
    let target_name = format!("_8443._https.edge.{}", delegate.to_z32());
    let alias = proof(
        SignedPacket::builder()
            .address(name("."), other, TTL)
            .https(name("."), SVCB::new(0, name(&target_name)), 60),
        &origin,
        0,
        0,
    );
    assert!(matches!(
        resolve(&req, std::slice::from_ref(&alias)),
        Err(Error::MissingPacket(_))
    ));
    let target = proof(
        SignedPacket::builder()
            .address(name("edge"), other, TTL)
            .address(name("_8443._https.edge"), ip, TTL),
        &delegate,
        0,
        0,
    );
    let result = resolve(&req, &[alias, target]).unwrap();
    assert_eq!(result.service, *req.service());
    assert_eq!(result.tls_public_key, Some(delegate.public_key()));
    assert_remaining_ttl(&result, 60);
    let EndpointCandidates::AddressFallback(endpoint) = result.candidates else {
        panic!("expected address fallback");
    };
    assert_eq!(endpoint.addresses, [ip]);
    assert_eq!(endpoint.port.get(), req.url_port());
}

#[test]
fn h3_only_record_requires_http3_even_with_signed_addresses() {
    let alice = key(1);
    let address = "203.0.113.10".parse().unwrap();
    let mut svc = SVCB::new(1, name("."));
    svc.set_port(8443);
    svc.set_alpn(&["h3".try_into().unwrap()]);
    svc.set_no_default_alpn();
    let packet = proof(
        SignedPacket::builder()
            .address(name("."), address, TTL)
            .https(name("."), svc, TTL),
        &alice,
        0,
        0,
    );
    assert!(matches!(
        resolve(&request(&alice), std::slice::from_ref(&packet)),
        Err(Error::NoCompatibleEndpoint)
    ));
    let req = ResolutionRequest::new(service(&alice), 443, vec![HttpProtocol::Http3]).unwrap();
    let result = resolve(&req, &[packet]).unwrap();
    let endpoint = &https_records(&result.candidates)[0];
    assert_eq!(endpoint.protocols, [HttpProtocol::Http3]);
    assert_eq!(endpoint.target, EndpointTarget::DirectTls(vec![address]));
    assert_eq!(endpoint.port.get(), 8443);
    assert_eq!(result.tls_public_key, Some(alice.public_key()));
}

#[test]
fn alpn_defaults_and_client_preferences_are_applied() {
    let alice = key(1);
    let mut svc = route(1, 443);
    svc.set_no_default_alpn();
    let packet = proof(
        SignedPacket::builder().https(name("."), svc, TTL).address(
            name("."),
            "203.0.113.10".parse().unwrap(),
            TTL,
        ),
        &alice,
        0,
        0,
    );
    let result = resolve(&request(&alice), std::slice::from_ref(&packet)).unwrap();
    assert_eq!(
        https_records(&result.candidates)[0].protocols.as_slice(),
        &[HttpProtocol::Http2]
    );
    let req = ResolutionRequest::new(service(&alice), 443, vec![HttpProtocol::Http11]).unwrap();
    assert!(matches!(
        resolve(&req, &[packet]),
        Err(Error::NoCompatibleEndpoint)
    ));
    let svc = SVCB::new(1, name("."));
    let packet = proof(
        SignedPacket::builder().https(name("."), svc, TTL).address(
            name("."),
            "203.0.113.10".parse().unwrap(),
            TTL,
        ),
        &alice,
        0,
        0,
    );
    assert_eq!(
        https_records(&resolve(&request(&alice), &[packet]).unwrap().candidates)[0]
            .protocols
            .as_slice(),
        &[HttpProtocol::Http11]
    );
}

#[test]
fn unknown_mandatory_parameters_skip_candidate_but_missing_values_fail() {
    let alice = key(1);
    let mut svc = route(1, 443);
    svc.set_mandatory([100].into_iter());
    let packet = proof(
        SignedPacket::builder().https(name("."), svc.clone(), TTL),
        &alice,
        0,
        0,
    );
    assert!(matches!(
        resolve(&request(&alice), &[packet]),
        Err(Error::InvalidRecord(_))
    ));
    svc.set_param(SVCParam::Unknown(100, b"extension"[..].into()));
    let packet = proof(
        SignedPacket::builder().https(name("."), svc, TTL),
        &alice,
        0,
        0,
    );
    assert!(matches!(
        resolve(&request(&alice), &[packet]),
        Err(Error::NoCompatibleEndpoint)
    ));
}

#[test]
fn no_default_alpn_without_alpn_is_invalid() {
    let alice = key(1);
    let svc = SVCB::new(1, name(".")).with_param(SVCParam::NoDefaultAlpn);
    let packet = proof(
        SignedPacket::builder().https(name("."), svc, TTL),
        &alice,
        0,
        0,
    );
    assert!(matches!(
        resolve(&request(&alice), &[packet]),
        Err(Error::InvalidRecord(_))
    ));
}

#[test]
fn https_aliases_take_precedence_over_service_records() {
    let alice = key(1);
    let mut alias = SVCB::new(0, name("EdGe.example"));
    alias.set_port(9443);
    for builder in [SignedPacket::builder(), direct_builder()] {
        let packet = proof(
            builder.https(name("."), alias.clone(), TTL).https(
                name("."),
                SVCB::new(0, name("other.example")),
                TTL,
            ),
            &alice,
            0,
            0,
        );
        let proofs = [packet];
        for filter in [EndpointFilter::All, EndpointFilter::IcannOnly] {
            let req = request(&alice).with_endpoint_filter(filter);
            let resolution = resolve(&req, &proofs).unwrap();
            assert_eq!(
                resolution.candidates,
                EndpointCandidates::DnsAlias {
                    hostname: "edge.example".into()
                }
            );
            assert_eq!(resolution.tls_public_key, None);
            assert_eq!(resolution.url_port, 443);
        }
        let direct = request(&alice).with_endpoint_filter(EndpointFilter::DirectOnly);
        assert!(matches!(
            resolve(&direct, &proofs),
            Err(Error::NoCompatibleEndpoint)
        ));
    }
    // A root-target alias disables the service even alongside ServiceMode.
    let packet = proof(
        direct_builder().https(name("."), SVCB::new(0, name(".")), TTL),
        &alice,
        0,
        0,
    );
    assert!(matches!(
        resolve(&request(&alice), &[packet]),
        Err(Error::ServiceUnavailable)
    ));
}

#[test]
fn pubky_alias_chain_can_end_in_a_time_limited_web_pki_delegation() {
    let origin = key(1);
    let router = key(2);
    let req = ResolutionRequest::new(service(&origin), 8443, vec![HttpProtocol::Http2]).unwrap();
    let start = proof(
        SignedPacket::builder().https(
            name("_8443._https"),
            SVCB::new(0, name(&router.to_z32())),
            60,
        ),
        &origin,
        0,
        20,
    );
    let delegated = proof(
        SignedPacket::builder().https(name("."), SVCB::new(0, name("example.com")), TTL),
        &router,
        0,
        0,
    );
    let result = resolve(&req, &[start, delegated]).unwrap();
    assert_eq!(
        result.candidates,
        EndpointCandidates::DnsAlias {
            hostname: "example.com".into()
        }
    );
    assert_eq!(result.tls_public_key, None);
    assert_eq!(result.service, *req.service());
    assert_eq!(result.url_port, 8443);
    assert_remaining_ttl(&result, 40);
}

#[test]
fn https_dns_alias_requires_a_web_pki_hostname() {
    use pkarr::dns::Label;
    let owner = key(1);
    let dotted_label = Name::new_with_labels(&[Label::new_unchecked(b"edge.example")]);
    for target in [
        name("127.0.0.1"),
        name("0x7f000001"),
        name("_https.example"),
        dotted_label,
    ] {
        let packet = proof(
            SignedPacket::builder().https(name("."), SVCB::new(0, target), TTL),
            &owner,
            0,
            0,
        );
        assert!(matches!(
            resolve(&request(&owner), &[packet]),
            Err(Error::InvalidRecord("invalid HTTPS alias hostname"))
        ));
    }
}

#[test]
fn mixed_endpoints_follow_signed_priority_and_keep_packet_order_for_ties() {
    let owner = key(1);
    let req = request(&owner);
    let direct = |priority| route(priority, 6287);
    let icann = |priority| SVCB::new(priority, name("homeserver.example"));

    for (first, second, expected_ports) in [
        (direct(10), icann(1), [443, 6287]),
        (icann(10), direct(1), [6287, 443]),
        (direct(5), icann(5), [6287, 443]),
        (icann(5), direct(5), [443, 6287]),
    ] {
        let packet = SignedPacket::builder()
            .https(name("."), first, TTL)
            .https(name("."), second, TTL)
            .address(name("."), "34.65.156.171".parse().unwrap(), TTL)
            .sign(&owner)
            .unwrap();
        let result = resolve(&req, &[packet]).unwrap();
        let ports: Vec<_> = https_records(&result.candidates)
            .iter()
            .map(|candidate| candidate.port.get())
            .collect();
        assert_eq!(ports, expected_ports);
    }
}

#[test]
fn filters_keep_the_selected_records_addresses_and_protocols() {
    let owner = key(1);
    let direct_ip: IpAddr = "34.65.156.171".parse().unwrap();
    let ipv4 = "192.0.2.99".parse::<std::net::Ipv4Addr>().unwrap();
    let ipv6 = "2001:db8::99".parse::<std::net::Ipv6Addr>().unwrap();
    let mut icann = SVCB::new(10, name("homeserver.example"));
    icann.set_port(8443);
    icann.set_ipv4hint(&[ipv4.into(), ipv4.into()]);
    icann.set_ipv6hint(&[ipv6.into()]);
    let packets = [SignedPacket::builder()
        .https(name("."), route(1, 6287), TTL)
        .https(name("."), icann, TTL)
        .address(name("."), direct_ip, TTL)
        .sign(&owner)
        .unwrap()];

    let direct = request(&owner).with_endpoint_filter(EndpointFilter::DirectOnly);
    assert_eq!(
        https_records(&resolve(&direct, &packets).unwrap().candidates),
        [HttpsEndpoint {
            target: EndpointTarget::DirectTls(vec![direct_ip]),
            priority: 1.try_into().unwrap(),
            port: 6287.try_into().unwrap(),
            protocols: vec![HttpProtocol::Http2, HttpProtocol::Http11],
        }]
    );

    let browser = request(&owner).with_endpoint_filter(EndpointFilter::IcannOnly);
    assert_eq!(
        https_records(&resolve(&browser, &packets).unwrap().candidates),
        [HttpsEndpoint {
            target: EndpointTarget::Icann {
                hostname: "homeserver.example".into(),
                address_hints: vec![ipv4.into(), ipv6.into()],
            },
            priority: 10.try_into().unwrap(),
            port: 8443.try_into().unwrap(),
            protocols: vec![HttpProtocol::Http11],
        }]
    );
}

#[test]
fn icann_only_skips_a_same_signer_address_target_with_a_cname() {
    let owner = key(1);
    let edge = format!("edge.{}", owner.to_z32());
    let packets = [SignedPacket::builder()
        .https(name("."), SVCB::new(1, name(&edge)), TTL)
        .https(name("."), SVCB::new(2, name("cdn.example")), TTL)
        .cname(name("edge"), name("alias.example"), TTL)
        .sign(&owner)
        .unwrap()];
    let browser = request(&owner).with_endpoint_filter(EndpointFilter::IcannOnly);
    let result = resolve(&browser, &packets).unwrap();
    let endpoints = https_records(&result.candidates);
    assert_eq!(endpoints.len(), 1);
    assert!(matches!(&endpoints[0].target,
        EndpointTarget::Icann { hostname, .. } if hostname == "cdn.example"));
    assert!(matches!(
        resolve(&request(&owner), &packets),
        Err(Error::Unsupported("routing CNAME"))
    ));
}

#[test]
fn a_filter_cannot_hide_a_malformed_direct_record() {
    let owner = key(1);
    let packet = SignedPacket::builder()
        .https(name("."), route(1, 0), TTL)
        .https(name("."), SVCB::new(10, name("homeserver.example")), TTL)
        .sign(&owner)
        .unwrap();
    let req = request(&owner).with_endpoint_filter(EndpointFilter::IcannOnly);
    assert!(matches!(
        resolve(&req, &[packet]),
        Err(Error::InvalidRecord("port zero"))
    ));
}

#[test]
fn alternate_target_addresses_do_not_supply_same_service_routes() {
    let alice = key(1);
    let mut alternate = SVCB::new(10, name("homeserver.pubky.app"));
    alternate.set_ipv4hint(&[u32::from(
        "192.0.2.99".parse::<std::net::Ipv4Addr>().unwrap(),
    )]);
    let builder = SignedPacket::builder().https(name("."), alternate, TTL);
    for builder in [
        builder.clone(),
        builder.https(name("."), route(1, 6287), TTL),
    ] {
        let packets = [proof(builder, &alice, 0, 0)];
        let req = request(&alice);
        let result = resolve(&req, &packets).unwrap();
        assert_eq!(https_records(&result.candidates).len(), 1);
        assert_eq!(
            https_records(&result.candidates)[0].target,
            EndpointTarget::Icann {
                hostname: "homeserver.pubky.app".into(),
                address_hints: vec!["192.0.2.99".parse().unwrap()]
            }
        );
        assert_eq!(https_records(&result.candidates)[0].port.get(), 443);
        assert!(matches!(
            resolve(
                &req.with_endpoint_filter(EndpointFilter::DirectOnly),
                &packets
            ),
            Err(Error::NoCompatibleEndpoint)
        ));
    }
}

#[test]
fn icann_routes_use_compatible_hostnames_in_priority_order() {
    let owner = key(1);
    let other_pubky = format!("app.{}", key(2).to_z32());
    let mut builder = SignedPacket::builder();
    for (priority, target) in [
        (20, "second.example"),
        (5, "FIRST.example"),
        (1, other_pubky.as_str()),
        (1, "_invalid.example"),
        (1, "127.0.0.1"),
        (1, "0x7f000001"),
    ] {
        builder = builder.https(name("."), SVCB::new(priority, name(target)), TTL);
    }
    let mut incompatible = SVCB::new(1, name("h3.example"));
    incompatible.set_no_default_alpn();
    incompatible.set_alpn(&["h3".try_into().unwrap()]);
    let packet = proof(builder.https(name("."), incompatible, TTL), &owner, 0, 0);
    let browser = request(&owner).with_endpoint_filter(EndpointFilter::IcannOnly);
    let result = resolve(&browser, &[packet]).unwrap();
    let targets: Vec<_> = https_records(&result.candidates)
        .iter()
        .map(|ep| ep.target.clone())
        .collect();
    assert_eq!(
        targets,
        [
            EndpointTarget::Icann {
                hostname: "first.example".into(),
                address_hints: vec![]
            },
            EndpointTarget::Icann {
                hostname: "second.example".into(),
                address_hints: vec![]
            },
        ]
    );
}

#[test]
fn hints_supply_routes_without_granting_tls_authority() {
    let alice = key(1);
    let mut svc = route(1, 443);
    svc.set_ipv4hint(&[u32::from(
        "203.0.113.10".parse::<std::net::Ipv4Addr>().unwrap(),
    )]);
    let packet = proof(
        SignedPacket::builder().https(name("."), svc, TTL),
        &alice,
        0,
        0,
    );
    let result = resolve(&request(&alice), &[packet]).unwrap();
    assert_eq!(result.service.public_key(), &alice.public_key());
    assert_eq!(result.tls_public_key, Some(alice.public_key()));
    assert_eq!(
        https_records(&result.candidates)[0].target,
        EndpointTarget::DirectTls(vec!["203.0.113.10".parse::<IpAddr>().unwrap()])
    );
}

#[test]
fn unaddressable_candidates_do_not_suppress_hinted_routes() {
    let alice = key(1);
    let hinted_ip: std::net::Ipv4Addr = "203.0.113.10".parse().unwrap();
    let mut hinted = route(2, 8443);
    hinted.set_ipv4hint(&[hinted_ip.into()]);
    let unaddressable = route(1, 443);

    for services in [
        [unaddressable.clone(), hinted.clone()],
        [hinted.clone(), unaddressable.clone()],
    ] {
        let mut builder = SignedPacket::builder();
        for svc in services {
            builder = builder.https(name("."), svc, TTL);
        }
        let packet = proof(builder, &alice, 0, 0);
        let result = resolve(&request(&alice), &[packet]).unwrap();
        assert_eq!(https_records(&result.candidates).len(), 1);
        let candidate = &https_records(&result.candidates)[0];
        assert_eq!(
            candidate.target,
            EndpointTarget::DirectTls(vec![IpAddr::V4(hinted_ip)])
        );
        assert_eq!(candidate.port.get(), 8443);
        assert_eq!(candidate.priority.get(), 2);
    }
}

#[test]
fn no_addresses_is_returned_when_all_compatible_candidates_lack_addresses() {
    let alice = key(1);
    let packet = proof(
        SignedPacket::builder()
            .https(name("."), route(1, 443), TTL)
            .https(name("."), route(2, 8443), TTL),
        &alice,
        0,
        0,
    );
    assert!(matches!(
        resolve(&request(&alice), &[packet]),
        Err(Error::NoAddresses)
    ));
}

#[test]
fn publication_timestamp_does_not_affect_record_ttl() {
    let alice = key(1);
    let signed = direct_builder()
        .timestamp(u64::MAX.into())
        .sign(&alice)
        .unwrap();
    let mut packet = signed;
    packet.set_last_seen(&now().into());
    assert!(resolve(&request(&alice), &[packet]).is_ok());
}

#[test]
fn address_deduplication_preserves_record_and_hint_order_across_ip_families() {
    let alice = key(1);
    let ipv4: std::net::Ipv4Addr = "203.0.113.10".parse().unwrap();
    let ipv6: std::net::Ipv6Addr = "2001:db8::1".parse().unwrap();
    let hinted: std::net::Ipv4Addr = "203.0.113.11".parse().unwrap();
    let mut svc = route(1, 443);
    svc.set_ipv4hint(&[ipv4.into(), hinted.into(), hinted.into()]);
    svc.set_ipv6hint(&[ipv6.into()]);
    let packet = proof(
        SignedPacket::builder()
            .https(name("."), svc, TTL)
            .aaaa(name("."), ipv6, TTL)
            .a(name("."), ipv4, TTL)
            .a(name("."), ipv4, TTL),
        &alice,
        0,
        0,
    );
    let result = resolve(&request(&alice), &[packet]).unwrap();
    assert_eq!(
        https_records(&result.candidates)[0].target,
        EndpointTarget::DirectTls(vec![IpAddr::V6(ipv6), IpAddr::V4(ipv4), IpAddr::V4(hinted)])
    );
}

#[test]
fn aliases_delegate_tls_and_preserve_authority_port_and_earliest_expiry() {
    let alice = key(1);
    let bob = key(2);
    let target = format!("edge.{}", bob.to_z32());
    let mut alias = SVCB::new(0, name(&target));
    alias.set_port(0); // Alias parameters must be ignored.
    let first = proof(
        SignedPacket::builder().https(name("_8443._https.app"), alias, 60),
        &alice,
        0,
        10,
    );
    let second = proof(
        SignedPacket::builder()
            .https(name("edge"), SVCB::new(1, name(".")), TTL)
            .https(name("edge"), SVCB::new(10, name("delegated.example")), TTL)
            .address(name("edge"), "203.0.113.11".parse().unwrap(), TTL),
        &bob,
        0,
        0,
    );
    let req = ResolutionRequest::new(
        format!("app.{}", alice.to_z32()).parse().unwrap(),
        8443,
        vec![HttpProtocol::Http11],
    )
    .unwrap();
    let packets = [first, second];
    let resolution = resolve(&req, &packets).unwrap();
    assert_eq!(&resolution.service, req.service());
    assert_eq!(resolution.tls_public_key, Some(bob.public_key()));
    assert_eq!(resolution.url_port, 8443);
    assert_eq!(https_records(&resolution.candidates)[0].port.get(), 8443);
    assert_eq!(
        https_records(&resolution.candidates)[0].target,
        EndpointTarget::DirectTls(vec!["203.0.113.11".parse::<IpAddr>().unwrap()])
    );
    assert_remaining_ttl(&resolution, 50);
    let browser = resolve(
        &req.with_endpoint_filter(EndpointFilter::IcannOnly),
        &packets,
    )
    .unwrap();
    assert_eq!(
        https_records(&browser.candidates),
        &https_records(&resolution.candidates)[1..]
    );
    assert_eq!(https_records(&browser.candidates).len(), 1);
    assert_eq!(
        https_records(&browser.candidates)[0].target,
        EndpointTarget::Icann {
            hostname: "delegated.example".into(),
            address_hints: vec![]
        }
    );
    assert_remaining_ttl(&browser, 50);
}

#[test]
fn aliases_within_one_packet_override_service_records_and_detect_loops() {
    let alice = key(1);
    let target = format!("edge.{}", alice.to_z32());
    let builder = direct_builder().https(name("."), SVCB::new(0, name(&target)), TTL);
    let packet = proof(
        builder
            .clone()
            .https(name("edge"), route(1, 8443), TTL)
            .address(name("edge"), "203.0.113.11".parse().unwrap(), TTL),
        &alice,
        0,
        0,
    );
    let resolution = resolve(&request(&alice), &[packet]).unwrap();
    assert_eq!(https_records(&resolution.candidates)[0].port.get(), 8443);
    let packet = proof(
        builder.https(name("edge"), SVCB::new(0, name(&alice.to_z32())), TTL),
        &alice,
        0,
        0,
    );
    assert!(matches!(
        resolve(&request(&alice), &[packet]),
        Err(Error::InvalidRecord("HTTPS alias loop"))
    ));
}

#[test]
fn alias_chains_are_bounded_and_missing_or_expired_targets_fail() {
    let keys: Vec<_> = (1..=33).map(key).collect();
    let mut packets: Vec<_> = keys
        .windows(2)
        .map(|pair| {
            proof(
                SignedPacket::builder().https(
                    name("."),
                    SVCB::new(0, name(&pair[1].to_z32())),
                    TTL,
                ),
                &pair[0],
                0,
                0,
            )
        })
        .collect();
    assert!(matches!(
        resolve(&request(&keys[0]), &packets[..1]),
        Err(Error::MissingPacket(_))
    ));
    assert!(matches!(
        resolve(&request(&keys[0]), &packets),
        Err(Error::InvalidRecord("HTTPS alias chain exceeds 32 names"))
    ));
    packets.truncate(31);
    packets.push(proof(direct_builder(), &keys[31], 0, 0));
    assert_eq!(
        resolve(&request(&keys[0]), &packets)
            .unwrap()
            .tls_public_key,
        Some(keys[31].public_key())
    );
    packets[1].set_last_seen(&(now() - Duration::from_secs(TTL as u64 + 1)).into());
    assert!(matches!(
        resolve(&request(&keys[0]), &packets),
        Err(Error::ExpiredRecord)
    ));
}

#[test]
fn multiple_aliases_choose_first_signed_record_for_repeatable_bundle_replay() {
    let alice = key(1);
    let bob = key(2);
    let packet = proof(
        direct_builder()
            .https(name("."), SVCB::new(0, name(&bob.to_z32())), TTL)
            .https(name("."), SVCB::new(0, name("unavailable.example")), TTL),
        &alice,
        0,
        0,
    );
    let target = proof(direct_builder(), &bob, 0, 0);
    assert!(resolve(&request(&alice), &[packet.clone(), target]).is_ok());
    let cycle = proof(
        SignedPacket::builder().https(name("."), SVCB::new(0, name(&alice.to_z32())), TTL),
        &bob,
        0,
        0,
    );
    assert!(matches!(
        resolve(&request(&alice), &[packet, cycle]),
        Err(Error::InvalidRecord("HTTPS alias loop"))
    ));
}

#[test]
fn expired_packets_cannot_authorize_terminal_routing_errors() {
    let alice = key(1);
    let builders = [
        // Missing routing records, explicit unavailability, and DNS
        // delegations must all permit a cache refresh once their evidence expires.
        SignedPacket::builder().address(name("."), "203.0.113.10".parse().unwrap(), TTL),
        SignedPacket::builder().https(name("."), SVCB::new(0, name(".")), TTL),
        SignedPacket::builder().https(name("."), SVCB::new(0, name("edge.example")), TTL),
    ];
    for builder in builders {
        let packet = proof(builder, &alice, 0, u64::from(TTL) + 1);
        assert!(matches!(
            resolve(&request(&alice), &[packet]),
            Err(Error::ExpiredRecord)
        ));
    }
}

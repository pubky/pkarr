//! Provider traversal, resource bounds, failure propagation, and cancellation.

use std::{
    collections::HashMap,
    future::pending,
    io,
    sync::{
        atomic::{AtomicBool, Ordering},
        Arc, Mutex,
    },
    time::{Duration, SystemTime},
};

use futures_lite::future::{block_on, poll_once};
use pkarr::{
    dns::{
        rdata::{SVCParam, SVCB},
        Label, Name,
    },
    Keypair, SignedPacket, SignedPacketBuilder,
};
use pkresolve::{
    resolve_https_endpoints, resolve_https_endpoints_async, resolve_service_bindings,
    resolve_service_bindings_async, AsyncPacketProvider, EndpointCandidates, EndpointTarget, Error,
    HttpProtocol, HttpsEndpoint, PacketProvider, PublicKey, ResolutionRequest,
    ServiceBindingResolution, ServiceName, ServiceTarget,
};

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
fn proof(builder: SignedPacketBuilder, key: &Keypair) -> SignedPacket {
    let mut packet = builder.timestamp(now().into()).sign(key).unwrap();
    packet.set_last_seen(&now().into());
    packet
}
fn request(key: &Keypair) -> ResolutionRequest {
    ResolutionRequest::new(
        key.to_z32().parse().unwrap(),
        443,
        vec![HttpProtocol::Http11],
    )
    .unwrap()
}
fn packet_cache(packets: Vec<SignedPacket>) -> HashMap<PublicKey, Arc<SignedPacket>> {
    packets
        .into_iter()
        .map(|packet| (packet.public_key(), Arc::new(packet)))
        .collect()
}
fn delegated(alice: &Keypair, provider: &Keypair) -> Vec<SignedPacket> {
    let target = format!("_443._tcp.{}", provider.to_z32());
    let alternate = format!("_8443._tcp.{}", provider.to_z32());
    let mut svc = SVCB::new(2, ".".try_into().unwrap());
    svc.set_port(8443);
    vec![
        proof(
            SignedPacket::builder()
                .https(
                    ".".try_into().unwrap(),
                    SVCB::new(1, ".".try_into().unwrap()),
                    300,
                )
                .https(".".try_into().unwrap(), svc, 300)
                .address(
                    ".".try_into().unwrap(),
                    "203.0.113.10".parse().unwrap(),
                    300,
                )
                .cname(
                    "_443._tcp".try_into().unwrap(),
                    target.as_str().try_into().unwrap(),
                    300,
                )
                .cname(
                    "_8443._tcp".try_into().unwrap(),
                    alternate.as_str().try_into().unwrap(),
                    300,
                ),
            alice,
        ),
        proof(SignedPacket::builder(), provider),
    ]
}

enum Reply {
    Packet(Arc<SignedPacket>),
    Failed,
    Pending,
}
struct TestProvider {
    replies: HashMap<PublicKey, Reply>,
    requests: Mutex<Vec<PublicKey>>,
    cancelled: AtomicBool,
}
impl TestProvider {
    fn new(proofs: &[SignedPacket]) -> Self {
        Self {
            replies: proofs
                .iter()
                .map(|proof| (proof.public_key(), Reply::Packet(Arc::new(proof.clone()))))
                .collect(),
            requests: Mutex::new(Vec::new()),
            cancelled: AtomicBool::new(false),
        }
    }
    fn requested(&self) -> Vec<PublicKey> {
        self.requests.lock().unwrap().clone()
    }
}
struct DropFlag<'a>(&'a AtomicBool);
impl Drop for DropFlag<'_> {
    fn drop(&mut self) {
        self.0.store(true, Ordering::SeqCst);
    }
}
impl AsyncPacketProvider for TestProvider {
    type Error = io::Error;
    async fn get_packet(&self, key: &PublicKey) -> Result<Option<Arc<SignedPacket>>, io::Error> {
        self.requests.lock().unwrap().push(key.clone());
        match self.replies.get(key) {
            Some(Reply::Packet(proof)) => {
                futures_lite::future::yield_now().await;
                Ok(Some(proof.clone()))
            }
            Some(Reply::Failed) => Err(io::Error::new(io::ErrorKind::TimedOut, "source timed out")),
            Some(Reply::Pending) => {
                let _guard = DropFlag(&self.cancelled);
                pending().await
            }
            None => Ok(None),
        }
    }
}

fn binding(priority: u16, target: &str) -> SVCB<'_> {
    SVCB::new(priority, Name::new(target).unwrap())
}

#[test]
fn service_mode_resolves_target_addresses_without_following_https_or_changing_tls_key() {
    let identity = key(1);
    let router = key(2);
    let host = key(3);
    let target = format!("edge.{}", host.to_z32());
    let owner = Name::new(".").unwrap();
    let edge_ip = "2001:db8::1".parse().unwrap();
    let root_ip = "192.0.2.10".parse().unwrap();
    let hint = std::net::Ipv4Addr::new(192, 0, 2, 20);
    let mut edge_route = binding(1, &target).with_param(SVCParam::Port(8443));
    edge_route.set_ipv4hint(&[hint.into()]);
    let packets = [
        proof(
            SignedPacket::builder().https(owner.clone(), binding(0, &router.to_z32()), 300),
            &identity,
        ),
        proof(
            SignedPacket::builder()
                .https(owner.clone(), binding(10, &host.to_z32()), 300)
                .https(owner.clone(), edge_route, 300),
            &router,
        ),
        proof(
            SignedPacket::builder()
                .address(owner.clone(), root_ip, 60)
                .address(Name::new("EdGe").unwrap(), edge_ip, 60)
                .https(Name::new("edge").unwrap(), binding(0, "."), 60)
                .https(owner, binding(1, "wrong.example"), 60),
            &host,
        ),
    ];
    let source = TestProvider::new(&packets);
    let cache = packet_cache(packets.to_vec());
    let req = request(&identity);
    for result in [
        resolve_https_endpoints(&req, &cache).unwrap(),
        block_on(resolve_https_endpoints_async(&req, &source)).unwrap(),
    ] {
        assert_eq!(result.service, *req.service());
        assert_eq!(result.tls_public_key, Some(router.public_key()));
        let endpoints = https_records(&result.candidates);
        assert_eq!(endpoints.len(), 2);
        assert_eq!(
            endpoints[0].target,
            EndpointTarget::DirectTls(vec![edge_ip, hint.into()])
        );
        assert_eq!(endpoints[0].port.get(), 8443);
        assert_eq!(
            endpoints[1].target,
            EndpointTarget::DirectTls(vec![root_ip])
        );
        assert_eq!(endpoints[1].port.get(), 443);
        assert!(result.expires_at <= std::time::Instant::now() + Duration::from_secs(60));
    }
    assert_eq!(
        source.requested(),
        [
            identity.public_key(),
            router.public_key(),
            host.public_key()
        ]
    );

    let mut missing = cache;
    missing.remove(&host.public_key());
    assert!(matches!(resolve_https_endpoints(&req, &missing),
        Err(Error::MissingPacket(key)) if *key == host.public_key()));
    let mut expired = packets[2].clone();
    expired.set_last_seen(&(now() - Duration::from_secs(61)).into());
    missing.insert(host.public_key(), Arc::new(expired));
    assert!(matches!(
        resolve_https_endpoints(&req, &missing),
        Err(Error::ExpiredRecord)
    ));
}

#[test]
fn address_cname_stops_lookup_as_soon_as_its_packet_is_available() {
    let router = key(1);
    let host = key(2);
    let missing = key(3);
    let apex = Name::new(".").unwrap();
    let cname = |builder: SignedPacketBuilder| {
        builder.cname(
            Name::new("edge").unwrap(),
            Name::new("alias.example").unwrap(),
            300,
        )
    };
    for address_owner in [&router, &host] {
        let edge = format!("edge.{}", address_owner.to_z32());
        let routes = SignedPacket::builder()
            .https(apex.clone(), binding(1, &edge), 300)
            .https(apex.clone(), binding(2, &missing.to_z32()), 300);
        let (packets, expected_lookups) = if address_owner.public_key() == router.public_key() {
            (
                vec![proof(cname(routes), &router)],
                vec![router.public_key()],
            )
        } else {
            (
                vec![
                    proof(routes, &router),
                    proof(cname(SignedPacket::builder()), &host),
                ],
                vec![router.public_key(), host.public_key()],
            )
        };
        let source = TestProvider::new(&packets);
        let request = request(&router);
        for result in [
            resolve_https_endpoints(&request, &packet_cache(packets)),
            block_on(resolve_https_endpoints_async(&request, &source)),
        ] {
            assert!(matches!(result, Err(Error::Unsupported("routing CNAME"))));
        }
        assert_eq!(source.requested(), expected_lookups);
    }
}

#[test]
fn a_service_target_within_the_routing_packet_needs_no_second_lookup() {
    let owner = key(1);
    let edge = format!("edge.{}", owner.to_z32());
    let ip = "192.0.2.1".parse().unwrap();
    let packet = proof(
        SignedPacket::builder()
            .https(Name::new(".").unwrap(), binding(1, &edge), 300)
            .address(Name::new("edge").unwrap(), ip, 300),
        &owner,
    );
    let provider = TestProvider::new(&[packet]);
    let result = block_on(resolve_https_endpoints_async(&request(&owner), &provider)).unwrap();
    assert_eq!(
        https_records(&result.candidates)[0].target,
        EndpointTarget::DirectTls(vec![ip])
    );
    assert_eq!(provider.requested(), [owner.public_key()]);
}

#[test]
fn service_bindings_follow_only_svcb_aliases_and_preserve_signed_parameters() {
    let alice = key(1);
    let bob = key(2);
    let start: ServiceName = format!("_8443._example.{}", alice.to_z32())
        .parse()
        .unwrap();
    let owner: ServiceName = format!("edge.{}", bob.to_z32()).parse().unwrap();
    let name = "_8443._example".try_into().unwrap();
    let first = proof(
        SignedPacket::builder().svcb(name, binding(0, owner.as_str()), 60),
        &alice,
    );
    // A positive-priority key target is itself a binding. Only aliases are followed.
    let other_key = key(3).to_z32();
    let mut preferred = binding(1, other_key.as_str());
    preferred.set_port(6287);
    preferred.set_alpn(&["custom".try_into().unwrap()]);
    preferred.set_mandatory([65400].into_iter());
    preferred.set_param(SVCParam::Unknown(65400, b"opaque"[..].into()));
    let alternate = binding(10, ".");
    let edge = Name::new("edge").unwrap();
    let second = proof(
        SignedPacket::builder()
            .https(edge.clone(), binding(0, "."), 900)
            .svcb(edge.clone(), alternate.clone(), 900)
            .svcb(edge, preferred.clone(), 900)
            .address(
                Name::new("EdGe").unwrap(),
                "203.0.113.20".parse().unwrap(),
                900,
            ),
        &bob,
    );
    let packets = vec![first, second];
    let source = TestProvider::new(&packets);
    let cache = packet_cache(packets);
    let before = std::time::Instant::now();
    for result in [
        resolve_service_bindings(&start, &cache).unwrap(),
        block_on(resolve_service_bindings_async(&start, &source)).unwrap(),
    ] {
        let ServiceBindingResolution::Bindings(result) = result else {
            panic!("expected signed bindings");
        };
        assert_eq!(result.owner(), &owner);
        let mut bindings = result.iter();
        assert_eq!(bindings.len(), 2);
        let explicit = bindings.next().unwrap();
        assert_eq!(explicit.record(), &preferred);
        assert_eq!(
            explicit.effective_target().unwrap(),
            ServiceTarget::Pubky(other_key.parse().unwrap())
        );
        let same_owner = bindings.next().unwrap();
        assert_eq!(same_owner.record(), &alternate);
        let ServiceTarget::Pubky(target) = same_owner.effective_target().unwrap() else {
            panic!("a root target should use the final signed owner");
        };
        assert_eq!(&target, result.owner());
        let packet = &cache[target.public_key()];
        assert!(packet.all_resource_records().any(|rr| {
            matches!(&rr.rdata, pkarr::dns::rdata::RData::A(_)) && target.matches_dns_name(&rr.name)
        }));
        assert!(result.expires_at > before);
        assert!(result.expires_at <= std::time::Instant::now() + Duration::from_secs(60));
    }
    assert_eq!(source.requested(), [alice.public_key(), bob.public_key()]);
}

#[test]
fn service_targets_preserve_dns_labels_and_reject_invalid_pubky_names() {
    let owner = key(1);
    let key_label = owner.to_z32();
    let qname = format!("_demo.{key_label}").parse().unwrap();
    // Both names contain one wire label with a literal dot.
    let scoped_label = Label::new_unchecked(b"edge.app");
    let dns = Name::new_with_labels(&[scoped_label.clone(), Label::new(b"example").unwrap()]);
    let invalid = Name::new_with_labels(&[scoped_label, Label::new(key_label.as_bytes()).unwrap()]);
    let name = Name::new("_demo").unwrap();
    let packet = proof(
        SignedPacket::builder()
            .svcb(name.clone(), SVCB::new(1, dns.clone()), 300)
            .svcb(name, SVCB::new(2, invalid), 300),
        &owner,
    );
    let ServiceBindingResolution::Bindings(result) =
        resolve_service_bindings(&qname, &packet_cache(vec![packet])).unwrap()
    else {
        panic!("expected ServiceMode bindings");
    };
    let mut bindings = result.iter();
    assert_eq!(
        bindings.next().unwrap().effective_target().unwrap(),
        ServiceTarget::Dns(dns.into_owned())
    );
    assert!(matches!(
        bindings.next().unwrap().effective_target(),
        Err(Error::InvalidRecord("invalid Pubky service target"))
    ));
}

#[test]
fn missing_alias_evidence_and_no_svcb_at_the_final_name_are_distinct() {
    let alice = key(1);
    let bob = key(2);
    let target = bob.to_z32();
    let start = format!("_example.{}", alice.to_z32()).parse().unwrap();
    let alias = proof(
        SignedPacket::builder().svcb(
            "_example".try_into().unwrap(),
            binding(0, target.as_str()),
            300,
        ),
        &alice,
    );
    let mut cache = packet_cache(vec![alias]);
    assert!(
        matches!(resolve_service_bindings(&start, &cache), Err(Error::MissingPacket(key)) if *key == bob.public_key())
    );

    let packet = proof(
        SignedPacket::builder()
            .https(".".try_into().unwrap(), binding(1, "."), 300)
            .svcb("other".try_into().unwrap(), binding(1, "."), 300),
        &bob,
    );
    cache.insert(bob.public_key(), Arc::new(packet));
    assert!(matches!(
        resolve_service_bindings(&start, &cache),
        Err(Error::NoCompatibleEndpoint)
    ));
}

#[test]
fn service_binding_can_advertise_a_public_dns_endpoint() {
    let owner = key(1);
    let qname = format!("_pubky.{}", owner.to_z32()).parse().unwrap();
    let endpoint = binding(1, "homeserver.example").with_param(SVCParam::Port(8443));
    let packet = proof(
        SignedPacket::builder().svcb("_pubky".try_into().unwrap(), endpoint.clone(), 300),
        &owner,
    );
    let ServiceBindingResolution::Bindings(result) =
        resolve_service_bindings(&qname, &packet_cache(vec![packet])).unwrap()
    else {
        panic!("expected a ServiceMode binding");
    };
    assert_eq!(result.owner(), &qname);
    let mut bindings = result.iter();
    assert_eq!(bindings.len(), 1);
    assert_eq!(bindings.next().unwrap().record(), &endpoint);
}

#[test]
fn dns_alias_returns_the_exact_svcb_query_name_and_signed_chain_deadline() {
    let alice = key(1);
    let bob = key(2);
    let start = format!("_pubky.{}", alice.to_z32()).parse().unwrap();
    let next = format!("edge.{}", bob.to_z32());
    let target = Name::new("_custom.Example.org").unwrap();
    let edge = Name::new("edge").unwrap();
    let packets = vec![
        proof(
            SignedPacket::builder().svcb(
                "_pubky".try_into().unwrap(),
                binding(0, next.as_str()),
                60,
            ),
            &alice,
        ),
        proof(
            SignedPacket::builder()
                .svcb(edge.clone(), binding(1, "."), 900)
                .svcb(edge, SVCB::new(0, target.clone()), 900),
            &bob,
        ),
    ];
    let source = TestProvider::new(&packets);
    let cache = packet_cache(packets);
    let before = std::time::Instant::now();
    for result in [
        resolve_service_bindings(&start, &cache).unwrap(),
        block_on(resolve_service_bindings_async(&start, &source)).unwrap(),
    ] {
        let ServiceBindingResolution::DnsAlias {
            target: name,
            expires_at,
        } = result
        else {
            panic!("expected the DNS alias to take precedence over local bindings");
        };
        assert_eq!(name, target);
        assert!(expires_at > before);
        assert!(expires_at <= std::time::Instant::now() + Duration::from_secs(60));
    }
    assert_eq!(source.requested(), [alice.public_key(), bob.public_key()]);
}

#[test]
fn svcb_aliases_override_local_service_records() {
    let alice = key(1);
    let owner = alice.to_z32();
    let qname = owner.parse().unwrap();
    let resolve_alias = |target: &str| {
        let packet = proof(
            SignedPacket::builder()
                .svcb(".".try_into().unwrap(), binding(1, "."), 300)
                .svcb(
                    ".".try_into().unwrap(),
                    SVCB::new(0, Name::new_unchecked(target)),
                    300,
                ),
            &alice,
        );
        resolve_service_bindings(&qname, &packet_cache(vec![packet]))
    };
    assert!(matches!(resolve_alias("."), Err(Error::ServiceUnavailable)));
    assert!(matches!(
        resolve_alias(&owner),
        Err(Error::InvalidRecord("SVCB alias loop"))
    ));
    assert!(matches!(
        resolve_alias(&format!("-edge.{owner}")),
        Err(Error::InvalidRecord("invalid Pubky alias target"))
    ));
}

#[test]
fn resolution_only_queries_the_destination_packet() {
    let alice = key(1);
    let provider = key(2);
    let proofs = delegated(&alice, &provider);
    let source = TestProvider::new(&proofs);
    let result = block_on(resolve_https_endpoints_async(&request(&alice), &source)).unwrap();
    assert_eq!(source.requested(), vec![alice.public_key()]);
    assert_eq!(https_records(&result.candidates).len(), 2);
    assert_eq!(result.service.public_key(), &alice.public_key());
    assert_eq!(&result.service, request(&alice).service());
}

#[test]
fn response_bundle_uses_the_same_resolution_path_without_network_fallback() {
    let alice = key(1);
    let provider = key(2);
    let proofs = delegated(&alice, &provider);
    let bundle = packet_cache(proofs.clone());
    let result = resolve_https_endpoints(&request(&alice), &bundle).unwrap();
    assert_eq!(https_records(&result.candidates).len(), 2);
    // Delegation targets are not required for direct destination-key TLS.
    let destination_only = packet_cache(proofs[..1].to_vec());
    assert!(resolve_https_endpoints(&request(&alice), &destination_only).is_ok());
}

#[test]
fn missing_destination_packet_is_an_error() {
    let alice = key(1);
    let source = TestProvider::new(&[]);
    assert!(matches!(
        block_on(resolve_https_endpoints_async(&request(&alice), &source)),
        Err(Error::MissingPacket(_))
    ));
    assert_eq!(source.requested().len(), 1);
}

#[test]
fn resolver_does_not_repeat_provider_packet_validation() {
    let alice = key(1);
    let mut proofs = delegated(&alice, &key(2));
    let mut bytes = proofs[0].serialize();
    bytes[8 + 40] ^= 1;
    proofs[0] = SignedPacket::deserialize(&bytes).unwrap();
    // This deliberately violates the provider contract to confirm that the
    // resolver interprets supplied packets rather than rechecking signatures.
    let source = TestProvider::new(&proofs);
    assert!(block_on(resolve_https_endpoints_async(&request(&alice), &source)).is_ok());
}

#[test]
fn provider_error_keeps_its_underlying_failure() {
    let alice = key(1);
    let mut source = TestProvider::new(&[]);
    source.replies.insert(alice.public_key(), Reply::Failed);
    let error = block_on(resolve_https_endpoints_async(&request(&alice), &source)).unwrap_err();
    let Error::Provider { key, source } = error else {
        panic!("expected provider error");
    };
    assert_eq!(*key, alice.public_key());
    assert_eq!(
        source.downcast_ref::<io::Error>().unwrap().kind(),
        io::ErrorKind::TimedOut
    );
}

#[test]
fn synchronous_provider_needs_no_sync_bound_and_preserves_errors() {
    struct FailingProvider {
        requests: std::cell::RefCell<Vec<PublicKey>>,
    }
    impl PacketProvider for FailingProvider {
        type Error = io::Error;

        fn get_packet(&self, key: &PublicKey) -> Result<Option<Arc<SignedPacket>>, io::Error> {
            self.requests.borrow_mut().push(key.clone());
            Err(io::Error::new(io::ErrorKind::TimedOut, "source timed out"))
        }
    }

    let alice = key(1);
    let provider = FailingProvider {
        requests: Default::default(),
    };
    let source: &dyn PacketProvider<Error = io::Error> = &provider;
    let error = resolve_https_endpoints(&request(&alice), source).unwrap_err();
    let Error::Provider { key, source } = error else {
        panic!("expected provider error");
    };
    assert_eq!(*key, alice.public_key());
    assert_eq!(provider.requests.into_inner(), vec![alice.public_key()]);
    assert_eq!(
        source.downcast_ref::<io::Error>().unwrap().kind(),
        io::ErrorKind::TimedOut
    );
}

#[test]
fn async_lookup_can_suspend_then_return_the_same_routes_as_sync_lookup() {
    let alice = key(1);
    let proofs = delegated(&alice, &key(2));
    let cache = packet_cache(proofs.clone());
    let provider = TestProvider::new(&proofs);
    let req = request(&alice);
    let sync_result = resolve_https_endpoints(&req, &cache).unwrap();

    let mut future = Box::pin(resolve_https_endpoints_async(&req, &provider));
    assert!(block_on(poll_once(future.as_mut())).is_none());
    let async_result = block_on(future).unwrap();

    assert_eq!(async_result.service, sync_result.service);
    assert_eq!(async_result.url_port, sync_result.url_port);
    assert_eq!(async_result.tls_public_key, sync_result.tls_public_key);
    assert_eq!(async_result.candidates, sync_result.candidates);
}

#[test]
fn time_waiting_for_the_provider_counts_against_record_ttl() {
    use std::{convert::Infallible, future::poll_fn, task::Poll};

    struct DelayedProvider {
        packet: Arc<SignedPacket>,
        ready: AtomicBool,
    }
    impl AsyncPacketProvider for DelayedProvider {
        type Error = Infallible;
        async fn get_packet(&self, _: &PublicKey) -> Result<Option<Arc<SignedPacket>>, Infallible> {
            poll_fn(|_| {
                if self.ready.load(Ordering::SeqCst) {
                    Poll::Ready(Ok(Some(self.packet.clone())))
                } else {
                    Poll::Pending
                }
            })
            .await
        }
    }
    let alice = key(1);
    let packet = proof(
        SignedPacket::builder()
            .https(
                ".".try_into().unwrap(),
                SVCB::new(1, ".".try_into().unwrap()),
                300,
            )
            .address(".".try_into().unwrap(), "203.0.113.10".parse().unwrap(), 1),
        &alice,
    );
    let source = DelayedProvider {
        packet: Arc::new(packet),
        ready: AtomicBool::new(false),
    };
    let req = request(&alice);
    let mut future = Box::pin(resolve_https_endpoints_async(&req, &source));
    assert!(block_on(poll_once(future.as_mut())).is_none());
    std::thread::sleep(Duration::from_millis(1100));
    source.ready.store(true, Ordering::SeqCst);
    assert!(matches!(block_on(future), Err(Error::ExpiredRecord)));
}

#[test]
fn dropping_resolution_drops_pending_lookup_without_further_queries() {
    let alice = key(1);
    let mut source = TestProvider::new(&[]);
    source.replies.insert(alice.public_key(), Reply::Pending);
    let req = request(&alice);
    let mut future = Box::pin(resolve_https_endpoints_async(&req, &source));
    fn requires_send<T: Send>(_: &T) {}
    requires_send(&future);
    assert!(block_on(poll_once(future.as_mut())).is_none());
    assert_eq!(source.requested(), vec![alice.public_key()]);
    assert!(!source.cancelled.load(Ordering::SeqCst));
    drop(future);
    assert!(source.cancelled.load(Ordering::SeqCst));
    assert_eq!(source.requested().len(), 1);
}

#[test]
fn cache_clones_and_bundle_lookups_share_the_decoded_packet() {
    let alice = key(1);
    let proofs = delegated(&alice, &key(2));
    let bundle = packet_cache(proofs.clone());
    let first = bundle.get_packet(&alice.public_key()).unwrap().unwrap();
    let second = bundle.get_packet(&alice.public_key()).unwrap().unwrap();
    assert!(Arc::ptr_eq(&first, &second));
    let cloned = first.clone();
    assert!(Arc::ptr_eq(&first, &cloned));
    assert_eq!(first.last_seen(), cloned.last_seen());
}

#[test]
fn local_cache_miss_can_be_filled_from_a_server_bundle_before_retrying() {
    let alice = key(1);
    let provider = key(2);
    let proofs = delegated(&alice, &provider);
    let mut cache = HashMap::new();
    assert!(matches!(resolve_https_endpoints(&request(&alice), &cache),
        Err(Error::MissingPacket(missing)) if *missing == alice.public_key()));
    // Represents the HTTP adapter obtaining a complete /v1/resolve response.
    let response = packet_cache(proofs.clone());
    for packet in response.values() {
        cache.insert(packet.public_key(), packet.clone());
    }
    let result = resolve_https_endpoints(&request(&alice), &cache).unwrap();
    assert_eq!(https_records(&result.candidates).len(), 2);
    let key = provider.public_key();
    assert!(Arc::ptr_eq(&cache[&key], &response[&key]));
}

#[test]
fn expired_cached_packets_are_rejected_and_can_be_replaced_from_server() {
    let alice = key(1);
    let proofs = delegated(&alice, &key(2));
    let mut expired = proofs[0].clone();
    expired.set_last_seen(&(now() - Duration::from_secs(601)).into());
    let mut cache = HashMap::from([(alice.public_key(), Arc::new(expired))]);
    assert!(matches!(
        resolve_https_endpoints(&request(&alice), &cache),
        Err(Error::ExpiredRecord)
    ));
    let response = packet_cache(proofs.clone());
    for packet in response.values() {
        cache.insert(packet.public_key(), packet.clone());
    }
    assert!(resolve_https_endpoints(&request(&alice), &cache).is_ok());
    // TTL expiry is also checked on an otherwise cryptographically valid cache hit.
    let mut expired = proofs[0].clone();
    expired.set_last_seen(&(now() - Duration::from_secs(301)).into());
    cache.insert(alice.public_key(), Arc::new(expired));
    assert!(matches!(
        resolve_https_endpoints(&request(&alice), &cache),
        Err(Error::ExpiredRecord)
    ));
}

#[test]
fn unsupported_protocols_are_filtered_without_tls_lookups() {
    use pkarr::dns::rdata::SVCParam;

    let alice = key(1);
    let mut http3 = SVCB::new(1, ".".try_into().unwrap()).with_param(SVCParam::NoDefaultAlpn);
    http3.set_alpn(&["h3".try_into().unwrap()]);
    http3.set_port(8443);
    let missing_delegate = format!("_8443._tcp.{}", key(2).to_z32());
    let packet = proof(
        SignedPacket::builder()
            .https(".".try_into().unwrap(), http3, 300)
            .https(
                ".".try_into().unwrap(),
                SVCB::new(2, ".".try_into().unwrap()),
                300,
            )
            .address(
                ".".try_into().unwrap(),
                "203.0.113.10".parse().unwrap(),
                300,
            )
            .cname(
                "_8443._tcp".try_into().unwrap(),
                missing_delegate.as_str().try_into().unwrap(),
                300,
            ),
        &alice,
    );
    let source = TestProvider::new(&[packet]);
    let result = block_on(resolve_https_endpoints_async(&request(&alice), &source)).unwrap();
    assert_eq!(source.requested(), vec![alice.public_key()]);
    let candidates = https_records(&result.candidates);
    assert_eq!(candidates.len(), 1);
    assert_eq!(candidates[0].port.get(), 443);
    assert_eq!(candidates[0].protocols.as_slice(), &[HttpProtocol::Http11]);
}

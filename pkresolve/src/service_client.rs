//! Cache-first resolution and the non-streaming PKResolve service protocol.
//!
//! Available with the `service-client` feature.
//!
//! Call [`ServiceClient::prepare`], fetch a bundle when needed, then call
//! [`ServiceClient::accept_bundle`]. The client owns protocol handling and caching.
//! Packets are deserialized and their signatures verified before resolution.
//! The unsigned `last_seen` metadata is preserved, not authenticated.

mod bundle_packets;

use std::{collections::HashMap, sync::Arc, time::Instant};

use crate::service_protocol::{BundleResolution, RelayDiagnostic, BUNDLE_SCHEMA};
use crate::{EndpointFilter, PublicKey, Resolution, ResolutionRequest, SignedPacket};
use bundle_packets::BundlePackets;

/// A response could not be decoded or prove the requested resolution.
#[derive(Debug, thiserror::Error)]
#[non_exhaustive]
pub enum Error {
    /// Invalid JSON or missing response fields.
    #[error("invalid bundle JSON: {0}")]
    Json(#[from] serde_json::Error),
    /// A packet is not standard base64.
    #[error("invalid packet encoding: {0}")]
    Base64(#[from] base64::DecodeError),
    /// PKARR could not deserialize a packet.
    #[error("invalid signed packet: {0}")]
    Packet(#[from] pkarr::dns::SimpleDnsError),
    /// A decoded packet's signature does not authenticate its signed contents.
    #[error("packet signature verification failed: {0}")]
    Verification(#[from] pkarr::errors::SignedPacketVerifyError),
    /// The response uses a different protocol revision.
    #[error("unsupported bundle schema: {0}")]
    UnsupportedSchema(u32),
    /// Each key must occur once in a response.
    #[error("duplicate packet for {0}")]
    DuplicatePacket(String),
    /// Local resolution failed during preparation or replay.
    #[error("bundle resolution failed: {0}")]
    Resolution(#[from] crate::Error),
    /// Replay requires an owner packet missing from a success or error bundle.
    #[error("incomplete bundle: missing packet for {key}{}", relay_diagnostic_suffix(.relay.as_ref()))]
    IncompleteBundle {
        /// Next owner required by local traversal of the original request.
        key: Box<PublicKey>,
        /// Unauthenticated explanation supplied with an error bundle.
        relay: Option<RelayDiagnostic>,
    },
    /// Replay of the relay's unfiltered request succeeded despite its reported failure.
    #[error("error bundle resolves successfully (relay reported HTTP {}: {})", .0.status, .0.message)]
    ConflictingOutcome(RelayDiagnostic),
}

fn relay_diagnostic_suffix(relay: Option<&RelayDiagnostic>) -> String {
    match relay {
        Some(relay) => format!(" (relay reported HTTP {}: {})", relay.status, relay.message),
        None => String::new(),
    }
}

/// Result of checking the local cache for an original request.
#[derive(Debug)]
pub enum Preparation {
    /// Fresh endpoints are available without contacting the service.
    Ready(Resolution),
    /// The host must fetch one complete bundle for this request.
    Fetch(BundleRequest),
}

/// A validated original request and its service request body.
/// Keep this value until the HTTP response arrives; it binds bundle acceptance
/// to the original service, URL port, protocol preferences, and local endpoint filter.
#[derive(Debug)]
pub struct BundleRequest {
    request: ResolutionRequest,
    body: String,
}

impl BundleRequest {
    /// JSON body to POST to the configured HTTPS `/v1/resolve` endpoint.
    pub fn body(&self) -> &str {
        &self.body
    }
}

/// Resolution state with a decoded packet cache. Performs no network I/O.
#[derive(Debug, Default)]
pub struct ServiceClient {
    packets: HashMap<PublicKey, Arc<SignedPacket>>,
}

impl ServiceClient {
    /// Resolve from cache or prepare a bundle fetch. Only missing or expired
    /// packets require HTTP; other resolution errors remain terminal.
    ///
    /// # Errors
    /// Propagates request encoding and terminal resolution failures.
    pub fn prepare(&self, request: ResolutionRequest) -> Result<Preparation, Error> {
        match crate::resolve_https_endpoints(&request, &self.packets) {
            Ok(resolution) => Ok(Preparation::Ready(resolution)),
            Err(crate::Error::MissingPacket(_) | crate::Error::ExpiredRecord) => {
                let body = serde_json::to_string(request.relay_request())?;
                Ok(Preparation::Fetch(BundleRequest { request, body }))
            }
            Err(error) => Err(error.into()),
        }
    }

    /// Verify and replay a success or error bundle for its retained request.
    /// On success, cache only the owner packets consulted during replay.
    /// Native `last_seen` values are preserved. Replay uses only the supplied
    /// packets and performs no I/O.
    ///
    /// Successful bundles update the cache in acceptance order. A delayed
    /// bundle with an older packet for the same key can return an older route
    /// and replace the newer packet used by subsequent [`Self::prepare`] calls.
    ///
    /// # Errors
    /// A missing owner packet yields [`Error::IncompleteBundle`], with the
    /// relay diagnostic when supplied. Other resolution errors propagate.
    /// An error bundle conflicts with a successful replay of the relay's
    /// unfiltered request. A browser can still use a proven ICANN route when
    /// the relay couldn't complete a direct endpoint's address lookup.
    pub fn accept_bundle(
        &mut self,
        bundle_request: BundleRequest,
        response: &[u8],
    ) -> Result<Resolution, Error> {
        // The schema covers both the wire format and the signed packets needed for replay.
        let BundleHeader { schema } = serde_json::from_slice(response)?;
        if schema != BUNDLE_SCHEMA {
            return Err(Error::UnsupportedSchema(schema));
        }
        let bundle: IncomingBundle = serde_json::from_slice(response)?;
        if bundle.resolution.is_some() == bundle.error.is_some() {
            return Err(Error::Json(serde::de::Error::custom(
                "expected exactly one of resolution or error",
            )));
        }
        let packets = BundlePackets::verify(bundle.packets)?;
        let request = bundle_request.request;
        let resolution = match crate::resolve_https_endpoints(&request, &packets) {
            Ok(resolution) => resolution,
            Err(crate::Error::MissingPacket(key)) => {
                return Err(Error::IncompleteBundle {
                    key,
                    relay: bundle.error,
                });
            }
            Err(error) => return Err(error.into()),
        };
        if let Some(relay) = bundle.error {
            check_relay_error(request, &packets, relay, resolution.expires_at)?;
        }
        self.packets.extend(packets.into_used());
        Ok(resolution)
    }
}

/// A relay error can coexist with a proven ICANN route when only a direct
/// route failed. Recheck the hostname's deadline after the unfiltered replay.
fn check_relay_error(
    request: ResolutionRequest,
    packets: &BundlePackets,
    relay: RelayDiagnostic,
    expires_at: Instant,
) -> Result<(), Error> {
    if request.endpoint_filter() != EndpointFilter::IcannOnly {
        return Err(Error::ConflictingOutcome(relay));
    }
    // Track these packet reads separately from the evidence that will be cached.
    let unfiltered = request.with_endpoint_filter(EndpointFilter::All);
    if crate::resolve_https_endpoints(&unfiltered, &packets.clone()).is_ok() {
        return Err(Error::ConflictingOutcome(relay));
    }
    if expires_at <= Instant::now() {
        return Err(crate::Error::ExpiredRecord.into());
    }
    Ok(())
}

#[derive(serde::Deserialize)]
struct BundleHeader {
    schema: u32,
}

#[derive(serde::Deserialize)]
struct IncomingBundle {
    packets: Vec<String>,
    resolution: Option<BundleResolution>,
    error: Option<RelayDiagnostic>,
}

#[cfg(test)]
mod tests {
    use std::time::{Duration, SystemTime};

    use base64::{engine::general_purpose::STANDARD, Engine};
    use pkarr::{dns::rdata::SVCB, Keypair};

    use super::*;
    use crate::HttpProtocol;

    #[test]
    fn failed_unfiltered_replay_checks_the_hostname_proofs_own_deadline() {
        let owner = Keypair::from_secret_key(&[1; 32]);
        let host = Keypair::from_secret_key(&[2; 32]);
        let target = host.to_z32();
        let routing = SignedPacket::builder()
            .https(
                ".".try_into().unwrap(),
                SVCB::new(1, target.as_str().try_into().unwrap()),
                300,
            )
            .https(
                ".".try_into().unwrap(),
                SVCB::new(2, "cdn.example".try_into().unwrap()),
                300,
            )
            .sign(&owner)
            .unwrap();
        let mut addresses = SignedPacket::builder()
            .address(".".try_into().unwrap(), "192.0.2.1".parse().unwrap(), 60)
            .sign(&host)
            .unwrap();
        addresses.set_last_seen(&(SystemTime::now() - Duration::from_secs(61)).into());
        let packets = BundlePackets::verify(vec![
            STANDARD.encode(routing.serialize()),
            STANDARD.encode(addresses.serialize()),
        ])
        .unwrap();
        let request = ResolutionRequest::new(
            owner.to_z32().parse().unwrap(),
            443,
            vec![HttpProtocol::Http11],
        )
        .unwrap();
        assert!(matches!(
            crate::resolve_https_endpoints(&request, &packets),
            Err(crate::Error::ExpiredRecord)
        ));
        let browser = request.with_endpoint_filter(EndpointFilter::IcannOnly);
        let hostname = crate::resolve_https_endpoints(&browser, &packets).unwrap();
        let diagnostic = || RelayDiagnostic {
            status: 502,
            message: "expired record".into(),
        };
        check_relay_error(browser.clone(), &packets, diagnostic(), hostname.expires_at).unwrap();

        // Model the hostname proof reaching its own deadline during conflict replay.
        let elapsed_deadline = Instant::now();
        assert!(matches!(
            check_relay_error(browser, &packets, diagnostic(), elapsed_deadline),
            Err(Error::Resolution(crate::Error::ExpiredRecord))
        ));
    }

    #[test]
    fn expired_cached_routing_failure_requests_a_fresh_bundle() {
        let key = Keypair::from_secret_key(&[1; 32]);
        let mut packet = SignedPacket::builder()
            .https(
                ".".try_into().unwrap(),
                SVCB::new(0, ".".try_into().unwrap()),
                60,
            )
            .sign(&key)
            .unwrap();
        packet.set_last_seen(&(SystemTime::now() - Duration::from_secs(61)).into());
        let client = ServiceClient {
            packets: HashMap::from([(key.public_key(), Arc::new(packet))]),
        };
        let request = ResolutionRequest::new(
            key.to_z32().parse().unwrap(),
            443,
            vec![HttpProtocol::Http11],
        )
        .unwrap();
        assert!(matches!(
            client.prepare(request).unwrap(),
            Preparation::Fetch(_)
        ));
    }
}

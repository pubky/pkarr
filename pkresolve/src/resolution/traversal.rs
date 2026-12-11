//! Follow signed aliases with either packet provider and enforce chain expiry.

use std::{
    collections::HashSet,
    error::Error as StdError,
    ops::ControlFlow,
    sync::Arc,
    time::{Duration, Instant},
};

use crate::{AsyncPacketProvider, Error, PacketProvider, PublicKey, ServiceName, SignedPacket};

use super::{
    binding_records::{alias_target, service_bindings, BindingType},
    routing::{icann_hostname, HttpsLookup},
    EndpointCandidates, EndpointFilter, Resolution, ResolutionRequest, ServiceBindingResolution,
    ServiceBindings, ServiceTarget,
};

const MAX_ROUTING_NAMES: usize = 32;

pub(super) fn lookup(
    owner: ServiceName,
    kind: BindingType,
    provider: &(impl PacketProvider + ?Sized),
) -> Result<TraversalResult, Error> {
    let mut traversal = AliasChain::new(owner, kind);
    loop {
        let packet = provider.get_packet(traversal.owner.public_key());
        match traversal.accept_packet(packet)? {
            ControlFlow::Continue(next) => traversal = next,
            ControlFlow::Break(result) => return Ok(result),
        }
    }
}

pub(super) async fn lookup_async(
    owner: ServiceName,
    kind: BindingType,
    provider: &(impl AsyncPacketProvider + ?Sized),
) -> Result<TraversalResult, Error> {
    let mut traversal = AliasChain::new(owner, kind);
    loop {
        let packet = provider.get_packet(traversal.owner.public_key()).await;
        match traversal.accept_packet(packet)? {
            ControlFlow::Continue(next) => traversal = next,
            ControlFlow::Break(result) => return Ok(result),
        }
    }
}

/// The current lookup name, the names already visited, and their shared deadline.
struct AliasChain {
    kind: BindingType,
    owner: ServiceName,
    visited: HashSet<ServiceName>,
    expires_at: Option<Instant>,
}

impl AliasChain {
    fn new(owner: ServiceName, kind: BindingType) -> Self {
        Self {
            kind,
            visited: HashSet::from([owner.clone()]),
            owner,
            expires_at: None,
        }
    }

    /// Continue at a delegated Pubky name or return the final packet or DNS target.
    fn accept_packet<E>(
        self,
        packet: Result<Option<Arc<SignedPacket>>, E>,
    ) -> Result<ControlFlow<TraversalResult, Self>, Error>
    where
        E: StdError + Send + Sync + 'static,
    {
        let key = self.owner.public_key();
        let packet = required_packet(key, packet)?;
        // Expired evidence cannot authorize either routes or terminal errors.
        // Check before interpreting records so cached failures can be refreshed.
        let packet_deadline = packet_expires_at(&packet)?;
        let expires_at = self
            .expires_at
            .map_or(packet_deadline, |previous| previous.min(packet_deadline));
        fresh_deadline(expires_at)?;
        let result = match alias_target(&packet, &self.owner, self.kind)? {
            Some(ServiceTarget::Pubky(target)) => {
                return Ok(ControlFlow::Continue(
                    self.follow_alias(target, expires_at)?,
                ));
            }
            Some(ServiceTarget::Dns(target)) => TraversalResult::DnsAlias { target, expires_at },
            None => {
                let terminal = TerminalPacket {
                    owner: self.owner,
                    packet,
                    expires_at,
                };
                if self.visited.len() == 1 {
                    TraversalResult::Original(terminal)
                } else {
                    TraversalResult::AliasTarget(terminal)
                }
            }
        };
        Ok(ControlFlow::Break(result))
    }

    fn follow_alias(mut self, target: ServiceName, expires_at: Instant) -> Result<Self, Error> {
        if !self.visited.insert(target.clone()) {
            return Err(Error::InvalidRecord(match self.kind {
                BindingType::Https => "HTTPS alias loop",
                BindingType::Svcb => "SVCB alias loop",
            }));
        }
        // Each name counts, even when several aliases share a signed packet.
        if self.visited.len() > MAX_ROUTING_NAMES {
            return Err(Error::InvalidRecord(match self.kind {
                BindingType::Https => "HTTPS alias chain exceeds 32 names",
                BindingType::Svcb => "SVCB alias chain exceeds 32 names",
            }));
        }
        self.owner = target;
        self.expires_at = Some(expires_at);
        Ok(self)
    }
}

/// Signed evidence for local records or a delegation out of the Pubky namespace.
pub(super) enum TraversalResult {
    Original(TerminalPacket),
    AliasTarget(TerminalPacket),
    DnsAlias {
        target: pkarr::dns::Name<'static>,
        expires_at: Instant,
    },
}

/// The final record owner, its signed packet, and the deadline for the chain.
pub(super) struct TerminalPacket {
    owner: ServiceName,
    packet: Arc<SignedPacket>,
    expires_at: Instant,
}

impl TraversalResult {
    pub(super) fn https_lookup<'a>(
        &'a self,
        request: &'a ResolutionRequest,
    ) -> Result<ControlFlow<Resolution, HttpsLookup<'a>>, Error> {
        let (terminal, address_owner) = match self {
            Self::Original(terminal) => (terminal, request.service()),
            Self::AliasTarget(terminal) => (terminal, &terminal.owner),
            Self::DnsAlias { target, expires_at } => {
                let hostname = icann_hostname(target)
                    .ok_or(Error::InvalidRecord("invalid HTTPS alias hostname"))?;
                if request.endpoint_filter() == EndpointFilter::DirectOnly {
                    return Err(Error::NoCompatibleEndpoint);
                }
                return Ok(ControlFlow::Break(Resolution {
                    service: request.service().clone(),
                    url_port: request.url_port(),
                    tls_public_key: None,
                    candidates: EndpointCandidates::DnsAlias { hostname },
                    expires_at: fresh_deadline(*expires_at)?,
                }));
            }
        };
        HttpsLookup::new(
            request,
            &terminal.owner,
            address_owner,
            &terminal.packet,
            terminal.expires_at,
        )
        .map(ControlFlow::Continue)
    }

    pub(super) fn service_bindings(self) -> Result<ServiceBindingResolution, Error> {
        match self {
            Self::Original(terminal) | Self::AliasTarget(terminal) => {
                let bindings = service_bindings(&terminal.packet, &terminal.owner)?;
                let result = ServiceBindings {
                    owner: terminal.owner,
                    bindings,
                    expires_at: fresh_deadline(terminal.expires_at)?,
                };
                Ok(ServiceBindingResolution::Bindings(Box::new(result)))
            }
            Self::DnsAlias { target, expires_at } => Ok(ServiceBindingResolution::DnsAlias {
                target,
                expires_at: fresh_deadline(expires_at)?,
            }),
        }
    }
}

pub(super) fn required_packet<E: StdError + Send + Sync + 'static>(
    key: &PublicKey,
    result: Result<Option<Arc<SignedPacket>>, E>,
) -> Result<Arc<SignedPacket>, Error> {
    result
        .map_err(|source| Error::Provider {
            key: Box::new(key.clone()),
            source: Box::new(source),
        })?
        .ok_or_else(|| Error::MissingPacket(Box::new(key.clone())))
}

// Processing the final records also counts against the evidence deadline.
pub(super) fn fresh_deadline(expires_at: Instant) -> Result<Instant, Error> {
    if expires_at <= Instant::now() {
        Err(Error::ExpiredRecord)
    } else {
        Ok(expires_at)
    }
}

/// Convert the shortest record TTL into a monotonic deadline, preserving age.
pub(super) fn packet_expires_at(packet: &SignedPacket) -> Result<Instant, Error> {
    let ttl = packet.ttl(0, u32::MAX);
    if ttl == 0 {
        return Err(Error::Unsupported("zero TTL"));
    }
    let now = Instant::now();
    // PKARR 8.1's expires_in() underflows for future observations. Treat clock
    // skew as age zero, without extending reuse beyond the packet's TTL.
    // Keep subsecond precision: rounding the age down would extend the TTL.
    let observed_age = Duration::from_micros(
        pkarr::Timestamp::now()
            .as_u64()
            .saturating_sub(packet.last_seen().as_u64()),
    );
    let remaining = Duration::from_secs(u64::from(ttl)).saturating_sub(observed_age);
    now.checked_add(remaining)
        .ok_or(Error::InvalidTime("cache deadline overflow"))
}

#[cfg(test)]
mod tests {
    use std::{collections::HashMap, net::IpAddr};

    use pkarr::{dns::rdata::SVCB, Keypair};

    use crate::{resolve_https_endpoints, HttpProtocol};

    use super::*;

    #[test]
    fn traversal_preserves_service_scope_and_port_across_packet_lookup() {
        let keypair = Keypair::from_secret_key(&[1; 32]);
        let request = ResolutionRequest::new(
            format!("app.{}", keypair.to_z32()).parse().unwrap(),
            8443,
            vec![HttpProtocol::Http11],
        )
        .unwrap();
        let packet = SignedPacket::builder()
            .https(
                "_8443._https.app".try_into().unwrap(),
                SVCB::new(1, ".".try_into().unwrap()),
                300,
            )
            .address(
                "_8443._https.app".try_into().unwrap(),
                "203.0.113.10".parse().unwrap(),
                300,
            )
            .sign(&keypair)
            .unwrap();

        let packets = HashMap::from([(keypair.public_key(), Arc::new(packet))]);
        let resolution = resolve_https_endpoints(&request, &packets).unwrap();
        assert_eq!(&resolution.service, request.service());
        assert_eq!(resolution.url_port, 8443);
        let crate::EndpointCandidates::HttpsRecords(endpoints) = resolution.candidates else {
            panic!("expected HTTPS records")
        };
        assert_eq!(endpoints.len(), 1);
        assert_eq!(endpoints[0].port.get(), 8443);
        assert_eq!(
            endpoints[0].target,
            crate::EndpointTarget::DirectTls(vec!["203.0.113.10".parse::<IpAddr>().unwrap()])
        );
    }
}

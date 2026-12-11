//! Select HTTPS routes and resolve their exact address owners.

use std::{
    collections::{HashMap, HashSet},
    net::IpAddr,
    num::NonZeroU16,
    time::Instant,
};

use pkarr::dns::{
    rdata::{RData, SVCParam, SVCB},
    Name,
};

use crate::{Error, PublicKey, ServiceName, SignedPacket};

use super::{
    binding_records::{check_routing_cname, explicit_target, records_at},
    https_records::compatible_services,
    traversal::{fresh_deadline, packet_expires_at},
    DirectAddressEndpoint, EndpointCandidates, EndpointFilter, EndpointTarget, HttpProtocol,
    HttpsEndpoint, Resolution, ResolutionRequest, ServiceTarget,
};

/// ServiceMode selects the address owner. Only AliasMode selects the routing owner
/// whose key authenticates a direct connection.
pub(super) struct HttpsLookup<'a> {
    request: &'a ResolutionRequest,
    routing_owner: &'a ServiceName,
    routes: Routes,
    addresses: HashMap<ServiceName, Vec<IpAddr>>,
    expires_at: Instant,
}

enum Routes {
    AddressFallback(DirectAddressEndpoint),
    Services(Vec<ServiceRoute>),
}

impl Routes {
    fn pubky_address_targets(&self) -> impl Iterator<Item = &ServiceName> {
        let services: &[ServiceRoute] = match self {
            Self::AddressFallback(_) => &[],
            Self::Services(routes) => routes,
        };
        services.iter().filter_map(|route| match &route.target {
            AddressTarget::Pubky(name) => Some(name),
            AddressTarget::Icann(_) => None,
        })
    }
}

enum AddressTarget {
    Pubky(ServiceName),
    Icann(String),
}

impl AddressTarget {
    fn from_record(target: &Name<'_>, owner: &ServiceName) -> Option<Self> {
        if target.get_labels().is_empty() {
            return Some(Self::Pubky(owner.clone()));
        }
        match explicit_target(target)? {
            ServiceTarget::Pubky(name) => Some(Self::Pubky(name)),
            ServiceTarget::Dns(name) => icann_hostname(&name).map(Self::Icann),
        }
    }
}

struct ServiceRoute {
    target: AddressTarget,
    hints: Vec<IpAddr>,
    priority: NonZeroU16,
    port: NonZeroU16,
    protocols: Vec<HttpProtocol>,
}

impl<'a> HttpsLookup<'a> {
    pub(super) fn new(
        request: &'a ResolutionRequest,
        routing_owner: &'a ServiceName,
        address_owner: &ServiceName,
        packet: &SignedPacket,
        expires_at: Instant,
    ) -> Result<Self, Error> {
        let records = records_at(packet, routing_owner);
        let mut advertised = records
            .iter()
            .filter_map(|record| match &record.rdata {
                RData::HTTPS(https) => Some(&https.0),
                _ => None,
            })
            .peekable();
        let routes = if advertised.peek().is_none() {
            Routes::AddressFallback(address_fallback(request, address_owner, packet)?)
        } else {
            Routes::Services(advertised_routes(advertised, request, routing_owner)?)
        };
        let mut lookup = Self {
            request,
            routing_owner,
            routes,
            expires_at,
            addresses: HashMap::new(),
        };
        lookup.read_addresses(routing_owner.public_key(), packet)?;
        Ok(lookup)
    }

    /// Keep first-use order so sync and async providers see the same lookups.
    pub(super) fn address_keys(&self) -> Vec<PublicKey> {
        let mut keys = Vec::new();
        for name in self.routes.pubky_address_targets() {
            let key = name.public_key();
            if key != self.routing_owner.public_key() && !keys.contains(key) {
                keys.push(key.clone());
            }
        }
        keys
    }

    pub(super) fn add_address_packet(
        &mut self,
        key: &PublicKey,
        packet: &SignedPacket,
    ) -> Result<(), Error> {
        self.expires_at = fresh_deadline(self.expires_at.min(packet_expires_at(packet)?))?;
        self.read_addresses(key, packet)
    }

    fn read_addresses(&mut self, key: &PublicKey, packet: &SignedPacket) -> Result<(), Error> {
        for name in self.routes.pubky_address_targets() {
            if name.public_key() == key && !self.addresses.contains_key(name) {
                self.addresses
                    .insert(name.clone(), signed_addresses(packet, name)?);
            }
        }
        Ok(())
    }

    pub(super) fn finish(self) -> Result<Resolution, Error> {
        let candidates = match self.routes {
            Routes::AddressFallback(endpoint) => EndpointCandidates::AddressFallback(endpoint),
            Routes::Services(routes) => {
                service_candidates(routes, &self.addresses, self.request.endpoint_filter())?
            }
        };
        Ok(Resolution {
            service: self.request.service().clone(),
            url_port: self.request.url_port(),
            tls_public_key: Some(self.routing_owner.public_key().clone()),
            candidates,
            expires_at: fresh_deadline(self.expires_at)?,
        })
    }
}

fn advertised_routes<'a>(
    advertised: impl Iterator<Item = &'a SVCB<'a>>,
    request: &ResolutionRequest,
    routing_owner: &ServiceName,
) -> Result<Vec<ServiceRoute>, Error> {
    let mut routes = Vec::new();
    for (service, protocols) in compatible_services(advertised, request.supported_protocols())? {
        let Some(target) = AddressTarget::from_record(&service.target, routing_owner) else {
            continue;
        };
        routes.push(ServiceRoute {
            target,
            hints: unique_addresses(address_hints(service)),
            priority: NonZeroU16::new(service.priority)
                .ok_or(Error::InvalidRecord("expected HTTPS ServiceMode"))?,
            port: connection_port(service, request)?,
            protocols,
        });
    }
    if routes.is_empty() {
        return Err(Error::Unsupported("alternate HTTPS target"));
    }
    // Validate the advertised parameters before discarding direct routes.
    if request.endpoint_filter() == EndpointFilter::IcannOnly {
        routes.retain(|route| matches!(route.target, AddressTarget::Icann(_)));
        if routes.is_empty() {
            return Err(Error::NoCompatibleEndpoint);
        }
    }
    Ok(routes)
}

fn service_candidates(
    routes: Vec<ServiceRoute>,
    target_addresses: &HashMap<ServiceName, Vec<IpAddr>>,
    filter: EndpointFilter,
) -> Result<EndpointCandidates, Error> {
    let mut candidates = Vec::new();
    for route in routes {
        let target = match route.target {
            AddressTarget::Pubky(name) => {
                let signed = target_addresses
                    .get(&name)
                    .ok_or_else(|| Error::MissingPacket(Box::new(name.public_key().clone())))?;
                let addresses = unique_addresses(signed.iter().copied().chain(route.hints));
                if addresses.is_empty() {
                    continue;
                }
                EndpointTarget::DirectTls(addresses)
            }
            AddressTarget::Icann(hostname) => EndpointTarget::Icann {
                hostname,
                address_hints: route.hints,
            },
        };
        candidates.push(HttpsEndpoint {
            target,
            protocols: route.protocols,
            port: route.port,
            priority: route.priority,
        });
    }
    if candidates.is_empty() {
        return Err(Error::NoAddresses);
    }
    candidates.retain(|candidate| filter.allows(&candidate.target));
    if candidates.is_empty() {
        return Err(Error::NoCompatibleEndpoint);
    }
    candidates.sort_by_key(|candidate| candidate.priority);
    Ok(EndpointCandidates::HttpsRecords(candidates))
}

fn address_fallback(
    request: &ResolutionRequest,
    owner: &ServiceName,
    packet: &SignedPacket,
) -> Result<DirectAddressEndpoint, Error> {
    let supports_tcp = request
        .supported_protocols()
        .iter()
        .any(|protocol| matches!(protocol, HttpProtocol::Http11 | HttpProtocol::Http2));
    if request.endpoint_filter() == EndpointFilter::IcannOnly || !supports_tcp {
        return Err(Error::NoCompatibleEndpoint);
    }
    let addresses = signed_addresses(packet, owner)?;
    if addresses.is_empty() {
        return Err(Error::NoCompatibleEndpoint);
    }
    Ok(DirectAddressEndpoint {
        addresses,
        port: request.nonzero_url_port(),
    })
}

fn signed_addresses(packet: &SignedPacket, owner: &ServiceName) -> Result<Vec<IpAddr>, Error> {
    let records = records_at(packet, owner);
    check_routing_cname(&records)?;
    let addresses = records
        .into_iter()
        .filter_map(|record| match &record.rdata {
            RData::A(address) => Some(IpAddr::V4(address.address.into())),
            RData::AAAA(address) => Some(IpAddr::V6(address.address.into())),
            _ => None,
        });
    Ok(unique_addresses(addresses))
}

fn connection_port(service: &SVCB<'_>, request: &ResolutionRequest) -> Result<NonZeroU16, Error> {
    match service.get_param(3) {
        Some(SVCParam::Port(port)) => {
            NonZeroU16::new(*port).ok_or(Error::InvalidRecord("port zero"))
        }
        _ => Ok(request.nonzero_url_port()),
    }
}

/// Preserve DNS label boundaries before passing a signed hostname to a URL API.
pub(super) fn icann_hostname(target: &Name<'_>) -> Option<String> {
    if !target.is_valid() {
        return None;
    }
    let hostname = target.to_string().to_ascii_lowercase();
    let suffix = hostname.rsplit('.').next()?;
    // URL parsers interpret numeric final labels as IPv4, including hex forms.
    let numeric = suffix.bytes().all(|b| b.is_ascii_digit())
        || suffix
            .strip_prefix("0x")
            .is_some_and(|hex| hex.bytes().all(|b| b.is_ascii_hexdigit()));
    if hostname.len() > 253
        || hostname.contains('_')
        || numeric
        || suffix.parse::<PublicKey>().is_ok()
    {
        return None;
    }
    Some(hostname)
}

pub(super) fn https_record_name(request: &ResolutionRequest) -> Result<ServiceName, Error> {
    // HTTPS uses the service name on port 443 and a port-prefixed name otherwise.
    if request.url_port() == 443 {
        Ok(request.service().clone())
    } else {
        format!("_{}._https.{}", request.url_port(), request.service()).parse()
    }
}

fn address_hints<'a>(service: &'a SVCB<'_>) -> impl Iterator<Item = IpAddr> + 'a {
    let ipv4 = match service.get_param(4) {
        Some(SVCParam::Ipv4Hint(ips)) => ips.as_slice(),
        _ => &[],
    };
    let ipv6 = match service.get_param(6) {
        Some(SVCParam::Ipv6Hint(ips)) => ips.as_slice(),
        _ => &[],
    };
    ipv4.iter()
        .map(|&ip| IpAddr::V4(ip.into()))
        .chain(ipv6.iter().map(|&ip| IpAddr::V6(ip.into())))
}

/// Keep the first occurrence so deduplication preserves address order.
fn unique_addresses(addresses: impl Iterator<Item = IpAddr>) -> Vec<IpAddr> {
    let mut seen = HashSet::new();
    addresses.filter(|address| seen.insert(*address)).collect()
}

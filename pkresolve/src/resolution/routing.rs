//! Interpret exact-name routing records in a packet.

use std::{collections::HashSet, net::IpAddr, num::NonZeroU16};

use pkarr::dns::{
    rdata::{RData, SVCParam, SVCB},
    Name, ResourceRecord,
};

use crate::{Error, PublicKey, ServiceName, SignedPacket};

use super::{
    binding_records::{check_routing_cname, records_at},
    https_records::compatible_services,
    DirectAddressEndpoint, EndpointCandidates, EndpointFilter, EndpointTarget, HttpProtocol,
    HttpsEndpoint, ResolutionRequest,
};

pub(super) fn https_candidates(
    request: &ResolutionRequest,
    routing_owner: &ServiceName,
    address_owner: &ServiceName,
    packet: &SignedPacket,
) -> Result<EndpointCandidates, Error> {
    let records = records_at(packet, routing_owner);
    let mut advertised = records
        .iter()
        .filter_map(|record| match &record.rdata {
            RData::HTTPS(https) => Some(&https.0),
            _ => None,
        })
        .peekable();
    if advertised.peek().is_none() {
        return address_fallback(request, address_owner, packet);
    }
    let services = compatible_services(advertised, request.supported_protocols())?;
    let owner_addresses: Vec<_> = address_records(&records).collect();
    let mut candidates = service_candidates(services, routing_owner, &owner_addresses, request)?;
    candidates.retain(|candidate| request.endpoint_filter().allows(&candidate.target));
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
) -> Result<EndpointCandidates, Error> {
    if request.endpoint_filter() == EndpointFilter::IcannOnly {
        return Err(Error::NoCompatibleEndpoint);
    }
    let records = records_at(packet, owner);
    check_routing_cname(&records)?;
    let addresses = unique_addresses(address_records(&records));
    if addresses.is_empty() {
        return Err(Error::NoCompatibleEndpoint);
    }
    Ok(EndpointCandidates::AddressFallback(DirectAddressEndpoint {
        addresses,
        port: request.nonzero_url_port(),
    }))
}

/// Validate compatible records before the caller filters by target type.
fn service_candidates(
    services: Vec<(&SVCB<'_>, Vec<HttpProtocol>)>,
    owner: &ServiceName,
    owner_addresses: &[IpAddr],
    request: &ResolutionRequest,
) -> Result<Vec<HttpsEndpoint>, Error> {
    let mut candidates = Vec::new();
    let mut missing_direct_addresses = false;
    for (service, protocols) in services {
        let Some(target) = endpoint_target(service, owner, owner_addresses) else {
            continue;
        };
        let port = connection_port(service, request)?;
        if matches!(&target, EndpointTarget::DirectTls(addresses) if addresses.is_empty()) {
            missing_direct_addresses = true;
            continue;
        }
        candidates.push(HttpsEndpoint {
            target,
            port,
            priority: NonZeroU16::new(service.priority)
                .ok_or(Error::InvalidRecord("expected HTTPS ServiceMode"))?,
            protocols,
        });
    }

    if !candidates.is_empty() {
        Ok(candidates)
    } else if missing_direct_addresses {
        Err(Error::NoAddresses)
    } else {
        Err(Error::Unsupported("alternate HTTPS target"))
    }
}

fn endpoint_target(
    service: &SVCB<'_>,
    owner: &ServiceName,
    owner_addresses: &[IpAddr],
) -> Option<EndpointTarget> {
    let hints = address_hints(service);
    if service.target.iter().next().is_none() || owner.matches_dns_name(&service.target) {
        let addresses = owner_addresses.iter().copied().chain(hints);
        Some(EndpointTarget::DirectTls(unique_addresses(addresses)))
    } else {
        Some(EndpointTarget::Icann {
            hostname: icann_hostname(&service.target)?,
            address_hints: unique_addresses(hints),
        })
    }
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
fn icann_hostname(target: &Name<'_>) -> Option<String> {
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

fn address_records<'a>(records: &'a [&ResourceRecord<'_>]) -> impl Iterator<Item = IpAddr> + 'a {
    records.iter().filter_map(|record| match &record.rdata {
        RData::A(address) => Some(IpAddr::V4(address.address.into())),
        RData::AAAA(address) => Some(IpAddr::V6(address.address.into())),
        _ => None,
    })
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

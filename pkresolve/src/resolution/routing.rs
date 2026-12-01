//! Interpret exact-name routing records in a packet.

use std::{collections::HashSet, net::IpAddr, num::NonZeroU16};

use pkarr::dns::{
    rdata::{RData, SVCParam, SVCB},
    Name, ResourceRecord,
};

use crate::{Error, PublicKey, ServiceName, SignedPacket};

use super::{
    https_records::{https_alias, https_services},
    EndpointCandidate, EndpointTarget, ResolutionRequest,
};

pub(super) enum PacketRouting {
    Alias(ServiceName),
    Endpoints(Vec<EndpointCandidate>),
}

pub(super) fn route_packet(
    request: &ResolutionRequest,
    routing_owner: &ServiceName,
    packet: &SignedPacket,
) -> Result<PacketRouting, Error> {
    let records = records(packet, routing_owner.as_str());
    check_routing_cname(&records)?;
    if let Some(alias) = https_alias(&records) {
        if alias.target.iter().next().is_none() {
            return Err(Error::ServiceUnavailable);
        }
        let target =
            alias.target.to_string().parse().map_err(|_| {
                Error::Unsupported("HTTPS AliasMode target outside Pubky namespace")
            })?;
        return Ok(PacketRouting::Alias(target));
    }
    let mut candidates = service_candidates(&records, routing_owner, request)?;
    candidates.retain(|candidate| request.endpoint_filter().allows(&candidate.target));
    if candidates.is_empty() {
        return Err(Error::NoCompatibleEndpoint);
    }
    candidates.sort_by_key(|candidate| candidate.priority);
    Ok(PacketRouting::Endpoints(candidates))
}

/// Validate compatible records before the caller filters by target type.
fn service_candidates(
    records: &[&ResourceRecord<'_>],
    owner: &ServiceName,
    request: &ResolutionRequest,
) -> Result<Vec<EndpointCandidate>, Error> {
    let services = https_services(records, request.supported_protocols())?;
    if services.is_empty() {
        return Err(Error::NoCompatibleEndpoint);
    }

    let owner_addresses = address_records(records);
    let mut candidates = Vec::new();
    let mut missing_direct_addresses = false;
    for (service, protocols) in services {
        let Some(target) = endpoint_target(service, owner, &owner_addresses) else {
            continue;
        };
        let port = connection_port(service, request)?;
        if matches!(&target, EndpointTarget::DirectTls(addresses) if addresses.is_empty()) {
            missing_direct_addresses = true;
            continue;
        }
        candidates.push(EndpointCandidate {
            target,
            port,
            priority: service.priority,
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
    if service.target.iter().next().is_none() || same_name(&service.target, owner.as_str()) {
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

fn check_routing_cname(records: &[&ResourceRecord<'_>]) -> Result<(), Error> {
    if !records
        .iter()
        .any(|record| matches!(record.rdata, RData::CNAME(_)))
    {
        return Ok(());
    }
    if records.len() != 1 {
        return Err(Error::InvalidRecord("CNAME with other routing records"));
    }
    Err(Error::Unsupported("routing CNAME"))
}

pub(super) fn https_record_name(request: &ResolutionRequest) -> Result<ServiceName, Error> {
    // HTTPS uses the service name on port 443 and a port-prefixed name otherwise.
    if request.url_port() == 443 {
        Ok(request.service().clone())
    } else {
        format!("_{}._https.{}", request.url_port(), request.service()).parse()
    }
}

fn records<'a>(packet: &'a SignedPacket, name: &str) -> Vec<&'a ResourceRecord<'a>> {
    // Match exact names; SDK relative-name and wildcard lookup conveniences
    // must not cross the requested service's authorization boundary.
    packet
        .all_resource_records()
        .filter(|record| same_name(&record.name, name))
        .collect()
}

fn same_name(name: &Name<'_>, expected: &str) -> bool {
    let labels = name.iter();
    let expected = expected.split('.');
    labels.len() == expected.clone().count()
        && labels
            .zip(expected)
            .all(|(label, expected)| label.as_ref().eq_ignore_ascii_case(expected.as_bytes()))
}

fn address_records(records: &[&ResourceRecord<'_>]) -> Vec<IpAddr> {
    records
        .iter()
        .filter_map(|record| match &record.rdata {
            RData::A(address) => Some(IpAddr::V4(address.address.into())),
            RData::AAAA(address) => Some(IpAddr::V6(address.address.into())),
            _ => None,
        })
        .collect()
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

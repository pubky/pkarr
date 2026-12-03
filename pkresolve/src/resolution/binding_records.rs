//! Exact-name lookup and alias rules for signed HTTPS and SVCB records.

use crate::{Error, ServiceName, SignedPacket};
use pkarr::dns::{
    rdata::{RData, SVCParam, SVCB},
    Name, ResourceRecord,
};

#[derive(Clone, Copy)]
pub(super) enum BindingType {
    Https,
    Svcb,
}

pub(super) enum AliasTarget {
    Pubky(ServiceName),
    Dns(Name<'static>),
}

/// Select the first alias of the requested type in signed packet order.
pub(super) fn alias_target(
    packet: &SignedPacket,
    owner: &ServiceName,
    kind: BindingType,
) -> Result<Option<AliasTarget>, Error> {
    let records = records_at(packet, owner);
    check_routing_cname(&records)?;
    for record in records {
        let binding = match (&record.rdata, kind) {
            (RData::HTTPS(https), BindingType::Https) => &https.0,
            (RData::SVCB(svcb), BindingType::Svcb) => svcb,
            _ => continue,
        };
        if binding.priority == 0 {
            return classify_alias(&binding.target, kind).map(Some);
        }
    }
    Ok(None)
}

fn classify_alias(name: &Name<'_>, kind: BindingType) -> Result<AliasTarget, Error> {
    let suffix = name.iter().next_back().ok_or(Error::ServiceUnavailable)?;
    // Formatting a wire label containing a dot can change its boundaries.
    match name.to_string().parse::<ServiceName>() {
        Ok(target) if same_name(name, target.as_str()) => Ok(AliasTarget::Pubky(target)),
        _ if matches!(kind, BindingType::Svcb)
            && ServiceName::key_from_label(&suffix.to_string()).is_some() =>
        {
            Err(Error::InvalidRecord("invalid Pubky alias target"))
        }
        _ => Ok(AliasTarget::Dns(name.clone().into_owned())),
    }
}

pub(super) fn service_bindings(
    packet: &SignedPacket,
    owner: &ServiceName,
) -> Result<Vec<SVCB<'static>>, Error> {
    let mut bindings = Vec::new();
    for record in records_at(packet, owner) {
        if let RData::SVCB(binding) = &record.rdata {
            validate_service_params(binding)?;
            bindings.push(binding.clone().into_owned());
        }
    }
    if bindings.is_empty() {
        return Err(Error::NoCompatibleEndpoint);
    }
    bindings.sort_by_key(|binding| binding.priority);
    Ok(bindings)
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

pub(super) fn records_at<'a>(
    packet: &'a SignedPacket,
    owner: &ServiceName,
) -> Vec<&'a ResourceRecord<'a>> {
    // Match exact names; SDK relative-name and wildcard lookup conveniences
    // must not cross the requested service's authorization boundary.
    packet
        .all_resource_records()
        .filter(|record| same_name(&record.name, owner.as_str()))
        .collect()
}

pub(super) fn same_name(name: &Name<'_>, expected: &str) -> bool {
    let labels = name.iter();
    let expected = expected.split('.');
    labels.len() == expected.clone().count()
        && labels
            .zip(expected)
            .all(|(label, expected)| label.as_ref().eq_ignore_ascii_case(expected.as_bytes()))
}

/// Check parameter dependencies before the caller applies its protocol mapping.
pub(super) fn validate_service_params(binding: &SVCB<'_>) -> Result<(), Error> {
    if binding.get_param(2).is_some() && binding.get_param(1).is_none() {
        return Err(Error::InvalidRecord("no-default-alpn requires alpn"));
    }
    if let Some(SVCParam::Mandatory(keys)) = binding.get_param(0) {
        if keys.iter().any(|key| binding.get_param(*key).is_none()) {
            return Err(Error::InvalidRecord("mandatory parameter is absent"));
        }
    }
    Ok(())
}

//! Drive the shared traversal with synchronous or asynchronous packet retrieval.

use std::ops::ControlFlow;

use crate::{AsyncPacketProvider, Error, PacketProvider, ServiceName};

use super::{
    binding_records::BindingType,
    routing::https_record_name,
    traversal::{lookup, lookup_async, required_packet},
    Resolution, ResolutionRequest, ServiceBindingResolution,
};

/// Resolve HTTPS endpoints for the original service name and URL port.
/// The provider supplies the validated packet and owns caching, proof collection,
/// and I/O timeouts. The result expires at the earliest packet deadline in the
/// alias chain and any ServiceMode address lookups. Check `expires_at` before
/// reusing the result.
/// Alias traversal visits at most 32 names and rejects loops.
/// This function calls the provider synchronously and needs no async runtime.
/// Use [`resolve_https_endpoints_async`] for an asynchronous packet source.
///
/// A signed alias to a public hostname delegates the next HTTPS lookup and
/// Web PKI authentication to that hostname. The host performs the DNS lookup.
///
/// When the final owner has no HTTPS records, clients that support direct TLS
/// can use signed A/AAAA records with the original URL port. Address lookup
/// uses the original URL host until an alias selects an exact target name.
///
/// # Errors
/// Rejects missing packets, expired records, ambiguous DNS sets, and unsupported
/// routing. Returns [`Error::NoCompatibleEndpoint`] if the final owner advertises
/// HTTPS records but none are compatible with the request.
pub fn resolve_https_endpoints(
    request: &ResolutionRequest,
    provider: &(impl PacketProvider + ?Sized),
) -> Result<Resolution, Error> {
    let terminal = lookup(https_record_name(request)?, BindingType::Https, provider)?;
    let mut lookup = match terminal.https_lookup(request)? {
        ControlFlow::Break(resolution) => return Ok(resolution),
        ControlFlow::Continue(lookup) => lookup,
    };
    for key in lookup.address_keys() {
        let packet = required_packet(&key, provider.get_packet(&key))?;
        lookup.add_address_packet(&key, &packet)?;
    }
    lookup.finish()
}

/// Resolve HTTPS endpoints using an asynchronous packet source.
/// Uses the same routing and freshness rules as [`resolve_https_endpoints`]. Only
/// packet retrieval is asynchronous; dropping this future drops the lookup.
///
/// # Errors
/// Returns the same provider and resolution errors as [`resolve_https_endpoints`].
pub async fn resolve_https_endpoints_async(
    request: &ResolutionRequest,
    provider: &(impl AsyncPacketProvider + ?Sized),
) -> Result<Resolution, Error> {
    let terminal = lookup_async(https_record_name(request)?, BindingType::Https, provider).await?;
    let mut lookup = match terminal.https_lookup(request)? {
        ControlFlow::Break(resolution) => return Ok(resolution),
        ControlFlow::Continue(lookup) => lookup,
    };
    for key in lookup.address_keys() {
        let packet = required_packet(&key, provider.get_packet(&key).await)?;
        lookup.add_address_packet(&key, &packet)?;
    }
    lookup.finish()
}

/// Look up SVCB bindings at an exact name in a Pubky namespace.
/// Follow SVCB aliases within Pubky namespaces. Return signed ServiceMode
/// records in ascending priority order or the exact alias target for the
/// caller to query for SVCB records in public DNS.
///
/// # Errors
/// Returns [`Error::NoCompatibleEndpoint`] for a final owner with no SVCB records.
/// Rejects missing or expired packets, invalid records, and alias loops.
pub fn resolve_service_bindings(
    qname: &ServiceName,
    provider: &(impl PacketProvider + ?Sized),
) -> Result<ServiceBindingResolution, Error> {
    lookup(qname.clone(), BindingType::Svcb, provider)?.service_bindings()
}

/// Asynchronous counterpart to [`resolve_service_bindings`].
///
/// # Errors
/// Returns the same traversal and provider errors as [`resolve_service_bindings`].
pub async fn resolve_service_bindings_async(
    qname: &ServiceName,
    provider: &(impl AsyncPacketProvider + ?Sized),
) -> Result<ServiceBindingResolution, Error> {
    lookup_async(qname.clone(), BindingType::Svcb, provider)
        .await?
        .service_bindings()
}

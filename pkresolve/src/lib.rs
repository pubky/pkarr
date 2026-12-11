//! Pubky routing and direct raw-key TLS with pluggable packet sources.
//!
//! Enable `service-client` to use `ServiceClient` for cache-first resolution
//! and whole-bundle processing. This feature is disabled by default.
//! The caller supplies HTTP; the library performs no network I/O.
//! Enable `service-protocol` for shared Serde request and bundle types without
//! the client cache. `service-client` includes this feature.
//!
//! Call [`resolve_https_endpoints`] with a
//! [`PacketProvider`] backed by PKARR, a local cache, or a response bundle.
//! For asynchronous packet sources, use [`resolve_https_endpoints_async`] with an
//! [`AsyncPacketProvider`].
//! Missing evidence is never a negative answer.
//! [`Resolution::candidates`] returns priority-ordered HTTPS records, a direct
//! TLS fallback using signed A/AAAA, or a signed public DNS handoff.
//! [`EndpointTarget::DirectTls`] uses the final owner's raw TLS key and the
//! original service as SNI. [`EndpointTarget::Icann`] uses Web PKI for the
//! signed hostname. Select either type with [`ResolutionRequest::with_endpoint_filter`].
//! The caller owns DNS, TLS verification, and connection attempts.
//!
//! Use [`resolve_service_bindings`] or [`resolve_service_bindings_async`] to
//! follow SVCB aliases and inspect signed ServiceMode records at an exact name.
//! A [`ServiceBindingResolution::DnsAlias`] gives the caller the exact name
//! for the next SVCB query in public DNS.
//!
//! A public HTTPS alias delegates DNS discovery and Web PKI authentication
//! to its signed hostname. The resolver ignores all service parameters on
//! HTTPS AliasMode records, including `mandatory=ech`. On HTTPS ServiceMode
//! records, it ignores optional Encrypted ClientHello (`ech`) configuration
//! and skips records that require it. Routing CNAMEs in signed packets are unsupported.

mod error;
mod provider;
mod resolution;
#[cfg(feature = "service-client")]
pub mod service_client;
mod service_name;
#[cfg(feature = "service-protocol")]
pub mod service_protocol;

pub use error::Error;
pub use pkarr::{dns, PublicKey, SignedPacket};
pub use provider::{AsyncPacketProvider, PacketProvider};
pub use resolution::{
    resolve_https_endpoints, resolve_https_endpoints_async, resolve_service_bindings,
    resolve_service_bindings_async, DirectAddressEndpoint, EndpointCandidates, EndpointFilter,
    EndpointTarget, HttpProtocol, HttpsEndpoint, Resolution, ResolutionRequest, ServiceBinding,
    ServiceBindingResolution, ServiceBindings, ServiceTarget,
};
pub use service_name::ServiceName;

#[cfg(feature = "service-client")]
pub use service_client::ServiceClient;

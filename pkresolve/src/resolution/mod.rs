//! Pubky service resolution with synchronous and asynchronous packet providers.

mod binding_records;
mod https_records;
pub(crate) mod request;
mod resolve;
mod routing;
mod traversal;
mod types;

pub use request::ResolutionRequest;
pub use resolve::{
    resolve_https_endpoints, resolve_https_endpoints_async, resolve_service_bindings,
    resolve_service_bindings_async,
};
pub use types::{
    DirectAddressEndpoint, EndpointCandidates, EndpointFilter, EndpointTarget, HttpProtocol,
    HttpsEndpoint, Resolution, ServiceBinding, ServiceBindingResolution, ServiceBindings,
    ServiceTarget,
};

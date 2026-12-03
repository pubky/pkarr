//! Pubky service resolution with synchronous and asynchronous packet providers.

mod binding_records;
mod https_records;
mod resolve;
mod routing;
mod traversal;
mod types;

pub use resolve::{
    resolve_https_endpoints, resolve_https_endpoints_async, resolve_service_bindings,
    resolve_service_bindings_async,
};
pub use types::{
    EndpointCandidate, EndpointFilter, EndpointTarget, HttpProtocol, Resolution, ResolutionRequest,
    ServiceBinding, ServiceBindingResolution, ServiceBindings, ServiceTarget,
};

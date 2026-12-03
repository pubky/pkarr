use std::num::NonZeroU16;

use crate::{EndpointFilter, Error, HttpProtocol, ServiceName};

#[cfg(feature = "service-protocol")]
mod wire;

/// HTTPS query shared by the client and relay.
///
/// Its JSON fields are `service`, `url_port`, and `supported_alpn`.
/// Converting it to a [`ResolutionRequest`] selects [`EndpointFilter::All`].
#[derive(Clone, Debug)]
#[cfg_attr(
    feature = "service-protocol",
    derive(serde::Serialize, serde::Deserialize),
    serde(deny_unknown_fields)
)]
pub struct ResolveRequest {
    service: ServiceName,
    url_port: NonZeroU16,
    #[cfg_attr(
        feature = "service-protocol",
        serde(deserialize_with = "wire::deserialize_protocols")
    )]
    supported_alpn: Vec<HttpProtocol>,
}

/// An HTTPS query and the endpoint types the local client can use.
#[derive(Clone, Debug)]
pub struct ResolutionRequest {
    query: ResolveRequest,
    endpoint_filter: EndpointFilter,
}

impl ResolutionRequest {
    /// Construct a request preserving the original port and full service name.
    /// Remove duplicate protocols while preserving client preference order.
    ///
    /// # Errors
    /// Rejects port zero and an empty protocol list.
    pub fn new(
        service: ServiceName,
        url_port: u16,
        supported_protocols: Vec<HttpProtocol>,
    ) -> Result<Self, Error> {
        let url_port =
            NonZeroU16::new(url_port).ok_or(Error::InvalidRequest("URL port must be nonzero"))?;
        let query = ResolveRequest {
            service,
            url_port,
            supported_alpn: normalize_protocols(supported_protocols)?,
        };
        Ok(Self::unfiltered(query))
    }

    fn unfiltered(query: ResolveRequest) -> Self {
        Self {
            query,
            endpoint_filter: EndpointFilter::All,
        }
    }

    /// Select endpoint types after following signed aliases. Defaults to all types.
    /// This preference is applied locally and omitted from relay requests.
    #[must_use]
    pub fn with_endpoint_filter(mut self, filter: EndpointFilter) -> Self {
        self.endpoint_filter = filter;
        self
    }

    /// Endpoint types the caller can use.
    pub fn endpoint_filter(&self) -> EndpointFilter {
        self.endpoint_filter
    }

    /// Original scoped service name, also used as SNI for direct TLS.
    pub fn service(&self) -> &ServiceName {
        &self.query.service
    }

    /// Original URL port, independent of a candidate's connection port.
    pub fn url_port(&self) -> u16 {
        self.query.url_port.get()
    }

    /// Preserve the validated port when constructing endpoint candidates.
    pub(super) fn nonzero_url_port(&self) -> NonZeroU16 {
        self.query.url_port
    }

    /// Protocols in client preference order.
    pub fn supported_protocols(&self) -> &[HttpProtocol] {
        &self.query.supported_alpn
    }
}

fn normalize_protocols(protocols: Vec<HttpProtocol>) -> Result<Vec<HttpProtocol>, Error> {
    if protocols.is_empty() {
        return Err(Error::InvalidRequest(
            "at least one HTTP protocol is required",
        ));
    }
    let mut unique = Vec::new();
    for protocol in protocols {
        if !unique.contains(&protocol) {
            unique.push(protocol);
        }
    }
    Ok(unique)
}

#[cfg(test)]
mod tests {
    use pkarr::Keypair;

    use super::*;

    #[test]
    fn request_preserves_preference_order_without_duplicate_protocols() {
        let service = Keypair::from_secret_key(&[1; 32]).to_z32().parse().unwrap();
        let request = ResolutionRequest::new(
            service,
            443,
            vec![
                HttpProtocol::Http11,
                HttpProtocol::Http2,
                HttpProtocol::Http11,
            ],
        )
        .unwrap();
        assert_eq!(
            request.supported_protocols(),
            &[HttpProtocol::Http11, HttpProtocol::Http2]
        );
    }

    #[test]
    fn request_rejects_zero_port_and_empty_protocols() {
        let service: ServiceName = Keypair::from_secret_key(&[1; 32]).to_z32().parse().unwrap();
        assert!(matches!(
            ResolutionRequest::new(service.clone(), 0, vec![HttpProtocol::Http11]),
            Err(Error::InvalidRequest(_))
        ));
        assert!(matches!(
            ResolutionRequest::new(service, 443, vec![]),
            Err(Error::InvalidRequest(_))
        ));
    }
}

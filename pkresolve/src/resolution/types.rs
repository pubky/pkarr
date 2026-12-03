//! Requests, endpoint candidates, and resolution results.

use std::{net::IpAddr, num::NonZeroU16, time::Instant};

use crate::{Error, PublicKey, ServiceName};

/// Supported TCP HTTP application protocols. HTTP/3 needs a separate policy.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[cfg_attr(
    feature = "service-protocol",
    derive(serde::Serialize, serde::Deserialize)
)]
pub enum HttpProtocol {
    /// HTTP/1.1; the default HTTPS protocol when defaults are allowed.
    #[cfg_attr(feature = "service-protocol", serde(rename = "http/1.1"))]
    Http11,
    /// HTTP/2 over TLS.
    #[cfg_attr(feature = "service-protocol", serde(rename = "h2"))]
    Http2,
}

impl HttpProtocol {
    /// TLS ALPN identifier.
    pub fn alpn(self) -> &'static str {
        match self {
            Self::Http11 => "http/1.1",
            Self::Http2 => "h2",
        }
    }
}

/// Which signed HTTPS endpoint types the caller can use.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum EndpointFilter {
    /// Include direct TLS and ICANN endpoints in signed priority order.
    #[default]
    All,
    /// Include only hostnames authenticated with Web PKI.
    IcannOnly,
    /// Include only addresses authenticated with the final owner's raw key.
    DirectOnly,
}

impl EndpointFilter {
    pub(super) fn allows(self, target: &EndpointTarget) -> bool {
        match self {
            Self::All => true,
            Self::IcannOnly => matches!(target, EndpointTarget::Icann { .. }),
            Self::DirectOnly => matches!(target, EndpointTarget::DirectTls(_)),
        }
    }
}

/// Original service scope, client-supported protocols, and local endpoint filter.
/// With `service-protocol`, supports Serde using `service`, `url_port`, and
/// `supported_alpn` fields. Deserialization validates all fields and removes
/// duplicate ALPNs while preserving preference order.
#[derive(Clone, Debug)]
#[cfg_attr(
    feature = "service-protocol",
    derive(serde::Serialize, serde::Deserialize)
)]
#[cfg_attr(feature = "service-protocol", serde(deny_unknown_fields))]
pub struct ResolutionRequest {
    service: ServiceName,
    url_port: NonZeroU16,
    #[cfg_attr(
        feature = "service-protocol",
        serde(rename = "supported_alpn", deserialize_with = "deserialize_protocols")
    )]
    supported_protocols: Vec<HttpProtocol>,
    #[cfg_attr(feature = "service-protocol", serde(skip))]
    endpoint_filter: EndpointFilter,
}

#[cfg(feature = "service-protocol")]
fn deserialize_protocols<'de, D: serde::Deserializer<'de>>(
    deserializer: D,
) -> Result<Vec<HttpProtocol>, D::Error> {
    use serde::{de::Error as _, Deserialize};

    let protocols = Vec::<HttpProtocol>::deserialize(deserializer)?;
    normalize_protocols(protocols).map_err(D::Error::custom)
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
        let supported_protocols = normalize_protocols(supported_protocols)?;
        Ok(Self {
            service,
            url_port,
            supported_protocols,
            endpoint_filter: EndpointFilter::All,
        })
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
        &self.service
    }

    /// Original URL port, independent of a candidate's connection port.
    pub fn url_port(&self) -> u16 {
        self.url_port.get()
    }

    /// Preserve the validated port when constructing endpoint candidates.
    pub(super) fn nonzero_url_port(&self) -> NonZeroU16 {
        self.url_port
    }

    /// Protocols in client preference order.
    pub fn supported_protocols(&self) -> &[HttpProtocol] {
        &self.supported_protocols
    }
}

/// How to connect to and authenticate a signed HTTPS endpoint.
#[derive(Clone, Debug, PartialEq, Eq)]
#[cfg_attr(
    feature = "service-protocol",
    derive(serde::Serialize, serde::Deserialize)
)]
#[cfg_attr(
    feature = "service-protocol",
    serde(tag = "kind", content = "target", rename_all = "snake_case")
)]
pub enum EndpointTarget {
    /// Signed addresses and hints. Authenticate with [`Resolution::tls_public_key`]
    /// and use the original service name as SNI.
    DirectTls(Vec<IpAddr>),
    /// HTTPS endpoint authenticated with Web PKI.
    Icann {
        /// Hostname for the HTTPS request, SNI, and certificate verification.
        hostname: String,
        /// Optional IPv4 and IPv6 hints from this endpoint's HTTPS record.
        #[cfg_attr(
            feature = "service-protocol",
            serde(default, skip_serializing_if = "Vec::is_empty")
        )]
        address_hints: Vec<IpAddr>,
    },
}

/// One compatible route from a signed HTTPS ServiceMode record.
#[derive(Clone, Debug, PartialEq, Eq)]
#[cfg_attr(
    feature = "service-protocol",
    derive(serde::Serialize, serde::Deserialize)
)]
pub struct EndpointCandidate {
    /// Connection destination and required authentication method.
    #[cfg_attr(feature = "service-protocol", serde(flatten))]
    pub target: EndpointTarget,
    /// Effective connection port from the HTTPS record or the original URL.
    pub port: NonZeroU16,
    /// Lower values are preferred; callers shuffle equal-priority candidates.
    pub priority: u16,
    /// Compatible ALPNs in client preference order.
    pub protocols: Vec<HttpProtocol>,
}

/// ServiceMode SVCB records advertised by the final owner in a signed alias chain.
#[derive(Clone, Debug)]
pub struct ServiceBindings {
    /// Exact final record owner. Its public key identifies the packet signer.
    pub owner: ServiceName,
    /// Records in ascending priority order with all advertised parameters.
    pub bindings: Vec<pkarr::dns::rdata::SVCB<'static>>,
    /// Earliest expiry across the packets used for this lookup.
    pub expires_at: Instant,
}

impl ServiceBindings {
    /// Iterate over the signed records with the final owner needed to interpret each target.
    pub fn iter(&self) -> impl ExactSizeIterator<Item = ServiceBinding<'_>> {
        self.bindings.iter().map(|record| ServiceBinding {
            owner: &self.owner,
            record,
        })
    }
}

/// A signed ServiceMode record paired with its final owner.
#[derive(Clone, Copy, Debug)]
pub struct ServiceBinding<'a> {
    owner: &'a ServiceName,
    record: &'a pkarr::dns::rdata::SVCB<'static>,
}

impl<'a> ServiceBinding<'a> {
    /// Original record, including its signed target, priority, and service parameters.
    pub fn record(&self) -> &'a pkarr::dns::rdata::SVCB<'static> {
        self.record
    }

    /// The name to use for address lookup. A root target uses the record's owner.
    ///
    /// # Errors
    /// Returns an error for an invalid Pubky name or an AliasMode record.
    pub fn effective_target(&self) -> Result<ServiceTarget, Error> {
        if self.record.priority == 0 {
            return Err(Error::InvalidRecord("expected a ServiceMode record"));
        }
        if self.record.target.iter().next().is_none() {
            return Ok(ServiceTarget::Pubky(self.owner.clone()));
        }
        super::binding_records::explicit_target(&self.record.target)
            .ok_or(Error::InvalidRecord("invalid Pubky service target"))
    }
}

/// A name for address lookup after resolving a ServiceMode binding.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ServiceTarget {
    /// Look up addresses at this exact name in the key owner's signed packet.
    Pubky(ServiceName),
    /// Look up addresses in DNS using the original wire labels.
    Dns(pkarr::dns::Name<'static>),
}

/// The result of following signed SVCB aliases from a Pubky name.
#[derive(Clone, Debug)]
pub enum ServiceBindingResolution {
    /// The signed packet contains the service bindings.
    Bindings(Box<ServiceBindings>),
    /// The signed alias delegates the next SVCB query to public DNS.
    DnsAlias {
        /// Absolute query name, including any service labels in the alias.
        target: pkarr::dns::Name<'static>,
        /// Earliest expiry of the signed packets authorizing this delegation.
        expires_at: Instant,
    },
}

/// Connection options for an original Pubky service, with a shared reuse deadline.
#[derive(Clone, Debug)]
pub struct Resolution {
    /// Original Pubky service requested by the caller.
    pub service: ServiceName,
    /// Original URL port.
    pub url_port: u16,
    /// Final routing owner's raw TLS key for direct connections.
    pub tls_public_key: PublicKey,
    /// Compatible endpoints in ascending signed priority order across target types.
    pub candidates: Vec<EndpointCandidate>,
    /// Earliest expiry of all packets used to derive these candidates.
    pub expires_at: Instant,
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

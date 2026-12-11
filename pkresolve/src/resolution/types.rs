//! Requests, endpoint candidates, and resolution results.

use std::{net::IpAddr, num::NonZeroU16, time::Instant};

use crate::{
    dns::{rdata::SVCB, Name},
    Error, PublicKey, ServiceName,
};

/// HTTP protocols a client can use for an HTTPS endpoint.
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
    /// HTTP/3 over QUIC (UDP).
    #[cfg_attr(feature = "service-protocol", serde(rename = "h3"))]
    Http3,
}

impl HttpProtocol {
    /// TLS ALPN identifier.
    pub fn alpn(self) -> &'static str {
        match self {
            Self::Http11 => "http/1.1",
            Self::Http2 => "h2",
            Self::Http3 => "h3",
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

/// Connection choices derived from a fresh signed packet.
#[derive(Clone, Debug, PartialEq, Eq)]
#[cfg_attr(
    feature = "service-protocol",
    derive(serde::Serialize, serde::Deserialize)
)]
#[cfg_attr(feature = "service-protocol", serde(rename_all = "snake_case"))]
pub enum EndpointCandidates {
    /// Compatible HTTPS ServiceMode endpoints in ascending signed priority.
    HttpsRecords(Vec<HttpsEndpoint>),
    /// A single direct route when the applicable HTTPS record is absent.
    AddressFallback(DirectAddressEndpoint),
    /// A signed HTTPS AliasMode handoff to public DNS and Web PKI.
    DnsAlias {
        /// Query HTTPS at this exact absolute hostname (no port prefix).
        /// Use it for SNI, certificate verification, and the HTTP authority
        /// even when subsequent DNS records select a different socket target.
        hostname: String,
    },
}

/// A direct TLS route using A/AAAA records. Use the original service as SNI
/// and authenticate the peer with [`Resolution::tls_public_key`]. Address
/// records alone do not advertise HTTP/3 support.
#[derive(Clone, Debug, PartialEq, Eq)]
#[cfg_attr(
    feature = "service-protocol",
    derive(serde::Serialize, serde::Deserialize)
)]
pub struct DirectAddressEndpoint {
    /// Signed A/AAAA addresses at the origin host or the final alias target.
    pub addresses: Vec<IpAddr>,
    /// Original URL port.
    pub port: NonZeroU16,
}

/// One compatible route from a signed HTTPS ServiceMode record.
#[derive(Clone, Debug, PartialEq, Eq)]
#[cfg_attr(
    feature = "service-protocol",
    derive(serde::Serialize, serde::Deserialize)
)]
pub struct HttpsEndpoint {
    /// Connection destination and required authentication method.
    #[cfg_attr(feature = "service-protocol", serde(flatten))]
    pub target: EndpointTarget,
    /// Effective connection port from the HTTPS record or the original URL.
    pub port: NonZeroU16,
    /// Lower values are preferred; callers shuffle equal-priority candidates.
    pub priority: NonZeroU16,
    /// Compatible ALPNs in client preference order.
    pub protocols: Vec<HttpProtocol>,
}

/// ServiceMode SVCB records advertised by the final owner in a signed alias chain.
#[derive(Clone, Debug)]
pub struct ServiceBindings {
    pub(super) owner: ServiceName,
    pub(super) bindings: Vec<SVCB<'static>>,
    /// Earliest expiry across the packets used for this lookup.
    pub expires_at: Instant,
}

impl ServiceBindings {
    /// Exact final record owner. Its public key identifies the packet signer.
    pub fn owner(&self) -> &ServiceName {
        &self.owner
    }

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
    record: &'a SVCB<'static>,
}

impl<'a> ServiceBinding<'a> {
    /// Original record, including its signed target, priority, and service parameters.
    pub fn record(&self) -> &'a SVCB<'static> {
        self.record
    }

    /// The name to use for address lookup. A root target uses the record's owner.
    ///
    /// # Errors
    /// Returns an error for an invalid Pubky target name.
    pub fn effective_target(&self) -> Result<ServiceTarget, Error> {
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
    Dns(Name<'static>),
}

/// The result of following signed SVCB aliases from a Pubky name.
#[derive(Clone, Debug)]
pub enum ServiceBindingResolution {
    /// The signed packet contains the service bindings.
    Bindings(Box<ServiceBindings>),
    /// The signed alias delegates the next SVCB query to public DNS.
    DnsAlias {
        /// Absolute query name, including any service labels in the alias.
        target: Name<'static>,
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
    /// Final Pubky routing owner's raw key for direct connections. A public
    /// DNS alias delegates authentication to Web PKI and supplies no raw key.
    pub tls_public_key: Option<PublicKey>,
    /// Advertised HTTPS endpoints, a direct address fallback, or a DNS handoff.
    pub candidates: EndpointCandidates,
    /// Earliest expiry of all packets used to derive these candidates.
    pub expires_at: Instant,
}

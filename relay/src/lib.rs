//! A server that functions as a [pkarr](https://github.com/pubky/pkarr/) [relay](https://github.com/pubky/pkarr/blob/main/design/relays.md).
//!
//! You can run this relay as a binary or a crate for testing purposes.
//!

#![deny(missing_docs)]
#![deny(rustdoc::broken_intra_doc_links)]
#![cfg_attr(not(test), deny(clippy::unwrap_used))]

mod batch;
mod config;
mod dht_service;
mod error;
mod extractors;
mod handlers;
mod http_server;
mod index;
mod quota_config;
mod rate_limiting;
mod real_ip;
mod response;

use std::{
    net::{Ipv4Addr, SocketAddr, SocketAddrV4, TcpListener, ToSocketAddrs},
    path::{Path, PathBuf},
    sync::Arc,
    time::Duration,
};

use anyhow::anyhow;
use axum::{extract::DefaultBodyLimit, http::HeaderName, Router};

use tower_http::{cors::CorsLayer, timeout::RequestBodyDeadlineLayer, trace::TraceLayer};
use tracing::info;

use pkarr::{
    dht::{DhtClient, DhtConfig, ReportPolicy},
    extra::lmdb_cache::LmdbCache,
    Timestamp, PKARR_DHT_STORED_NODES, PKARR_INVALID_SIGNED_PACKET_SEQ,
};
use url::Url;

use config::{RelayConfig, CACHE_DIR};
use dht_service::DhtService;
use http_server::HttpServer;
use real_ip::ClientIdentity;

pub use config::ClientIdentityConfig;
/// IP network used in [`ClientIdentityConfig::HttpHeader::trusted_proxies`].
pub use ipnet::IpNet;
pub use quota_config::{RequestCountQuota, TimeUnit};
pub use rate_limiting::RateLimiterConfig;

const HTTP_REQUEST_BODY_TIMEOUT: Duration = Duration::from_secs(30);
const SINGLE_PACKET_BODY_LIMIT: usize = 1104;
const BATCH_PER_KEY_BODY_BYTES: usize = 2048;
const BATCH_BODY_OVERHEAD_BYTES: usize = 4096;

/// A builder for Pkarr [Relay]
pub struct RelayBuilder {
    config: RelayConfig,
    dht: DhtConfig,
    report_policy: ReportPolicy,
}

impl RelayBuilder {
    fn from_config(config: RelayConfig) -> Self {
        Self {
            dht: dht_config(&config),
            config,
            report_policy: ReportPolicy::mainnet(),
        }
    }

    /// Set the port for the HTTP endpoint.
    pub fn http_port(&mut self, port: u16) -> &mut Self {
        self.config.http.port = port;

        self
    }

    /// Set the maximum number of public keys accepted in a single `/batch` request.
    ///
    /// Defaults to `64`. Must be between `1` and `1024`.
    pub fn max_batch_keys(&mut self, max_batch_keys: usize) -> &mut Self {
        self.config.http.max_batch_keys = max_batch_keys;

        self
    }

    /// Set how HTTP requests identify clients for IP-based rate limits.
    ///
    /// Defaults to the TCP peer address. Header mode requires a nonempty proxy
    /// allowlist and exactly one valid client IP header on every request,
    /// including when rate limiting is disabled. Invalid settings fail at startup.
    ///
    /// # Examples
    ///
    /// ```
    /// use pkarr_relay::{ClientIdentityConfig, IpNet, Relay};
    ///
    /// let proxy: IpNet = "127.0.0.1/32".parse()?;
    /// let mut builder = Relay::builder();
    /// builder.client_identity(ClientIdentityConfig::HttpHeader {
    ///     header: "X-Real-IP".into(),
    ///     trusted_proxies: vec![proxy],
    /// });
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    pub fn client_identity(&mut self, identity: ClientIdentityConfig) -> &mut Self {
        self.config.http.client_identity = identity;
        self
    }

    /// Set the storage directory.
    ///
    /// This Relay's cache will be stored in a subdirectory (`pkarr-cache`) inside
    /// that storage directory
    ///
    /// Defaults to the path to the user's data directory
    pub fn storage(&mut self, storage: PathBuf) -> &mut Self {
        self.config.cache.path = Some(storage.join(CACHE_DIR));

        self
    }

    /// See [pkarr::ClientBuilder::cache_size]
    ///
    /// Defaults to `1_000_000`
    pub fn cache_size(&mut self, size: usize) -> &mut Self {
        self.config.cache.size = size;

        self
    }

    /// Disable the rate limiter.
    ///
    /// Useful when running in a local test network.
    pub fn disable_rate_limiter(&mut self) -> &mut Self {
        self.config.rate_limiter = None;

        self
    }

    /// Set the [RateLimiterConfig].
    ///
    /// Defaults to [RateLimiterConfig::default].
    pub fn rate_limiter_config(&mut self, config: RateLimiterConfig) -> &mut Self {
        self.config.rate_limiter = Some(config);

        self
    }

    /// Set the policy used to classify DHT query diagnostics.
    ///
    /// Defaults to [`ReportPolicy::mainnet`].
    pub fn report_policy(&mut self, policy: ReportPolicy) -> &mut Self {
        self.report_policy = policy;

        self
    }

    /// Allows mutating the DHT configuration.
    pub fn dht<F>(&mut self, f: F) -> &mut Self
    where
        F: FnOnce(&mut DhtConfig) -> &mut DhtConfig,
    {
        f(&mut self.dht);

        self
    }

    /// Set the maximum request timeout for DHT requests.
    pub fn request_timeout(&mut self, timeout: Duration) -> &mut Self {
        self.dht.request_timeout = timeout;

        self
    }

    /// Run a Pkarr relay with the provided configuration.
    ///
    /// # Safety
    /// This method is marked as unsafe because it uses `LmdbCache`, which can lead to
    /// undefined behavior if the lock file is corrupted or improperly handled.
    pub async unsafe fn run(self) -> anyhow::Result<Relay> {
        unsafe { self.run_with_http_bind(Ipv4Addr::UNSPECIFIED).await }
    }

    async unsafe fn run_with_http_bind(mut self, http_bind_ip: Ipv4Addr) -> anyhow::Result<Relay> {
        let config = self.config;
        tracing::debug!(?config, "Pkarr server config");
        config::validate_http(&config.http)?;
        let http_limits = http_server::Limits::from(&config.http);
        let max_batch_keys = config.http.max_batch_keys;
        let identity = ClientIdentity::from_config(config.http.client_identity)?;

        let cache_path = config
            .cache
            .path
            .unwrap_or_else(|| {
                tracing::warn!("Cache path is not configured, running ephemeral Relay");
                std::env::temp_dir().join(Timestamp::now().to_string())
            })
            .join(CACHE_DIR);

        let cache = Arc::new(LmdbCache::open(&cache_path, config.cache.size)?);

        let rate_limiters =
            build_rate_limiters(config.rate_limiter.as_ref(), &mut self.dht).await?;

        let dht_client = DhtClient::build(self.dht)?;

        let listener = TcpListener::bind((http_bind_ip, config.http.port))?;
        // Tokio requires a non-blocking listener when converting from std.
        listener.set_nonblocking(true)?;

        let node_address = dht_client.info().await.local_addr();
        let relay_address = listener.local_addr()?;

        info!("Cache path: {cache_path:?}");
        info!("Running as a DHT node on {node_address}");
        info!("Running as a relay on TCP socket {relay_address}");

        let dht = DhtService::new(
            config.cache.minimum_ttl,
            config.cache.maximum_ttl,
            cache,
            dht_client,
            self.report_policy,
            rate_limiters.user_dht,
        );
        let state = AppState {
            dht,
            max_batch_keys,
        };
        let app = create_app(state, rate_limiters.http);
        let http_server = HttpServer::spawn(listener, app, http_limits, identity)?;

        Ok(Relay {
            http_server,
            relay_address,
        })
    }
}

/// A running instance of a Pkarr relay server.
pub struct Relay {
    http_server: HttpServer,
    relay_address: SocketAddr,
}

impl Relay {
    /// Create a builder for running a [Relay]
    pub fn builder() -> RelayBuilder {
        RelayBuilder::from_config(RelayConfig::default())
    }

    /// Run a [Relay] with a configuration file path.
    ///
    /// # Safety
    /// Homeserver uses LMDB, opening which is marked [unsafe](https://docs.rs/heed/latest/heed/struct.EnvOpenOptions.html#safety-1),
    /// because the possible Undefined Behavior (UB) if the lock file is broken.
    pub async unsafe fn run_with_config_file(
        config_path: impl AsRef<Path>,
    ) -> anyhow::Result<Self> {
        let config = RelayConfig::load(config_path).await?;
        unsafe { RelayBuilder::from_config(config).run().await }
    }

    /// Run an ephemeral Pkarr relay on a random port number for testing purposes.
    /// Binds to `127.0.0.1`.
    /// # Arguments
    /// * `bootstrap` - DHT node addresses used for bootstrapping.
    ///
    /// # Safety
    /// Homeserver uses LMDB, opening which is marked [unsafe](https://docs.rs/heed/latest/heed/struct.EnvOpenOptions.html#safety-1),
    /// because the possible Undefined Behavior (UB) if the lock file is broken.
    pub async fn run_test<T: ToSocketAddrs>(bootstrap: &[T]) -> anyhow::Result<Self> {
        Self::run_test_on_port(bootstrap, 0).await
    }

    async fn run_test_on_port<T: ToSocketAddrs>(
        bootstrap: &[T],
        http_port: u16,
    ) -> anyhow::Result<Self> {
        let mut builder = Self::builder();
        builder
            .http_port(http_port)
            .disable_rate_limiter()
            .report_policy(ReportPolicy::testnet())
            .request_timeout(Duration::from_millis(100));
        builder.dht.bootstrap = Some(to_socket_address_v4(bootstrap));
        builder.dht.server_mode = true;
        builder.dht.bind_address = Some(Ipv4Addr::LOCALHOST);

        unsafe { builder.run_with_http_bind(Ipv4Addr::LOCALHOST).await }
    }

    /// Run a Pkarr testnet relay with HTTP bound to `127.0.0.1:15411`.
    ///
    /// # Safety
    /// Homeserver uses LMDB, opening which is marked [unsafe](https://docs.rs/heed/latest/heed/struct.EnvOpenOptions.html#safety-1),
    /// because the possible Undefined Behavior (UB) if the lock file is broken.
    #[cfg(feature = "testnet")]
    pub async unsafe fn run_testnet() -> anyhow::Result<Self> {
        let testnet = mainline::Testnet::builder(10).build()?;

        // Leaking the testnet to avoid dropping and shutting them down.
        for node in testnet.nodes {
            Box::leak(Box::new(node));
        }

        Self::run_test_on_port(&testnet.bootstrap, 15411).await
    }

    /// Returns the HTTP socket address of the relay.
    pub fn relay_address(&self) -> SocketAddr {
        self.relay_address
    }

    /// Returns the localhost URL of the HTTP server.
    pub fn local_url(&self) -> Url {
        Url::parse(&format!("http://localhost:{}", self.relay_address.port()))
            .expect("local_url should be formatted fine")
    }

    /// Shutdown the relay server.
    pub fn shutdown(&self) {
        self.http_server.shutdown();
    }
}

fn dht_config(config: &RelayConfig) -> DhtConfig {
    let mut dht_config = DhtConfig::default();
    dht_config.port = config.mainline.port;
    dht_config.public_ip = config.mainline.public_ip;
    dht_config.request_timeout = Duration::from_secs(config.mainline.request_timeout_seconds);
    dht_config
}

struct RateLimiters {
    http: Option<rate_limiting::IpRateLimiter>,
    user_dht: Option<rate_limiting::UserDhtRateLimiter>,
}

async fn build_rate_limiters(
    rate_limiter_config: Option<&RateLimiterConfig>,
    dht_config: &mut DhtConfig,
) -> anyhow::Result<RateLimiters> {
    let Some(rate_limiter_config) = rate_limiter_config else {
        return Ok(RateLimiters {
            http: None,
            user_dht: None,
        });
    };

    let http = rate_limiting::IpRateLimiter::new(rate_limiter_config)
        .await
        .map_err(|e| anyhow!("Failed to build IpRateLimiter: {e}"))?;
    let user_dht = rate_limiting::UserDhtRateLimiter::new(rate_limiter_config)
        .await
        .map_err(|e| anyhow!("Failed to build UserDhtRateLimiter: {e}"))?;
    rate_limiting::DhtRateLimiter::install(dht_config, rate_limiter_config)
        .map_err(|e| anyhow!("Failed to build DhtRateLimiter: {e}"))?;

    Ok(RateLimiters {
        http: Some(http),
        user_dht: Some(user_dht),
    })
}

pub(crate) fn batch_body_limit(max_batch_keys: usize) -> usize {
    max_batch_keys
        .saturating_mul(BATCH_PER_KEY_BODY_BYTES)
        .saturating_add(BATCH_BODY_OVERHEAD_BYTES)
}

fn create_app(state: AppState, rate_limiter: Option<rate_limiting::IpRateLimiter>) -> Router {
    let batch_limit = batch_body_limit(state.max_batch_keys);
    let batch_routes = axum::routing::get(crate::batch::batch_get)
        .post(crate::batch::batch_post)
        .put(crate::batch::batch_put)
        .layer(DefaultBodyLimit::max(batch_limit));

    let mut router = Router::new()
        .route("/healthz", axum::routing::get(crate::batch::healthz))
        .route("/batch", batch_routes)
        .route(
            "/{key}",
            axum::routing::get(crate::handlers::get).put(crate::handlers::put),
        )
        .route("/", axum::routing::get(crate::handlers::index))
        .with_state(state)
        .layer(DefaultBodyLimit::max(SINGLE_PACKET_BODY_LIMIT))
        .layer(RequestBodyDeadlineLayer::new(HTTP_REQUEST_BODY_TIMEOUT))
        .layer(cors_layer())
        .layer(TraceLayer::new_for_http());

    if let Some(rate_limiter) = rate_limiter {
        router = rate_limiter.layer(router);
    }

    router
}

fn cors_layer() -> CorsLayer {
    let invalid_signed_packet_seq_header =
        HeaderName::from_bytes(PKARR_INVALID_SIGNED_PACKET_SEQ.as_bytes())
            .expect("Pkarr invalid signed packet seq header name is valid");
    let dht_stored_nodes_header = HeaderName::from_bytes(PKARR_DHT_STORED_NODES.as_bytes())
        .expect("Pkarr DHT stored nodes header name is valid");

    CorsLayer::very_permissive()
        .expose_headers([invalid_signed_packet_seq_header, dht_stored_nodes_header])
}

fn to_socket_address_v4<T: ToSocketAddrs>(bootstrap: &[T]) -> Vec<SocketAddrV4> {
    bootstrap
        .iter()
        .flat_map(|address| {
            address.to_socket_addrs().map(|addresses| {
                addresses
                    .filter_map(|address| match address {
                        SocketAddr::V4(address) => Some(address),
                        SocketAddr::V6(_) => None,
                    })
                    .collect::<Box<[_]>>()
            })
        })
        .flatten()
        .collect()
}

#[derive(Debug, Clone)]
pub(crate) struct AppState {
    pub(crate) dht: DhtService,
    pub(crate) max_batch_keys: usize,
}

#[cfg(test)]
mod tests {
    use std::{net::Ipv4Addr, num::NonZeroU32, time::Duration};

    use http::StatusCode;
    use pkarr::{
        Keypair, SignedPacket, Timestamp, PKARR_DHT_STORED_NODES, PKARR_INVALID_SIGNED_PACKET_SEQ,
    };

    use super::{dht_config, to_socket_address_v4, RateLimiterConfig, Relay, RequestCountQuota};

    #[tokio::test]
    async fn relay_applies_configured_peer_filter_before_dht_quota() {
        use std::{net::SocketAddrV4, sync::Arc};

        #[derive(Debug)]
        struct AllowPeer(SocketAddrV4);

        impl pkarr::dht::RequestFilter for AllowPeer {
            fn allow_request(&self, from: SocketAddrV4) -> bool {
                from == self.0
            }
        }

        let allowed = "127.0.0.1:10001".parse().unwrap();
        let denied = "127.0.0.1:10002".parse().unwrap();
        let mut builder = Relay::builder();
        builder.dht(|config| {
            config.request_filter = Some(Arc::new(AllowPeer(allowed)));
            config
        });
        builder.rate_limiter_config(RateLimiterConfig {
            dht_quota: "1r/h".parse().unwrap(),
            ..Default::default()
        });

        super::build_rate_limiters(builder.config.rate_limiter.as_ref(), &mut builder.dht)
            .await
            .unwrap();
        let filter = builder.dht.request_filter.unwrap();
        assert!(!filter.allow_request(denied));
        assert!(
            filter.allow_request(allowed),
            "denial consumed the shared IP quota"
        );
        assert!(!filter.allow_request(allowed));
    }

    #[tokio::test]
    async fn run_test_binds_http_to_loopback() {
        let relay = Relay::run_test::<std::net::SocketAddrV4>(&[])
            .await
            .unwrap();
        let address = relay.relay_address();
        assert_eq!(address.ip(), Ipv4Addr::LOCALHOST);
        assert_ne!(address.port(), 0);
        relay.shutdown();
    }

    #[test]
    fn relay_dht_timeout_defaults_when_omitted() {
        let default_config = crate::config::RelayConfig::default();
        assert_eq!(
            dht_config(&default_config).request_timeout,
            Duration::from_secs(2)
        );

        for input in ["", "[mainline]\nport = 6881"] {
            let config: crate::config::RelayConfig = toml::from_str(input).unwrap();
            assert_eq!(dht_config(&config).request_timeout, Duration::from_secs(2));
        }
    }

    #[test]
    fn relay_dht_timeout_uses_configured_seconds() {
        let config: crate::config::RelayConfig =
            toml::from_str("[mainline]\nrequest_timeout_seconds = 7").unwrap();

        assert_eq!(dht_config(&config).request_timeout, Duration::from_secs(7));
    }

    #[test]
    fn relay_config_maps_public_ip_to_dht() {
        let config: crate::config::RelayConfig = toml::from_str(
            r#"
[mainline]
public_ip = "203.0.113.10"
"#,
        )
        .unwrap();

        assert_eq!(
            dht_config(&config).public_ip,
            Some(Ipv4Addr::new(203, 0, 113, 10))
        );
    }

    #[tokio::test]
    async fn cors_exposes_invalid_signed_packet_seq_header() {
        let testnet = mainline::Testnet::builder(2).build().unwrap();
        let relay = run_rate_limited_relay(&testnet).await;

        let response = reqwest::Client::new()
            .get(relay.local_url())
            .header("Origin", "https://example.com")
            .send()
            .await
            .unwrap();

        assert_eq!(response.status(), StatusCode::OK);

        let exposed_headers = response
            .headers()
            .get("access-control-expose-headers")
            .unwrap()
            .to_str()
            .unwrap();

        assert!(exposed_headers.split(',').any(|header| header
            .trim()
            .eq_ignore_ascii_case(PKARR_INVALID_SIGNED_PACKET_SEQ)));
        assert!(exposed_headers
            .split(',')
            .any(|header| header.trim().eq_ignore_ascii_case(PKARR_DHT_STORED_NODES)));

        relay.shutdown();
    }

    #[tokio::test]
    async fn user_dht_rate_limit_only_blocks_dht_operations() {
        let testnet = mainline::Testnet::builder(2).build().unwrap();
        let relay = run_rate_limited_relay(&testnet).await;
        let http = reqwest::Client::new();
        let keypair = Keypair::random();
        let signed_packet = signed_packet(&keypair);
        let relay_url = relay.local_url();

        let put_response = http
            .put(relay_url.join(&keypair.public_key().to_string()).unwrap())
            .body(signed_packet.to_relay_payload())
            .send()
            .await
            .unwrap();
        assert_eq!(put_response.status(), StatusCode::NO_CONTENT);
        put_response
            .headers()
            .get(PKARR_DHT_STORED_NODES)
            .unwrap()
            .to_str()
            .unwrap()
            .parse::<u32>()
            .unwrap();

        let local_cache_response = http
            .get(
                relay_url
                    .join(&format!("{}?policy=CacheOnly", keypair.public_key()))
                    .unwrap(),
            )
            .send()
            .await
            .unwrap();
        assert_eq!(local_cache_response.status(), StatusCode::OK);

        let cache_first_response = http
            .get(
                relay_url
                    .join(&format!("{}?policy=CacheFirst", keypair.public_key()))
                    .unwrap(),
            )
            .send()
            .await
            .unwrap();
        assert_eq!(cache_first_response.status(), StatusCode::OK);

        let dht_response = http
            .get(
                relay_url
                    .join(&format!("{}?policy=NetworkOnly", keypair.public_key()))
                    .unwrap(),
            )
            .send()
            .await
            .unwrap();
        assert_eq!(dht_response.status(), StatusCode::TOO_MANY_REQUESTS);

        relay.shutdown();
    }

    #[tokio::test]
    async fn trusted_header_controls_user_dht_rate_limits() {
        let testnet = mainline::Testnet::builder(2).build().unwrap();
        let relay = run_rate_limited_relay_with_identity(
            &testnet,
            crate::ClientIdentityConfig::HttpHeader {
                header: "CF-Connecting-IP".into(),
                trusted_proxies: vec!["127.0.0.1/32".parse().unwrap()],
            },
        )
        .await;
        let http = reqwest::Client::new();
        for (ip, expected) in [
            ("198.51.100.1", StatusCode::NO_CONTENT),
            ("::ffff:198.51.100.1", StatusCode::TOO_MANY_REQUESTS),
            ("2001:db8::1", StatusCode::NO_CONTENT),
            ("2001:db8::1", StatusCode::TOO_MANY_REQUESTS),
        ] {
            let keypair = Keypair::random();
            let response = http
                .put(
                    relay
                        .local_url()
                        .join(&keypair.public_key().to_string())
                        .unwrap(),
                )
                .header("cf-connecting-ip", ip)
                .body(signed_packet(&keypair).to_relay_payload())
                .send()
                .await
                .unwrap();
            assert_eq!(response.status(), expected, "{ip}");
            let _ = response.bytes().await.unwrap();
        }
        relay.shutdown();
    }

    #[tokio::test]
    async fn builder_rejects_invalid_identity_before_starting_relay() {
        for (header, trusted_proxies, invalid_field) in [
            ("X-Real-IP", vec![], "trusted_proxies"),
            ("", vec!["127.0.0.1/32"], "header"),
            ("bad header", vec!["127.0.0.1/32"], "header"),
            ("bad:header", vec!["127.0.0.1/32"], "header"),
        ] {
            let mut builder = Relay::builder();
            builder.client_identity(crate::ClientIdentityConfig::HttpHeader {
                header: header.into(),
                trusted_proxies: trusted_proxies
                    .into_iter()
                    .map(|network| network.parse().unwrap())
                    .collect(),
            });
            let result = unsafe { builder.run().await };
            match result {
                Err(error) => assert!(error
                    .to_string()
                    .contains(&format!("http.client_identity.{invalid_field}"))),
                Ok(relay) => {
                    relay.shutdown();
                    panic!("invalid client identity must fail at startup");
                }
            }
        }
    }

    async fn run_rate_limited_relay(testnet: &mainline::Testnet) -> Relay {
        run_rate_limited_relay_with_identity(testnet, crate::ClientIdentityConfig::default()).await
    }

    async fn run_rate_limited_relay_with_identity(
        testnet: &mainline::Testnet,
        identity: crate::ClientIdentityConfig,
    ) -> Relay {
        let storage = std::env::temp_dir().join(format!("pkarr-relay-{}", Timestamp::now()));
        let mut builder = Relay::builder();
        builder
            .cache_size(10)
            .client_identity(identity)
            .http_port(0)
            .storage(storage)
            .rate_limiter_config(RateLimiterConfig {
                quota: "60r/s".parse::<RequestCountQuota>().unwrap(),
                burst: NonZeroU32::new(100),
                dht_quota: "60r/s".parse::<RequestCountQuota>().unwrap(),
                dht_burst: NonZeroU32::new(100),
                user_dht_quota: "1r/h".parse::<RequestCountQuota>().unwrap(),
                user_dht_burst: NonZeroU32::new(1),
            })
            .request_timeout(Duration::from_millis(100))
            .dht(|config| {
                config.bootstrap = Some(to_socket_address_v4(&testnet.bootstrap));
                config.bind_address = Some(Ipv4Addr::LOCALHOST);
                config
            });

        unsafe { builder.run().await.unwrap() }
    }

    fn signed_packet(keypair: &Keypair) -> SignedPacket {
        SignedPacket::builder()
            .txt(
                "example.com".try_into().unwrap(),
                "rate-limited".try_into().unwrap(),
                300,
            )
            .sign(keypair)
            .unwrap()
    }
}

# pkresolve

Pubky endpoint resolution from signed PKARR packets. This workspace crate
depends on `pkarr` for packet types and parsing. Packet providers own network
I/O; the resolver has no HTTP stack or async runtime dependency.

For a map of the crate and a worked alias example, see
[How pkresolve resolves a service](../docs/pkresolve.md).

Imported from `pubky/pkresolve` at commit
`96e6ec73d3bc021e1f4a799f3a5b4db4bc9b30d2`. The MIT license and copyright
are preserved in [LICENSE](LICENSE).

## Bundle client

Enable the optional `service-client` feature to use `pkresolve::ServiceClient`
for packet caching and bundle processing. It is disabled by default:

```toml
pkresolve = { path = "path/to/pkarr/pkresolve", features = ["service-client"] }
```

Call `prepare(request)` to obtain cached endpoints or a `BundleRequest`.
POST its JSON body to `/v1/resolve`. Pass the retained request and response
bytes to `accept_bundle()` for both success and error bundles. Handle HTTP
errors without a bundle in your HTTP stack. After successful replay, the
client caches the owner packets it used with their original `last_seen`.

See the [prototype limits](#status).

## Shared service protocol

Enable `service-protocol` to use the Serde types in
`pkresolve::service_protocol`. The `service-client` feature enables it
automatically.

Serialize `ResolveRequest::from(&request)` to send a local `ResolutionRequest`
to a relay. Only the `service`, `url_port`, and `supported_alpn` fields travel
on the wire. The client keeps the original request and applies its endpoint
filter during replay. On the relay, deserialize a `ResolveRequest` and convert
it with `ResolutionRequest::from(wire_request)` to resolve all endpoint types.
Decoding validates the service, port, and ALPNs, removes duplicate protocols
in preference order, and rejects missing or unknown fields.

`ResolveBundle` carries the schema version, base64 packet strings, and a
required `BundleResolution` summary. Create the summary with
`BundleResolution::from(resolution)`. It contains the service, URL port,
endpoint candidates, and the raw key used for direct TLS when applicable.
Schema 5 adds `dns_alias` alongside `https_records` and `address_fallback`.
A DNS alias omits `tls_public_key`. Upgrade clients and relays together.
The `valid_until_unix_ms` field expresses expiry in Unix milliseconds on the
relay's clock. Clients derive their own monotonic deadline from the packets
to account for packet age during transport.

`ResolveErrorBundle` carries the same schema and packet encoding. Its
`error` field contains the relay's HTTP status and diagnostic message.
When decoding either type directly, check `service_protocol::BUNDLE_SCHEMA`
and verify the packet signatures before replay.
`ServiceClient` verifies signatures and replays the retained request with
the bundled packets. A signed routing failure returns the locally derived
error. If a packet is missing, `IncompleteBundle` identifies the next owner
in either bundle type. Its `relay` field holds the diagnostic for an error
bundle and is `None` for a success bundle. For HTTP examples, see the
[relay protocol](../docs/relay-resolve.md#errors).

## Packet providers

Pass the original HTTPS hostname and effective URL port to the resolver.
For `https://blog.<key>:8443/`, pass `blog.<key>` and `8443`. The resolver
looks up `_8443._https.blog.<key>`. For port `443`, it looks up `blog.<key>`.

```rust
let request = pkresolve::ResolutionRequest::new(
    format!("blog.{key}").parse()?,
    8443,
    vec![pkresolve::HttpProtocol::Http2, pkresolve::HttpProtocol::Http11],
)?;
let resolution = pkresolve::resolve_https_endpoints(&request, &provider)?;
```

Providers supply valid `Arc<SignedPacket>` values and own validation, caching,
and proof collection. Each key must return the same packet version throughout
one resolution. A `HashMap<PublicKey, Arc<SignedPacket>>` implements the trait.

For asynchronous packet retrieval, implement `AsyncPacketProvider` and await
the asynchronous entry point:

```rust
let resolution =
    pkresolve::resolve_https_endpoints_async(&request, &async_provider).await?;
```

Both entry points share routing and freshness checks. The synchronous entry
point needs no executor. The async entry point awaits each packet lookup;
dropping its future drops the pending lookup. Providers own I/O timeouts.

Match `resolution.candidates` to determine how the route was discovered:

- `EndpointCandidates::HttpsRecords(endpoints)` contains advertised HTTPS
  endpoints in ascending signed priority across both target types. Equal
  priorities have equal preference.
- `EndpointCandidates::AddressFallback(endpoint)` contains one direct TLS
  route. Try its signed A/AAAA addresses at the URL port. Use the original
  service as SNI and HTTP authority and verify `resolution.tls_public_key`.
  Address fallback requires HTTP/1.1 or HTTP/2. An HTTP/3-only request
  returns `NoCompatibleEndpoint` because addresses alone do not advertise QUIC.
- `EndpointCandidates::DnsAlias { hostname }` delegates HTTPS discovery and
  Web PKI authentication to the signed hostname. Query HTTPS in public DNS
  at that exact absolute name, including for nondefault URL ports. Use the
  original URL port as the default connection port. Keep the signed hostname
  for SNI and certificate verification through any subsequent DNS aliases
  or ServiceMode targets. Use it with the original URL port for HTTP authority.
  Apply the client's supported protocols and bound reuse by both the signed
  delegation's expiry and the DNS records' TTLs. `DirectOnly` rejects this
  handoff with `NoCompatibleEndpoint`.

Address fallback requires a fresh packet with no HTTPS record at the lookup
name. For `https://blog.<key>:8443`, look up HTTPS at
`_8443._https.blog.<key>` and use addresses at `blog.<key>` for fallback.
After an alias, use addresses at the exact final alias target. Incompatible
or disabled HTTPS records prevent fallback. `IcannOnly` excludes this route.

Include `HttpProtocol::Http3` in the request if your client can connect over
QUIC. An endpoint lists `Http3` only when its HTTPS record advertises `h3`.
Use QUIC over UDP for `h3` and TLS over TCP for `h2` or `http/1.1`.
For direct HTTP/3 connections, the QUIC client must verify the raw TLS key.

Authenticate each advertised endpoint according to its target type.

- For `EndpointTarget::DirectTls(addresses)`, connect to a signed address or
  hint. Use the original service as HTTP authority and SNI, and verify
  `resolution.tls_public_key`.
- For `EndpointTarget::Icann { hostname, address_hints }`, resolve the hostname
  through DNS. While waiting for DNS, a client can try a signed hint from this
  endpoint's HTTPS record. Use the hostname for SNI and Web PKI verification
  even when connecting to a hinted address.

For example, suppose key `K1` publishes `HTTPS 1 edge.K2 port=8443` at its
apex. The resolver reads A/AAAA at exactly `edge.K2` in the packet signed
by `K2`. It returns those addresses and any hints signed by `K1`, with port
8443 and the raw TLS key of `K1`. HTTPS records in `K2`'s packet have no
effect on this route. The address packet must be present and fresh for a
direct lookup, and its expiry limits reuse. An ICANN-only lookup skips it.

Requests default to `EndpointFilter::All`. A browser can request only hostname
routes with `request.with_endpoint_filter(EndpointFilter::IcannOnly)`. Use
`DirectOnly` for a client that requires raw-key TLS. All three follow the same
signed aliases. If no compatible endpoint matches the filter, resolution
returns `NoCompatibleEndpoint`.

A native client can use the combined list to try an advertised hostname after
a direct connection times out. A TLS identity failure is an authentication
error. The caller owns connection attempts and retry policy.

Pubky HTTPS aliases delegate route publication to the final packet owner.
An alias overrides ServiceMode records at the same name. The resolver rejects
loops, visits at most 32 names, and uses the first alias in signed packet
order. Check `resolution.expires_at` before using a candidate. The earliest
packet deadline limits the entire result, including after a failed attempt.
For example, if `K1 HTTPS 0 example.com.` is signed by `K1` and public DNS
answers `example.com. HTTPS 1 edge.example.net. port=8443`, connect to
`edge.example.net`'s addresses on port 8443 and verify `example.com`.
Selecting the Web PKI identity this way is a Pubky delegation convention.
The resolver ignores all service parameters on HTTPS AliasMode records,
including `mandatory=ech`. On HTTPS ServiceMode records, it ignores optional
Encrypted ClientHello (`ech`) configuration and skips records that require it.
Routing CNAMEs in signed packets are unsupported.

Run the mixed ServiceMode example from the repository root:

```sh
cargo run -p pkresolve --example resolve_pubky --offline
```

## Generic SVCB lookup

Use `resolve_service_bindings` with the exact SVCB record name, including any
prefix defined by the service protocol. Use `resolve_service_bindings_async`
with an asynchronous packet provider.

```rust
let qname = format!("_example.{key}").parse()?;
let result = pkresolve::resolve_service_bindings(&qname, &provider)?;
```

The resolver follows priority-zero SVCB aliases within Pubky namespaces.
Match the returned `ServiceBindingResolution` to decide what to do next.

- `Bindings` contains the final signed owner and its ServiceMode records in
  ascending priority order. For each binding in `bindings.iter()`, use
  `binding.effective_target()?` to find where to look up A/AAAA records.
  For `ServiceTarget::Pubky(name)`, use `name.matches_dns_name(&record.name)`
  to find address records in the key owner's packet and check their TTLs.
  `ServiceTarget::Dns(name)` identifies a public DNS query name. A target of
  `.` uses `bindings.owner()`, including its service labels.
  Read the original priority, target, and parameters with `binding.record()`.
  Match parameters using `pkresolve::dns::rdata::SVCParam` and apply your
  protocol's port, ALPN, mandatory-key, and authentication rules.
- `DnsAlias { target, expires_at }` delegates the lookup to public DNS. Query
  SVCB at the exact absolute name in `target`, including its service labels.
  For example, an alias to `_pubky.example.org.` calls for an SVCB query at
  `_pubky.example.org.`. The caller supplies the DNS resolver.

Both outcomes expire at the earliest deadline in the signed packet chain.
If you cache a subsequent DNS answer, also respect its own TTL. A fresh packet
with no SVCB records at the final name yields `Error::NoCompatibleEndpoint`.

Run the SVCB examples with locally signed packets to see priority ordering,
Pkarr and public DNS aliases, and the disabled and missing service cases.

```sh
cargo run -p pkresolve --example resolve_svcb --offline
```

## Status

Prototype. The bundle client deserializes each packet and explicitly verifies
its signature before deriving routes or caching any packets. Verification
authenticates the publication timestamp and DNS contents against the packet's
public key. It does not authenticate `last_seen`, which remains unsigned relay
observation metadata used to calculate freshness. A valid signature alone
does not prove freshness or prevent replay.

**Out-of-order bundle responses.** Two outstanding fetches can return
different signed packet versions for the same public key. If the bundle with
the older packet arrives last and resolves successfully, `accept_bundle()`
returns the older route and replaces the newer cached packet for that owner.
Subsequent `prepare()` calls can return that route until the packet expires
or a later bundle replaces it.

## Development

Run from the workspace root:

```sh
cargo test -p pkresolve
cargo test -p pkresolve --all-features
cargo clippy --workspace --all-targets --all-features -- -D warnings
cargo fmt --all --check
```

The [Chromium bridge](../bindings/chromium/README.md) keeps its CXX toolchain in
a separate Cargo workspace. The empty upstream server stub is not included;
HTTP serving belongs in `pkarr-relay`.

The crate keeps its own version. Releases publish `pkarr`, then `pkresolve`,
then `pkarr-relay`. Configure crates.io trusted publishing for `pkresolve`
before using the release workflow. In-workspace consumers should use a path
and version dependency, for example:

```toml
pkresolve = { path = "../pkresolve", version = "0.1" }
```

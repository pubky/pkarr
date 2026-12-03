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
errors without a bundle in your HTTP stack. Only successful resolution adds
packets to the cache. Packets retain their original `last_seen`.

See the [prototype limits](#status).

## Shared service protocol

Enable `service-protocol` to serialize and deserialize `ResolutionRequest` and
`service_protocol::ResolveBundle` with Serde. The `service-client` feature
enables it automatically; servers can enable it without the client cache.

`ResolutionRequest` uses the JSON fields `service`, `url_port`, and
`supported_alpn`. Deserialization validates the service, port, and ALPN
preferences and removes duplicate protocols while preserving preference order.
Invalid parameters, missing fields, and unknown fields are decoding errors.

`ResolveBundle` carries the schema version, base64 packet strings, and a
required `BundleResolution` summary. Create the summary with
`BundleResolution::from(resolution)`. It contains the service, URL port,
delegated TLS public key, and one priority-ordered list of endpoint candidates.
In bundle schema 2 each candidate has a `kind` of `direct_tls` or `icann`.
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
and carries the relay's diagnostic. For HTTP examples, see the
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

`Resolution.candidates` lists compatible HTTPS endpoints in ascending signed
priority across both target types. Equal priorities have equal preference.
Each candidate includes its connection port and compatible protocols.

- For `EndpointTarget::DirectTls(addresses)`, connect to a signed address or
  hint. Use the original service as HTTP authority and SNI, and verify
  `resolution.tls_public_key`.
- For `EndpointTarget::Icann { hostname, address_hints }`, resolve the hostname
  through DNS. While waiting for DNS, a client can try a signed hint from this
  endpoint's HTTPS record. Use the hostname for SNI and Web PKI verification
  even when connecting to a hinted address.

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
Public DNS AliasMode targets, CNAME routing, ECH, and HTTP/3 are unsupported.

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
  `ServiceTarget::Pubky(name)` identifies a name in a signed packet and
  `ServiceTarget::Dns(name)` identifies a DNS query name. A target of `.`
  uses the exact final record owner, including its service labels.
  Read the original priority, target, and parameters with `binding.record()`
  and apply your protocol's port, ALPN, mandatory-key, and authentication rules.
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

Known client cache limitations:

- Expired cached packets can still produce terminal errors, such as
  `NoCompatibleEndpoint` for an absent scoped service. Those errors do not
  trigger a fresh bundle fetch and can persist until the packet is replaced.
- Incoming packet versions are not compared with previously accepted versions.
  A delayed response can return older routes and overwrite newer cached packets.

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

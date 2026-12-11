# Resolve Pubky services through a relay

`POST /v1/resolve` returns a packet bundle for a Pubky service. The relay and
`ServiceClient` use the [pkresolve crate](../pkresolve/README.md) and its
`service_protocol::ResolveRequest` wire type. The relay resolves all compatible
endpoint types. The client applies its own endpoint filter when it replays the
signed packets. The response is a `ResolveBundle` on success or a
`ResolveErrorBundle` for failures that carry packets.

## Request

Send JSON with `Content-Type: application/json`. Replace `<key>` below with
the service owner's canonical z-base-32 public key:

```json
{
  "service": "app.<key>",
  "url_port": 443,
  "supported_alpn": ["h2", "http/1.1"]
}
```

- `service` is a DNS service name, such as `<key>`, `app.<key>`, or
  `_pubky.<key>`. These are distinct names. URLs and the `pubky` display prefix
  are not accepted. ASCII case and one trailing root dot are normalized.
- `url_port` is the original URL port, from 1 through 65535. For ports other
  than 443, PKResolve looks up `_<port>._https.<service>`.
- `supported_alpn` lists one or more of `h3`, `h2`, and `http/1.1` in client
  preference order. The relay rejects unknown protocols and removes duplicates.

All fields are required. Unknown fields are rejected. The request body limit
is 1,104 bytes, shared with ordinary relay requests.

## Response

A successful response has status `200`, content type `application/json`, and
`Cache-Control: no-store`:

```json
{
  "schema": 5,
  "packets": ["<base64-encoded native signed packet>"],
  "resolution": {
    "service": "app.<key>",
    "tls_public_key": "<final-routing-owner-key>",
    "url_port": 443,
    "candidates": {
      "https_records": [
        {
          "kind": "direct_tls",
          "target": ["203.0.113.10"],
          "port": 443,
          "priority": 1,
          "protocols": ["h2", "http/1.1"]
        },
        {
          "kind": "icann",
          "target": { "hostname": "homeserver.example" },
          "port": 443,
          "priority": 10,
          "protocols": ["http/1.1"]
        }
      ]
    },
    "valid_until_unix_ms": 1792584270000
  }
}
```

The bundle contains every owner packet obtained by the resolver, once per
key. Each string is standard base64 of `SignedPacket::serialize()`, including
its original `last_seen` timestamp. Packet order has no meaning. This is not
the raw payload returned by `GET /{key}`. Serving a cached packet does not
advance its observation time.

`resolution` is the relay's computed result, included for convenience. It
contains the original service and URL port, endpoint candidates, and
the absolute expiry as `valid_until_unix_ms` (Unix milliseconds, rounded down).
This timestamp uses the relay's wall clock, so interpreting it depends on
clock agreement. Network delay does not restart its lifetime. The process-local
`Resolution::expires_at` monotonic timestamp is not sent.

Use `ServiceClient::prepare` to construct the request and retain the returned
`BundleRequest`. For a JSON bundle, pass it and the response bytes to
`ServiceClient::accept_bundle`, including on a non-success HTTP status. The
client verifies every packet signature and replays the original request using
only the bundled packets. It derives its own routes and expiry. After a
successful replay, it caches the owner packets used for that request. The
host authenticates the TLS peer when it connects.

## Supported behavior

The endpoint delegates routing decisions to PKResolve's implementation:

- HTTPS ServiceMode routes using signed A/AAAA at the exact Pubky target,
  address hints from the routing record, or both.
- HTTP/1.1 and HTTP/2 over TCP, and HTTP/3 over QUIC when the client requests
  `h3` and the HTTPS record advertises it.
- Direct address fallback when the applicable HTTPS record is absent.

HTTPS AliasMode follows exact target names within Pubky namespaces. Every
packet used is included in the bundle, and the earliest packet expiry limits
the result. Within Pubky, aliases delegate TLS to the final routing owner,
reported as `tls_public_key`. Direct routes retain the original HTTP authority and SNI.
Loops and chains longer than 32 names are rejected. Multiple aliases select
the first in signed packet order so clients can reproduce the resolution.
The relay ignores all service parameters on an alias, including `mandatory=ech`.

Schema 5 adds a third form for `candidates`. For a signed
`K1 HTTPS 0 example.com.` record, the relay returns
`{"dns_alias":{"hostname":"example.com"}}` and omits `tls_public_key`.
The client replays the signed alias, then queries HTTPS at `example.com.`
in public DNS. It keeps `example.com` as the Web PKI identity even if
DNS selects another host or port. The bundle proves the delegation only.
A `DirectOnly` client rejects it. Schema-4 clients cannot read this result.

The `https_records` list
contains advertised endpoints in ascending signed priority. Equal priorities
retain signed packet order. The `address_fallback` form contains one direct
TLS route. For example, an A-only packet can produce this field:

```json
{
  "candidates": {
    "address_fallback": {
      "addresses": ["203.0.113.10"],
      "port": 443
    }
  }
}
```

For fallback, connect to a signed IP address on the original URL port.
Send only the original service hostname as TLS SNI and verify the peer
using the final routing owner's raw public key. Address fallback requires `h2` or
`http/1.1` in the request. An `h3`-only request returns `NoCompatibleEndpoint`.

Clients and relays must agree on the schema. Schema 4 requires
proof from every Pubky key consulted for ServiceMode target addresses. A
schema-3 relay could skip those targets and omit their packets from a
successful bundle. Schema-4 clients reject schema-3 bundles before replay.
Schema 2 used a bare candidate list and could only describe HTTPS records.

For entries in `https_records`:

- For `kind: "direct_tls"`, `target` is an array of IP addresses. Connect
  with the original service as SNI and verify the peer with `tls_public_key`.
- For `kind: "icann"`, `target.hostname` supplies the DNS hostname for the
  HTTPS origin and Web PKI verification. Optional `target.address_hints`
  lists signed IPv4 and IPv6 hints for this hostname.

The relay returns all compatible target kinds. On local replay, the client
applies its endpoint filter. The relay request body is the same for all filters.

On HTTPS ServiceMode records, the relay ignores optional Encrypted ClientHello
(`ech`) configuration and skips records that require it. Routing CNAMEs in
signed packets are unsupported. Separate TLS delegation records are ignored.

Lookups use the relay's existing LMDB cache and `CacheFirst` policy, including
its configured minimum and maximum TTLs. Cache misses and entries expired
under that policy trigger a DHT lookup. PKResolve independently checks signed
record TTLs: if the relay's minimum TTL keeps an entry cached beyond its signed
TTL, resolution returns `502` without forcing a refresh.
Each traversal retains the first packet version it reads for each key, so
shared-cache updates cannot change that traversal's proof. One async mutex
serializes packet lookups within a traversal, including cache and DHT access.
Repeated lookups reuse the retained result. Other requests proceed independently
and can observe newer versions in the shared cache.

The existing HTTP quota applies to every request. The user DHT quota applies
only when a lookup contacts the DHT. Resolution has a 30-second deadline after
body parsing, in addition to the existing 30-second request body deadline.
Each traversal may request up to 32 distinct owner keys, bounding lookup work
and bundle size. Failed lookups count toward this limit. Repeated lookups of
the same key return the same result without consuming another slot.
If a required address target contains a CNAME, lookup stops when the
resolver reads that packet, before requesting further address packets.

## Errors

If resolution fails after the relay obtains a packet, the response keeps the
HTTP error status and diagnostic headers. The body is JSON with
`Cache-Control: no-store`. For example, a relay that resolves an alias and
times out fetching its target returns HTTP 504 with this body.

```json
{
  "schema": 5,
  "packets": ["<base64-encoded signed alias packet>"],
  "error": { "status": 504, "message": "resolution timed out" }
}
```

An error bundle includes each packet obtained before the failure and uses
`error` in place of `resolution`. If replay reaches a signed record that
disables the service, the client returns its own `ServiceUnavailable` error.
If replay needs another packet, `IncompleteBundle` identifies its owner for
either bundle type. Its `relay` field contains the diagnostic for an error
bundle and is `None` for a success bundle. The signed alias establishes which
owner to look up next. Only the relay reports the timeout. The unsigned
`last_seen` observation and the client's clock also affect expiry checks.

An ICANN-only client can verify a hostname from an error bundle when the
relay failed to retrieve a separate direct target's address packet. A
successful local replay caches the packets used for that hostname. Failed
replay leaves the cache unchanged. If the relay obtains no packets, the
response uses the ordinary HTTP error body, which may be empty.

### HTTP status codes

- `400`: malformed JSON, invalid field types, missing or unknown fields,
  invalid service name or port, empty protocol list, or unsupported ALPN.
- `404`: no packet found. Invalid DHT packets also return the existing
  `pkarr-invalid-signed-packet-seq` diagnostic header when applicable.
- `413`: request body exceeds the limit.
- `415`: request does not have a JSON content type.
- `422`: resolution finds unsupported routing, a disabled service, no compatible
  endpoint, no usable addresses, or exceeds the 32-owner lookup limit.
- `429`: HTTP or user DHT quota exhausted.
- `502`: malformed or expired resolution evidence.
- `503`: DHT lookup unavailable.
- `504`: resolution deadline exceeded.
- `500`: an unexpected internal resolution failure.

No error proves nonexistence or authorizes weaker TLS authentication.

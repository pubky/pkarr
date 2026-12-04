//! Resolve a locally signed packet synchronously, without network I/O or an executor.
//!
//! For async packet sources, implement `AsyncPacketProvider` and call
//! `resolve_https_endpoints_async(&request, &provider).await` instead.

use std::{
    collections::HashMap,
    net::{IpAddr, SocketAddr},
    num::NonZeroU16,
    sync::Arc,
};

use pkarr::{dns::rdata::SVCB, dns::Name, Keypair, SignedPacket};
use pkresolve::{
    resolve_https_endpoints, EndpointCandidates, EndpointTarget, HttpProtocol, Resolution,
    ResolutionRequest,
};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let keypair = Keypair::random();
    let root_label = Name::new(".")?;
    let packet = SignedPacket::builder()
        .https(root_label.clone(), SVCB::new(1, root_label.clone()), 60)
        .https(
            root_label.clone(),
            SVCB::new(10, Name::new("homeserver.example")?),
            60,
        )
        .address(root_label, "203.0.113.10".parse()?, 60)
        .sign(&keypair)?;
    // A packet map implements the synchronous PacketProvider trait directly.
    let provider = HashMap::from([(keypair.public_key(), Arc::new(packet))]);
    let request =
        ResolutionRequest::new(keypair.to_z32().parse()?, 443, vec![HttpProtocol::Http11])?;
    let result = resolve_https_endpoints(&request, &provider)?;
    match &result.candidates {
        EndpointCandidates::AddressFallback(endpoint) => {
            print_direct(
                &result,
                "address fallback",
                &endpoint.addresses,
                endpoint.port,
            );
        }
        EndpointCandidates::HttpsRecords(endpoints) => {
            for candidate in endpoints {
                let label = format!("priority {}", candidate.priority);
                match &candidate.target {
                    EndpointTarget::DirectTls(addresses) => {
                        print_direct(&result, &label, addresses, candidate.port);
                    }
                    EndpointTarget::Icann { hostname, .. } => {
                        println!("{label}: https://{hostname}:{}", candidate.port);
                    }
                }
            }
        }
    }
    Ok(())
}

fn print_direct(result: &Resolution, label: &str, addresses: &[IpAddr], port: NonZeroU16) {
    for &address in addresses {
        let socket = SocketAddr::new(address, port.get());
        println!(
            "{label}: {socket} (SNI {}, raw TLS key {})",
            result.service, result.tls_public_key
        );
    }
}

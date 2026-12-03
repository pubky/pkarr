//! Resolve generic SVCB records from two locally signed Pkarr packets.
//! The example uses an illustrative service prefix, `_demo`.

use std::{
    collections::HashMap,
    error::Error,
    net::{IpAddr, SocketAddr},
    sync::Arc,
};

use pkarr::Keypair;
use pkresolve::{
    dns::{
        rdata::{RData, SVCParam, SVCB},
        Name,
    },
    resolve_service_bindings, Error as ResolveError, PublicKey, ServiceBinding,
    ServiceBindingResolution, ServiceTarget, SignedPacket,
};

fn main() -> Result<(), Box<dyn Error>> {
    let operator = Keypair::random();
    let publisher = Keypair::random();
    let operator_key = operator.to_z32();
    let service = format!("_demo.{operator_key}");

    // ServiceMode advertises the targets. Publish the fallback first to show
    // that resolution returns them in priority order.
    let service_packet = SignedPacket::builder()
        .svcb(
            Name::new("_demo")?,
            SVCB::new(10, Name::new("backup.example.org")?).with_param(SVCParam::Port(8443)),
            300,
        )
        .svcb(
            Name::new("_demo")?,
            SVCB::new(1, Name::new(&operator_key)?).with_param(SVCParam::Port(6287)),
            300,
        )
        // The preferred binding names the bare operator key as its target.
        .address(Name::new(".")?, "203.0.113.10".parse()?, 300)
        // A ServiceMode target of "." uses the full record owner, _demo.<operator>.
        .svcb(
            Name::new("_demo")?,
            SVCB::new(5, Name::new(".")?).with_param(SVCParam::Port(6287)),
            300,
        )
        .address(Name::new("_Demo")?, "203.0.113.20".parse()?, 300)
        .sign(&operator)?;

    // AliasMode can direct the next query to Pkarr or DNS. The root target
    // marks the service as unavailable.
    let publisher_packet = SignedPacket::builder()
        .svcb(Name::new("_demo")?, SVCB::new(0, Name::new(&service)?), 60)
        .svcb(
            Name::new("_demo.dns")?,
            SVCB::new(0, Name::new("_demo.example.org")?),
            60,
        )
        .svcb(
            Name::new("_demo.disabled")?,
            SVCB::new(0, Name::new(".")?),
            60,
        )
        .sign(&publisher)?;

    let packets = HashMap::from([
        (operator.public_key(), Arc::new(service_packet)),
        (publisher.public_key(), Arc::new(publisher_packet)),
    ]);
    let publisher_key = publisher.to_z32();
    for (case, scope, key) in [
        ("ServiceMode", "_demo", &operator_key),
        ("Alias to another Pkarr owner", "_demo", &publisher_key),
        ("Alias to public DNS", "_demo.dns", &publisher_key),
        ("Disabled service", "_demo.disabled", &publisher_key),
        ("No SVCB at this name", "_demo.absent", &publisher_key),
    ] {
        let qname = format!("{scope}.{key}").parse()?;
        println!("{case} — {qname}");
        match resolve_service_bindings(&qname, &packets) {
            Ok(ServiceBindingResolution::Bindings(result)) => {
                println!("  Signed bindings at {}", result.owner());
                for binding in result.iter() {
                    print_endpoint(binding, &packets)?;
                }
            }
            Ok(ServiceBindingResolution::DnsAlias { target, .. }) => {
                println!("  Continue in public DNS with an SVCB query for {target}.");
            }
            Err(ResolveError::ServiceUnavailable) => {
                println!("  The signed alias disables the service.")
            }
            Err(ResolveError::NoCompatibleEndpoint) => {
                println!("  The packet has no SVCB records at {qname}.")
            }
            Err(error) => return Err(error.into()),
        }
    }
    Ok(())
}

fn print_endpoint(
    binding: ServiceBinding<'_>,
    packets: &HashMap<PublicKey, Arc<SignedPacket>>,
) -> Result<(), Box<dyn Error>> {
    // Every endpoint here advertises an explicit port (SvcParamKey 3).
    let record = binding.record();
    let Some(SVCParam::Port(port)) = record.get_param(3) else {
        return Err("expected an explicit port in the example binding".into());
    };
    println!(
        "  priority={} target={}. port={port}",
        record.priority, record.target
    );
    let name = match binding.effective_target()? {
        ServiceTarget::Pubky(name) => name,
        ServiceTarget::Dns(name) => {
            println!("    Resolve {name}. with public DNS and use port {port}.");
            return Ok(());
        }
    };

    let packet = packets
        .get(name.public_key())
        .ok_or("missing target packet")?;
    for record in packet.all_resource_records() {
        if !name.matches_dns_name(&record.name) || record.ttl <= packet.elapsed() {
            continue;
        }
        let ip = match &record.rdata {
            RData::A(a) => IpAddr::V4(a.address.into()),
            RData::AAAA(aaaa) => IpAddr::V6(aaaa.address.into()),
            _ => continue,
        };
        println!("    Socket address {}", SocketAddr::new(ip, *port));
    }
    Ok(())
}

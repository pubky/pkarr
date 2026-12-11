//! Verified packets available to replay one relay response.

use std::{cell::Cell, collections::HashMap, convert::Infallible, sync::Arc};

use base64::{engine::general_purpose::STANDARD, Engine};

use super::Error;
use crate::{PacketProvider, PublicKey, SignedPacket};

/// Tracks which verified packets the resolver reads during this replay.
#[derive(Clone)]
pub(super) struct BundlePackets(HashMap<PublicKey, BundlePacket>);

#[derive(Clone)]
struct BundlePacket {
    packet: Arc<SignedPacket>,
    used: Cell<bool>,
}

impl BundlePackets {
    pub(super) fn verify(encoded_packets: Vec<String>) -> Result<Self, Error> {
        let mut packets = HashMap::with_capacity(encoded_packets.len());
        for encoded in encoded_packets {
            let bytes = STANDARD.decode(encoded)?;
            let packet = SignedPacket::deserialize(&bytes)?;
            packet.verify_signature()?;
            let key = packet.public_key();
            let entry = BundlePacket {
                packet: Arc::new(packet),
                used: Cell::new(false),
            };
            if packets.insert(key.clone(), entry).is_some() {
                return Err(Error::DuplicatePacket(key.to_string()));
            }
        }
        Ok(Self(packets))
    }

    pub(super) fn into_used(self) -> impl Iterator<Item = (PublicKey, Arc<SignedPacket>)> {
        self.0
            .into_iter()
            .filter_map(|(key, entry)| entry.used.get().then_some((key, entry.packet)))
    }
}

impl PacketProvider for BundlePackets {
    type Error = Infallible;

    fn get_packet(&self, key: &PublicKey) -> Result<Option<Arc<SignedPacket>>, Infallible> {
        Ok(self.0.get(key).map(|entry| {
            entry.used.set(true);
            Arc::clone(&entry.packet)
        }))
    }
}

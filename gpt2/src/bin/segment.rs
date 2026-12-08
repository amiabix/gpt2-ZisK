//! The guest: the program ZisK runs and proves. Each proof covers one segment of a request.
//!
//! It reads five inputs (the model file, the prompt, the reply, the positions to run and the
//! key/value cache so far), runs GPT-2 over those positions while checking that every reply token
//! is the model's own top pick, and makes public just enough to chain the proofs together:
//!
//! - which request: the SHA-256 of (model fingerprint, prompt, reply)
//! - which positions: `start` and `end`
//! - the fingerprint of the cache it started from, and of the cache it hands on
//!
//! Hashing the model inside the proof is what ties it to these exact weights: swap a single byte
//! and the request fingerprint changes.
#![cfg_attr(target_os = "zkvm", no_main)]
#[cfg(target_os = "zkvm")]
ziskos::entrypoint!(main);

#[cfg(target_os = "zkvm")]
fn main() {
    use ziskos::{io, zisklib::sha256};
    // Token IDs arrive as little-endian u32s
    fn ids(bytes: &[u8]) -> Vec<u32> {
        assert_eq!(bytes.len() % 4, 0);
        bytes
            .chunks_exact(4)
            .map(|b| u32::from_le_bytes(b.try_into().unwrap()))
            .collect()
    }
    let blob = io::read_slice();
    let prompt = ids(&io::read_slice());
    let reply = ids(&io::read_slice());
    let [start, end]: [u32; 2] = ids(&io::read_slice()).try_into().unwrap();
    let cache = io::read_slice();
    let model = gpt2::Model::read(&blob);
    // Panics (so no proof exists) if the model would pick a different token anywhere in here
    let next = model.segment(&prompt, &reply, start as usize, end as usize, &cache);
    let request = sha256(&gpt2::claim(&sha256(&blob), &prompt, &reply));
    io::commit_slice(&gpt2::segment_public(
        request,
        start,
        end,
        sha256(&cache),
        sha256(&next),
    ));
}

#[cfg(not(target_os = "zkvm"))]
fn main() {
    panic!("This is the guest: build it with `cargo-zisk build --release --bin segment`")
}

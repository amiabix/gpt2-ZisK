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
    // Panics (so no proof exists) if the model would pick a different token anywhere in here.
    // The outgoing cache is hashed piece by piece as it's handed over, never copied whole.
    let mut next = Sha256Stream::new();
    model.segment(
        &prompt,
        &reply,
        start as usize,
        end as usize,
        &cache,
        &mut |b| next.update(b),
    );
    let request = sha256(&gpt2::claim(&sha256(&blob), &prompt, &reply));
    io::commit_slice(&gpt2::segment_public(
        request,
        start,
        end,
        sha256(&cache),
        next.finish(),
    ));
}

/// SHA-256 fed in pieces, giving the same digest as `zisklib::sha256` over the joined bytes. It
/// uses ZisK's SHA-256 precompile one 64-byte block at a time, keeping a partial block between
/// pieces.
#[cfg(target_os = "zkvm")]
struct Sha256Stream {
    state: [u32; 8],
    block: Block,
    used: usize,
    len: u64,
}

/// The precompile reads blocks as 8-byte words, so the partial block is kept 8-byte aligned.
#[cfg(target_os = "zkvm")]
#[repr(C, align(8))]
struct Block([u8; 64]);

#[cfg(target_os = "zkvm")]
impl Sha256Stream {
    fn new() -> Self {
        // SHA-256's standard starting state
        let state = [
            0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0x510e527f, 0x9b05688c, 0x1f83d9ab,
            0x5be0cd19,
        ];
        Self {
            state,
            block: Block([0; 64]),
            used: 0,
            len: 0,
        }
    }

    fn compress(state: &mut [u32; 8], blocks: *const u8, count: usize) {
        // SAFETY: `blocks` points to `count` whole 64-byte blocks, 8-byte aligned
        unsafe { ziskos::zisklib::sha256f_compress_c(state.as_mut_ptr(), blocks, count) }
    }

    fn update(&mut self, mut data: &[u8]) {
        self.len += data.len() as u64;
        // Top up a partial block first
        if self.used > 0 {
            let take = (64 - self.used).min(data.len());
            self.block.0[self.used..self.used + take].copy_from_slice(&data[..take]);
            self.used += take;
            data = &data[take..];
            if self.used < 64 {
                return;
            }
            Self::compress(&mut self.state, self.block.0.as_ptr(), 1);
            self.used = 0;
        }
        // Whole blocks straight from the input when it's aligned, else through the block buffer
        let whole = data.len() / 64 * 64;
        if data.as_ptr().addr() % 8 == 0 {
            Self::compress(&mut self.state, data.as_ptr(), whole / 64);
        } else {
            for chunk in data[..whole].chunks_exact(64) {
                self.block.0.copy_from_slice(chunk);
                Self::compress(&mut self.state, self.block.0.as_ptr(), 1);
            }
        }
        let rest = &data[whole..];
        self.block.0[..rest.len()].copy_from_slice(rest);
        self.used = rest.len();
    }

    /// Standard padding: a 1 bit, zeros, then the message length in bits.
    fn finish(mut self) -> [u8; 32] {
        let bits = self.len * 8;
        self.block.0[self.used] = 0x80;
        self.block.0[self.used + 1..].fill(0);
        if self.used + 1 > 56 {
            Self::compress(&mut self.state, self.block.0.as_ptr(), 1);
            self.block.0.fill(0);
        }
        self.block.0[56..].copy_from_slice(&bits.to_be_bytes());
        Self::compress(&mut self.state, self.block.0.as_ptr(), 1);
        let mut out = [0u8; 32];
        for (o, word) in out.chunks_exact_mut(4).zip(self.state) {
            o.copy_from_slice(&word.to_be_bytes());
        }
        out
    }
}

#[cfg(not(target_os = "zkvm"))]
fn main() {
    panic!("This is the guest: build it with `cargo-zisk build --release --bin segment`")
}

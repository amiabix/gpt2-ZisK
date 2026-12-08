//! Checks the proofs for a GPT-2 request. You don't need the model, a GPU or anything secret:
//! just the prompt, the reply and the proof files.
//!
//!     verify digest MODEL_SHA256 PROMPT.json REPLY.json            # the request fingerprint
//!     verify check-segment EXPECTED.public PROOF                    # one proof, against its outputs
//!     verify request MODEL_SHA256 PROMPT.json REPLY.json PROOF...   # a whole request, in order
//!
//! A request's proofs can be the segment proofs in order, or one proof that folds them all
//! (ZisK's recurser, `gpt2/aggregations/segments.toml`). A fold carries the same outputs as a
//! segment, for the whole range it covers, so both are checked the same way.
//!
//! MODEL_SHA256 is the commitment to the weights: the SHA-256 of the model file, in hex. It comes
//! from the caller, who decides which model they trust (for the pinned GPT-2 it's in
//! `gpt2/model.digest`). Two keys are baked in from `keys/`: the final key of the ZisK setup with
//! dot_f32, and the program key of our guest; and the key of the recurser that folds our
//! segments. A proof made with any other setup, program or recurser is rejected.
use gpt2::{VOCAB, claim};
use sha2::{Digest, Sha256};
use std::{env, fs};

type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;

const FINAL_KEY: &str = include_str!("../../keys/final-key.json");
const PROGRAM_KEY: &str = include_str!("../../keys/program-key.json");
const RECURSER_KEY: &str = include_str!("../../keys/recurser-key.json");

fn tokens(path: &str) -> Result<Vec<u32>> {
    let ids: Vec<u32> = serde_json::from_slice(&fs::read(path)?)?;
    if ids.len() != 512 || ids.iter().any(|&id| id as usize >= VOCAB) {
        return Err("expected 512 valid token IDs".into());
    }
    Ok(ids)
}

/// The request fingerprint: SHA-256 of the model fingerprint, the prompt and the reply.
fn request_digest(model_sha256: &str, prompt: &[u32], reply: &[u32]) -> Result<[u8; 32]> {
    let hex = model_sha256.trim();
    if hex.len() != 64 || !hex.bytes().all(|b| b.is_ascii_hexdigit()) {
        return Err("the model commitment must be a SHA-256 in hex (64 characters)".into());
    }
    let mut model = [0u8; 32];
    for (i, byte) in model.iter_mut().enumerate() {
        *byte = u8::from_str_radix(&hex[2 * i..2 * i + 2], 16)?;
    }
    Ok(Sha256::digest(claim(&model, prompt, reply)).into())
}

/// Checks one proof file, a segment or a fold of segments, and returns the 256 bytes of public
/// output it proves.
fn check_proof(path: &str) -> Result<Vec<u8>> {
    let setup: [u64; 4] = serde_json::from_str(FINAL_KEY)?;
    let program: [u64; 4] = serde_json::from_str(PROGRAM_KEY)?;
    let recurser: [u64; 4] = serde_json::from_str(RECURSER_KEY)?;
    let saved = zisk_verifier::decode_saved(&fs::read(path)?)
        .map_err(|e| format!("invalid proof file: {e:?}"))?;
    if saved.proof.hash != "blake3" || saved.proof.compressed {
        return Err("this proof wasn't made with the dot_f32 setup in keys/".into());
    }
    // A segment verifies under the setup's key and names our guest; a fold verifies under the
    // recurser's key and names that same key as its domain, so every proof folded into it, at
    // any depth, came from this recurser and, at the leaves, from our guest.
    let (key, identity, aggregate) = if saved.claimed_vadcop_vk == setup {
        (setup, program, false)
    } else if saved.claimed_vadcop_vk == recurser {
        (recurser, recurser, true)
    } else {
        return Err("this proof wasn't made with the dot_f32 setup or our recurser".into());
    };
    let verified = zisk_verifier::verify(&saved.proof, &key)?;
    if verified.is_aggregate != Some(aggregate) || verified.program_vk != identity {
        return Err("this proof is for a different program".into());
    }
    // A fold's outputs are field elements; ours are copied u32 slots, so each must fit
    let outputs = verified.outputs.iter().map(|&w| u32::try_from(w));
    let outputs: Vec<u32> = outputs.collect::<std::result::Result<_, _>>()?;
    Ok(outputs.iter().flat_map(|w| w.to_le_bytes()).collect())
}

/// Walks the segment proofs of one request in order. Each must start where the last one ended,
/// from the cache it handed on, and the last must end at the final position.
struct Chain {
    position: u32,
    cache: [u8; 32],
}

impl Chain {
    fn new() -> Self {
        // The first segment starts at position 0 from an empty cache
        Self {
            position: 0,
            cache: Sha256::digest([]).into(),
        }
    }

    /// Public output layout: request (32 bytes), start, end, incoming cache, outgoing cache, then
    /// zeros up to 256 bytes.
    fn append(&mut self, bytes: &[u8], digest: &[u8; 32], limit: u32) -> Result<()> {
        if bytes.len() != 256 || bytes[..32] != digest[..] || bytes[104..].iter().any(|&b| b != 0) {
            return Err("proof is for another request, or its outputs are malformed".into());
        }
        let start = u32::from_le_bytes(bytes[32..36].try_into()?);
        let end = u32::from_le_bytes(bytes[36..40].try_into()?);
        if start != self.position || end <= start || end > limit || bytes[40..72] != self.cache {
            return Err("segment doesn't continue where the previous one ended".into());
        }
        self.cache.copy_from_slice(&bytes[72..104]);
        self.position = end;
        Ok(())
    }

    fn finish(self, limit: u32) -> Result<()> {
        if self.position != limit {
            return Err("some positions have no proof".into());
        }
        Ok(())
    }
}

fn main() -> Result<()> {
    let args: Vec<String> = env::args().skip(1).collect();
    match args.as_slice() {
        [op, model, prompt, reply] if op == "digest" => {
            for byte in request_digest(model, &tokens(prompt)?, &tokens(reply)?)? {
                print!("{byte:02x}");
            }
            println!();
        }
        [op, expected, proof] if op == "check-segment" => {
            if check_proof(proof)? != fs::read(expected)? {
                return Err("the proof's outputs differ from the expected ones".into());
            }
        }
        [op, model, prompt, reply, proofs @ ..] if op == "request" && !proofs.is_empty() => {
            let (prompt, reply) = (tokens(prompt)?, tokens(reply)?);
            let digest = request_digest(model, &prompt, &reply)?;
            // The model runs on every token but the last, so positions 0..1023
            let end = u32::try_from(prompt.len() + reply.len() - 1)?;
            let mut chain = Chain::new();
            for proof in proofs {
                chain.append(&check_proof(proof)?, &digest, end)?;
            }
            chain.finish(end)?;
            println!(
                "verified: {} segment proofs cover positions 0..{end}",
                proofs.len()
            );
        }
        _ => {
            return Err("usage: verify digest MODEL_SHA256 PROMPT REPLY \
                        | check-segment EXPECTED.public PROOF \
                        | request MODEL_SHA256 PROMPT REPLY PROOF..."
                .into());
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn segments_must_link_cover_everything_and_match_the_request() {
        let digest = [42; 32];
        let mut chain = Chain::new();
        let mut out = [0u8; 256];
        out[..32].copy_from_slice(&digest);
        out[36..40].copy_from_slice(&1u32.to_le_bytes());
        out[40..72].copy_from_slice(&chain.cache);
        out[72..104].fill(7);
        assert!(chain.append(&out, &[41; 32], 2).is_err()); // another request
        assert!(chain.append(&out, &digest, 0).is_err()); // past the end
        out[255] = 1;
        assert!(chain.append(&out, &digest, 2).is_err()); // junk after the outputs
        out[255] = 0;
        chain.append(&out, &digest, 2).unwrap();
        assert!(chain.append(&out, &digest, 2).is_err()); // same segment twice
        out[32..36].copy_from_slice(&1u32.to_le_bytes());
        out[36..40].copy_from_slice(&2u32.to_le_bytes());
        assert!(chain.append(&out, &digest, 2).is_err()); // wrong incoming cache
        out[40..72].fill(7);
        chain.append(&out, &digest, 2).unwrap();
        chain.finish(2).unwrap();
        assert!(Chain::new().finish(2).is_err()); // nothing proven
    }

    #[test]
    fn the_digest_binds_model_prompt_and_reply() {
        let model = include_str!("../../gpt2/model.digest");
        let other = "00".repeat(32);
        let a = request_digest(model, &[1, 2], &[3]).unwrap();
        assert_ne!(a, request_digest(&other, &[1, 2], &[3]).unwrap());
        assert_ne!(a, request_digest(model, &[1], &[2, 3]).unwrap());
        assert_ne!(a, request_digest(model, &[1, 2], &[4]).unwrap());
        assert!(request_digest("not hex", &[1], &[2]).is_err());
    }
}

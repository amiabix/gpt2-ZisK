//! Computes, natively, what a segment proof should output (256 bytes) for a guest input file.
//! Handy for checking the guest: run it in ZisK's emulator and compare the two.
//!
//!     check-segment JOB.stdin OUT
#[cfg(not(target_os = "zkvm"))]
fn main() {
    use sha2::{Digest, Sha256};
    let path = std::env::args().nth(1).expect("check-segment JOB.stdin");
    let bytes = std::fs::read(path).unwrap();
    let mut records = vec![];
    let mut at = 0;
    while at < bytes.len() {
        let n = u64::from_le_bytes(bytes[at..at + 8].try_into().unwrap()) as usize;
        records.push(&bytes[at + 8..at + 8 + n]);
        at += 8 + n.next_multiple_of(8);
    }
    let ids = |b: &[u8]| {
        b.chunks_exact(4)
            .map(|c| u32::from_le_bytes(c.try_into().unwrap()))
            .collect::<Vec<_>>()
    };
    let [blob, prompt, reply, range, cache] = records[..] else {
        panic!("expected 5 records")
    };
    let (prompt, reply, range) = (ids(prompt), ids(reply), ids(range));
    let sha = |b: &[u8]| -> [u8; 32] { Sha256::digest(b).into() };
    // The model and the cache are read in place, so both need to sit 8-byte aligned
    fn aligned(bytes: &[u8]) -> Vec<u64> {
        bytes
            .chunks(8)
            .map(|c| {
                let mut w = [0u8; 8];
                w[..c.len()].copy_from_slice(c);
                u64::from_le_bytes(w)
            })
            .collect()
    }
    let view = |words: &[u64], len: usize| -> &[u8] {
        let all =
            unsafe { std::slice::from_raw_parts(words.as_ptr().cast::<u8>(), words.len() * 8) };
        &all[..len]
    };
    let (blob_words, cache_words) = (aligned(blob), aligned(cache));
    let (blob, cache) = (
        view(&blob_words, blob.len()),
        view(&cache_words, cache.len()),
    );
    let model = gpt2::Model::read(blob);
    let mut next = Sha256::new();
    let (start, end) = (range[0] as usize, range[1] as usize);
    model.segment(&prompt, &reply, start, end, cache, &mut |b| next.update(b));
    let request = sha(&gpt2::claim(&sha(blob), &prompt, &reply));
    let mut public = gpt2::segment_public(
        request,
        range[0],
        range[1],
        sha(cache),
        next.finalize().into(),
    );
    public.resize(256, 0);
    std::fs::write(std::env::args().nth(2).expect("output path"), public).unwrap();
}
#[cfg(target_os = "zkvm")]
fn main() {}

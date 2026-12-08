//! Writes the guest's input file. ZisK hands the guest a list of byte strings; each one here is an
//! 8-byte length, the bytes, then zeros up to a multiple of 8.
use std::io::{self, Write};

fn record(w: &mut impl Write, data: &[u8]) -> io::Result<()> {
    w.write_all(&(data.len() as u64).to_le_bytes())?;
    w.write_all(data)?;
    w.write_all(&[0; 7][..(8 - data.len() % 8) % 8])
}

fn tokens(w: &mut impl Write, ids: &[u32]) -> io::Result<()> {
    record(
        w,
        &ids.iter()
            .flat_map(|id| id.to_le_bytes())
            .collect::<Vec<_>>(),
    )
}

pub fn request(w: &mut impl Write, model: &[u8], prompt: &[u32], reply: &[u32]) -> io::Result<()> {
    record(w, model)?;
    tokens(w, prompt)?;
    tokens(w, reply)?;
    w.flush()
}

pub fn segment(w: &mut impl Write, start: u32, end: u32, cache: &[u8]) -> io::Result<()> {
    tokens(w, &[start, end])?;
    record(w, cache)?;
    w.flush()
}

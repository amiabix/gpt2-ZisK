//! The fidelity run: replies to the benchmark prompts, computed natively with exactly the
//! arithmetic the proofs check (the same `gpt2::dot`).
//!
//!     bench model.fp32 prompts.jsonl                  > replies.jsonl   # greedy replies
//!     bench model.fp32 prompts.jsonl reference.jsonl  > forced.jsonl    # teacher-forced
//!
//! One request at a time; each output line is a reply of 512 token IDs.
use gpt2::{Model, VOCAB};
use sha2::{Digest, Sha256};
use std::{
    env, fs,
    io::{self, Write},
    time::Instant,
};

type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;

fn rows(path: &str) -> Result<Vec<Vec<u32>>> {
    let rows = fs::read_to_string(path)?
        .lines()
        .map(serde_json::from_str)
        .collect::<std::result::Result<Vec<Vec<u32>>, _>>()?;
    if rows.is_empty()
        || rows
            .iter()
            .any(|r| r.len() != 512 || r.iter().any(|&id| id as usize >= VOCAB))
    {
        return Err("expected JSONL with 512 GPT-2 token IDs per row".into());
    }
    Ok(rows)
}

fn main() -> Result<()> {
    let args: Vec<_> = env::args().skip(1).collect();
    if !(args.len() == 2 || args.len() == 3) {
        return Err("bench MODEL.fp32 PROMPTS.jsonl [TEACHER_FORCED_REFERENCE.jsonl]".into());
    }
    let blob = fs::read(&args[0])?;
    if format!("{:x}", Sha256::digest(&blob)) != include_str!("../../model.digest").trim() {
        return Err("this isn't the pinned model file (see model.digest)".into());
    }
    let prompts = rows(&args[1])?;
    let refs = args.get(2).map(|path| rows(path)).transpose()?;
    if refs.as_ref().is_some_and(|r| r.len() != prompts.len()) {
        return Err("reference count differs from prompt count".into());
    }
    let model = Model::read(&blob);
    let mut out = io::stdout().lock();
    for (i, prompt) in prompts.iter().enumerate() {
        let start = Instant::now();
        let reply = model.predict(prompt, 512, refs.as_ref().map(|r| r[i].as_slice()));
        serde_json::to_writer(&mut out, &reply)?;
        writeln!(out)?;
        out.flush()?;
        eprintln!(
            "request {} of {} done in {:.0} s",
            i + 1,
            prompts.len(),
            start.elapsed().as_secs_f64()
        );
    }
    Ok(())
}

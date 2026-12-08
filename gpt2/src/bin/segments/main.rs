//! The orchestrator: runs one request natively, then proves it in segments, spread over as many
//! workers (GPUs or machines) as you like.
//!
//!     segments prepare MODEL PROMPT.json RUN PREFILL_WIDTH DECODE_WIDTH
//!         Runs the whole request natively and saves the reply and the full key/value history
//!         to RUN. The widths are positions per segment, for the prompt part and the reply part.
//!
//!     segments worker MODEL RUN INDEX WORKERS PROVER VERIFIER
//!         Worker INDEX of WORKERS takes every WORKERS-th segment, builds its input from the
//!         saved history, proves it with PROVER (scripts/prove-segment.sh) and keeps the proof only
//!         if VERIFIER (`verify check-segment`) accepts it. Safe to stop and restart: finished,
//!         checked proofs are kept.
use gpt2::{LAYERS, Model, VOCAB, WIDTH};
use sha2::{Digest, Sha256};
use std::{
    env, fs,
    io::{BufWriter, Seek, SeekFrom},
    os::{fd::AsRawFd, unix::process::CommandExt},
    path::{Path, PathBuf},
    process::Command,
};

type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;
const PIN: &str = include_str!("../../../model.digest");
const USAGE: &str = "segments prepare MODEL PROMPT.json RUN PREFILL_WIDTH DECODE_WIDTH | segments worker MODEL RUN INDEX WORKERS PROVER_WRAPPER VERIFIER";
const TOKENS: usize = 512;
const POSITIONS: usize = 2 * TOKENS - 1;

fn ids(path: &Path) -> Result<Vec<u32>> {
    let ids: Vec<u32> = serde_json::from_slice(&fs::read(path)?)?;
    if ids.len() != TOKENS || ids.iter().any(|&id| id as usize >= VOCAB) {
        return Err("expected 512 GPT-2 token IDs".into());
    }
    Ok(ids)
}

fn ranges(prefill: usize, decode: usize) -> Result<Vec<(usize, usize)>> {
    if !(1..=POSITIONS).contains(&prefill) || !(1..=POSITIONS).contains(&decode) {
        return Err("segment widths must be between 1 and 1023".into());
    }
    let mut jobs = Vec::new();
    for (begin, limit, width) in [(0, TOKENS - 1, prefill), (TOKENS - 1, POSITIONS, decode)] {
        for start in (begin..limit).step_by(width) {
            jobs.push((start, (start + width).min(limit)));
        }
    }
    Ok(jobs)
}

fn prefix(history: &[u8], positions: usize) -> Vec<u8> {
    let mut bytes = Vec::with_capacity(positions * WIDTH * LAYERS * 8);
    for lane in history.chunks_exact(POSITIONS * WIDTH * 4) {
        bytes.extend(&lane[..positions * WIDTH * 4]);
    }
    bytes
}

fn prepare(model: &[u8], prompt: &[u32], run: &Path, widths: [usize; 2]) -> Result<()> {
    ranges(widths[0], widths[1])?;
    if run.try_exists()? {
        return Err("run directory already exists".into());
    }
    let mut name = run
        .file_name()
        .ok_or("expected a run directory name")?
        .to_os_string();
    name.push(format!(".preparing-{}", std::process::id()));
    let staging = run.with_file_name(name);
    fs::create_dir(&staging)?;
    // Rename the complete directory so a cancelled preparation can be retried.
    let result = (|| -> Result<()> {
        let (reply, history) = Model::read(model).generate_with_cache(prompt, TOKENS);
        fs::write(staging.join("prompt.json"), serde_json::to_vec(prompt)?)?;
        fs::write(staging.join("reply.json"), serde_json::to_vec(&reply)?)?;
        fs::write(staging.join("history.bin"), &history)?;
        let plan = (widths, format!("{:x}", Sha256::digest(&history)));
        fs::write(staging.join("plan.json"), serde_json::to_vec(&plan)?)?;
        fs::rename(&staging, run)?;
        Ok(())
    })();
    if result.is_err() {
        fs::remove_dir_all(&staging)?;
    }
    result
}

// A worker's input file: the model, prompt and reply, written once, then each segment's cache
// appended after `offset` and swapped as the worker moves on. Locked so two workers can't share it.
struct JobInput {
    path: PathBuf,
    file: fs::File,
    offset: u64,
    lock: fs::File,
}

impl JobInput {
    fn new(path: PathBuf, model: &[u8], prompt: &[u32], reply: &[u32]) -> Result<Self> {
        let lock = fs::OpenOptions::new()
            .write(true)
            .create(true)
            .truncate(false)
            .open(path.with_extension("lock"))?;
        lock.try_lock()?;
        let mut file = fs::File::create(&path)?;
        gpt2::segment_io::request(&mut file, model, prompt, reply)?;
        let offset = file.stream_position()?;
        Ok(Self {
            path,
            file,
            offset,
            lock,
        })
    }

    fn write(&mut self, start: usize, end: usize, cache: &[u8]) -> Result<()> {
        self.file.seek(SeekFrom::Start(self.offset))?;
        gpt2::segment_io::segment(
            &mut BufWriter::new(&mut self.file),
            start as u32,
            end as u32,
            cache,
        )?;
        let len = self.file.stream_position()?;
        self.file.set_len(len)?;
        Ok(())
    }
}

impl Drop for JobInput {
    fn drop(&mut self) {
        let _ = fs::remove_file(&self.path);
    }
}

fn run_prover(
    prover: &str,
    input: &JobInput,
    output: &Path,
    segment_lock: &fs::File,
) -> Result<()> {
    let fds = [input.lock.as_raw_fd(), segment_lock.as_raw_fd()];
    let mut cmd = Command::new(prover);
    cmd.arg(&input.path).arg(output);
    // The prover inherits both lock files, so the locks stay held while it runs, even if this
    // worker dies. SAFETY: the child only clears close-on-exec on two open descriptors.
    unsafe {
        cmd.pre_exec(move || {
            for fd in fds {
                if libc::fcntl(fd, libc::F_SETFD, 0) == -1 {
                    return Err(std::io::Error::last_os_error());
                }
            }
            Ok(())
        });
    }
    if !cmd.status()?.success() {
        return Err(format!("prover failed for {}", output.display()).into());
    }
    Ok(())
}

fn publish(partial: &Path, proof: &Path, dir: &Path) -> Result<()> {
    fs::File::open(partial)?.sync_all()?;
    fs::rename(partial, proof)?;
    fs::File::open(dir)?.sync_all()?;
    Ok(())
}

fn worker(
    model: &[u8],
    model_hash: [u8; 32],
    run: &Path,
    assignment: (usize, usize),
    prover: &str,
    verifier: &str,
) -> Result<()> {
    let (index, workers) = assignment;
    if index >= workers {
        return Err("expected zero-based worker index below worker count".into());
    }
    let (widths, history_hash): ([usize; 2], String) =
        serde_json::from_slice(&fs::read(run.join("plan.json"))?)?;
    let jobs = ranges(widths[0], widths[1])?;
    let prompt = ids(&run.join("prompt.json"))?;
    let reply = ids(&run.join("reply.json"))?;
    let request: [u8; 32] = Sha256::digest(gpt2::claim(&model_hash, &prompt, &reply)).into();
    let history = fs::read(run.join("history.bin"))?;
    if history.len() != POSITIONS * WIDTH * LAYERS * 8
        || format!("{:x}", Sha256::digest(&history)) != history_hash
    {
        return Err("incomplete or incorrect request history".into());
    }
    let mut job = None;
    for &(start, end) in jobs.iter().skip(index).step_by(workers) {
        let dir = run.join(format!("segment-{start:04}"));
        fs::create_dir_all(&dir)?;
        let lock = fs::OpenOptions::new()
            .create(true)
            .truncate(false)
            .write(true)
            .open(dir.join("lock"))?;
        lock.lock()?;
        let cache = prefix(&history, start);
        let output = gpt2::segment_public(
            request,
            start as u32,
            end as u32,
            Sha256::digest(&cache).into(),
            Sha256::digest(prefix(&history, end)).into(),
        );
        let mut padded = [0; 256];
        padded[..output.len()].copy_from_slice(&output);
        let expected = dir.join("expected.public");
        fs::write(&expected, padded)?;
        let proof = dir.join("proof.bin");
        let check = |path: &Path| -> Result<bool> {
            let status = Command::new(verifier)
                .arg("check-segment")
                .arg(&expected)
                .arg(path)
                .status()?;
            match status.code() {
                Some(0) => Ok(true),
                Some(1) => Ok(false),
                _ => Err(format!("verifier failed to run normally: {status}").into()),
            }
        };
        if proof.try_exists()? {
            if !check(&proof)? {
                return Err(format!(
                    "existing proof failed verification for positions {start}..{end}"
                )
                .into());
            }
            continue;
        }

        let tmp = dir.join("proof.partial");
        if tmp.try_exists()? {
            if check(&tmp)? {
                publish(&tmp, &proof, &dir)?;
                eprintln!("recovered verified positions {start}..{end}");
                continue;
            }
            fs::rename(&tmp, dir.join("proof.rejected"))?;
        }
        if job.is_none() {
            job = Some(JobInput::new(
                run.join(format!(".worker-{index}-of-{workers}.stdin")),
                model,
                &prompt,
                &reply,
            )?);
        }
        let input = job.as_mut().unwrap();
        input.write(start, end, &cache)?;
        run_prover(prover, input, &tmp, &lock)?;
        if !check(&tmp)? {
            return Err(format!("proof failed verification for positions {start}..{end}").into());
        }
        publish(&tmp, &proof, &dir)?;
        eprintln!("verified positions {start}..{end}");
    }
    Ok(())
}

fn main() -> Result<()> {
    let args: Vec<_> = env::args().skip(1).collect();
    let model = fs::read(args.get(1).ok_or(USAGE)?)?;
    let hash = Sha256::digest(&model);
    if format!("{hash:x}") != PIN.trim() {
        return Err("incorrect checkpoint".into());
    }
    match args.as_slice() {
        [op, _, prompt, run, p, d] if op == "prepare" => prepare(
            &model,
            &ids(Path::new(prompt))?,
            Path::new(run),
            [p.parse()?, d.parse()?],
        ),
        [op, _, run, rank, count, prover, verifier] if op == "worker" => worker(
            &model,
            hash.into(),
            Path::new(run),
            (rank.parse()?, count.parse()?),
            prover,
            verifier,
        ),
        _ => Err(USAGE.into()),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn reusing_job_input_overwrites_only_the_segment_and_truncates_the_tail() {
        let dir = std::env::temp_dir().join(format!("gpt2-segment-io-{}", std::process::id()));
        fs::create_dir(&dir).unwrap();
        let path = dir.join("job.stdin");
        let mut input = JobInput::new(path.clone(), b"model", &[1], &[2]).unwrap();
        assert!(JobInput::new(path.clone(), b"other", &[], &[]).is_err());
        input.write(3, 4, &[9; 120]).unwrap();
        input.write(0, 1, &[]).unwrap();
        let mut expected = Vec::new();
        gpt2::segment_io::request(&mut expected, b"model", &[1], &[2]).unwrap();
        gpt2::segment_io::segment(&mut expected, 0, 1, &[]).unwrap();
        assert_eq!(fs::read(&path).unwrap(), expected);
        drop(input);
        assert!(!path.exists());
        fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn shards_cover_prompt_and_decode_once() {
        let jobs = ranges(3, 2).unwrap();
        assert_eq!(jobs.first(), Some(&(0, 3)));
        assert!(jobs.contains(&(510, 511)));
        assert!(jobs.contains(&(511, 513)));
        assert_eq!(jobs.last(), Some(&(1021, 1023)));
        assert!(jobs.windows(2).all(|w| w[0].1 == w[1].0));
        assert!(ranges(0, 2).is_err());
    }
}

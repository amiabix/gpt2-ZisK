//! Convert the board's pinned GPT-2 safetensors file to the guest layout.
use gpt2::{CONTEXT, LAYERS, VOCAB, WIDTH};
use serde_json::Value;
use sha2::{Digest, Sha256};
use std::{env, fs};

struct Source<'a> {
    header: Value,
    data: &'a [u8],
}
impl Source<'_> {
    fn tensor(&self, name: &str, shape: &[usize]) -> &[u8] {
        let t = &self.header[name];
        assert_eq!(t["dtype"], "F32", "{name}");
        assert_eq!(t["shape"], serde_json::json!(shape), "{name}");
        let offs = &t["data_offsets"];
        let bytes =
            &self.data[offs[0].as_u64().unwrap() as usize..offs[1].as_u64().unwrap() as usize];
        assert_eq!(bytes.len(), shape.iter().product::<usize>() * 4);
        bytes
    }
    fn matrix(&self, out: &mut Vec<u8>, name: &str, rows: usize, cols: usize, transpose: bool) {
        let shape = if transpose {
            [cols, rows]
        } else {
            [rows, cols]
        };
        let data = self.tensor(name, &shape);
        for row in 0..rows {
            for col in 0..cols {
                let p = 4 * if transpose {
                    col * rows + row
                } else {
                    row * cols + col
                };
                out.extend_from_slice(&data[p..p + 4]);
            }
        }
    }
    fn norm(&self, out: &mut Vec<u8>, name: &str) {
        for kind in ["weight", "bias"] {
            out.extend(self.tensor(&format!("{name}.{kind}"), &[WIDTH]));
        }
    }
}
fn main() {
    let args: Vec<_> = env::args().collect();
    assert_eq!(args.len(), 3, "prepare MODEL.safetensors MODEL.fp32");
    let raw = fs::read(&args[1]).unwrap();
    assert_eq!(
        format!("{:x}", Sha256::digest(&raw)),
        "248dfc3911869ec493c76e65bf2fcf7f615828b0254c12b473182f0f81d3a707",
        "wrong checkpoint"
    );
    let end = 8 + u64::from_le_bytes(raw[..8].try_into().unwrap()) as usize;
    let source = Source {
        header: serde_json::from_slice(&raw[8..end]).unwrap(),
        data: &raw[end..],
    };
    let mut out = b"GPT2FP01".to_vec();
    source.matrix(&mut out, "wte.weight", VOCAB, WIDTH, false);
    out.extend(source.tensor("wpe.weight", &[CONTEXT, WIDTH]));
    for l in 0..LAYERS {
        for (norm, first, inner, last) in [
            ("ln_1", "attn.c_attn", 3 * WIDTH, "attn.c_proj"),
            ("ln_2", "mlp.c_fc", 4 * WIDTH, "mlp.c_proj"),
        ] {
            source.norm(&mut out, &format!("h.{l}.{norm}"));
            for (name, n, m) in [
                (first, WIDTH, inner),
                (last, if norm == "ln_1" { WIDTH } else { inner }, WIDTH),
            ] {
                source.matrix(&mut out, &format!("h.{l}.{name}.weight"), m, n, true);
                out.extend(source.tensor(&format!("h.{l}.{name}.bias"), &[m]));
            }
        }
    }
    source.norm(&mut out, "ln_f");
    println!("model sha256 {:x}", Sha256::digest(&out));
    fs::write(&args[2], out).unwrap();
}

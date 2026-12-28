//! Measures one embedding setup against the fixed retrieval set in
//! `tests/data/retrieval.json`, and compares two saved vector dumps.
//!
//! ```text
//! compare run --model <gguf> --label <name> --gpu auto|cpu --dump <file>
//! compare cosine <dumpA> <dumpB>
//! ```
//!
//! `run` prints one JSON line on stdout. The `device` field is read from
//! llama.cpp's own load log (`offloaded N/M layers to GPU` and the
//! `model buffer size` lines), not from the `--gpu` setting, so a CPU run
//! shows what really happened. The log is also copied to stderr.

use std::collections::BTreeMap;
use std::error::Error;
use std::io::{self, Write};
use std::path::PathBuf;
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use gguf_embed::embedding_gemma::{document_text, query_text};
use gguf_embed::{truncate_and_normalize, GgufEmbedder, GgufEmbedderConfig};
use serde::{Deserialize, Serialize};
use tracing::Level;

const DIM: usize = 768;
const SIZES: [usize; 3] = [128, 256, 768];
const DATA: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/data/retrieval.json");
const LONG_TOKENS_TARGET: usize = 500;
const LONG_RUNS: usize = 21;

#[derive(Deserialize)]
struct Dataset {
    notes: Vec<Note>,
    queries: Vec<Query>,
}

#[derive(Deserialize)]
struct Note {
    id: String,
    title: String,
    text: String,
}

#[derive(Deserialize)]
struct Query {
    text: String,
    expect: String,
    group: String,
}

#[derive(Serialize, Deserialize)]
struct Dump {
    vectors: Vec<Vec<f32>>,
}

#[derive(Serialize, Default)]
struct Hit {
    hit1: usize,
    n: usize,
}

#[derive(Serialize)]
struct SizeScore {
    dimension: usize,
    hit1: usize,
    hit3: usize,
    mrr: f64,
    groups: BTreeMap<String, Hit>,
    /// (query, expected note id, note ranked first) for every query not ranked first.
    misses: Vec<(String, String, String)>,
}

#[derive(Serialize)]
struct Report {
    label: String,
    /// The setting asked for: `auto` or `cpu`.
    gpu: String,
    /// What llama.cpp's load log says ran: `gpu`, `cpu` or `unknown`.
    device: String,
    device_evidence: Vec<String>,
    load_ms: f64,
    first_embed_ms: f64,
    batch40_ms: f64,
    short_ms: f64,
    long_tokens: usize,
    long_ms: f64,
    scores: Vec<SizeScore>,
}

/// Writes every log line to stderr and keeps a copy for the device check.
struct TeeWriter(Arc<Mutex<Vec<u8>>>);

impl Write for TeeWriter {
    fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
        io::stderr().write_all(buf)?;
        self.0
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .extend_from_slice(buf);
        Ok(buf.len())
    }

    fn flush(&mut self) -> io::Result<()> {
        io::stderr().flush()
    }
}

fn install_logs() -> Arc<Mutex<Vec<u8>>> {
    let buffer = Arc::new(Mutex::new(Vec::new()));
    let for_writer = buffer.clone();
    let _ = tracing_subscriber::fmt()
        .with_max_level(Level::DEBUG)
        .with_ansi(false)
        .with_writer(move || TeeWriter(for_writer.clone()))
        .try_init();
    buffer
}

fn captured_text(buffer: &Arc<Mutex<Vec<u8>>>) -> String {
    String::from_utf8_lossy(&buffer.lock().unwrap_or_else(|e| e.into_inner())).into_owned()
}

/// Reads the device from llama.cpp's load log. `offloaded 0/N` means no
/// layer went to the GPU; any positive count means the GPU ran the model.
fn device_from_log(log: &str) -> (String, Vec<String>) {
    let mut device = "unknown".to_string();
    let mut evidence = Vec::new();
    for line in log.lines() {
        if let Some(rest) = line.split("offloaded ").nth(1) {
            if line.contains("layers to GPU") {
                evidence.push(line.trim().to_string());
                if let Some(Ok(n)) = rest.split('/').next().map(|s| s.trim().parse::<u32>()) {
                    device = if n > 0 { "gpu" } else { "cpu" }.to_string();
                }
            }
        } else if line.contains("model buffer size") {
            evidence.push(line.trim().to_string());
        }
    }
    (device, evidence)
}

fn arg(args: &[String], name: &str) -> Result<String, Box<dyn Error>> {
    args.iter()
        .position(|a| a == name)
        .and_then(|i| args.get(i + 1))
        .cloned()
        .ok_or_else(|| format!("missing {name}").into())
}

fn ms(d: Duration) -> f64 {
    d.as_secs_f64() * 1000.0
}

fn median(values: &mut [f64]) -> f64 {
    values.sort_by(|a, b| a.total_cmp(b));
    let n = values.len();
    if n % 2 == 1 {
        values[n / 2]
    } else {
        (values[n / 2 - 1] + values[n / 2]) / 2.0
    }
}

fn dot(a: &[f32], b: &[f32]) -> f32 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

fn check_vectors(vectors: &[Vec<f32>]) -> Result<(), String> {
    for (i, v) in vectors.iter().enumerate() {
        if v.len() != DIM {
            return Err(format!("vector {i} has length {}, expected {DIM}", v.len()));
        }
        if let Some(x) = v.iter().find(|x| !x.is_finite()) {
            return Err(format!("vector {i} has a non-finite value: {x}"));
        }
    }
    Ok(())
}

fn cut(v: &[f32], size: usize) -> Vec<f32> {
    if size == DIM {
        v.to_vec()
    } else {
        truncate_and_normalize(v.to_vec(), size)
    }
}

/// Ranks every note for every query by dot product (ties keep file order).
fn score(size: usize, docs: &[Vec<f32>], queries: &[Vec<f32>], data: &Dataset) -> Result<SizeScore, Box<dyn Error>> {
    let docs: Vec<Vec<f32>> = docs.iter().map(|d| cut(d, size)).collect();
    let mut hit1 = 0;
    let mut hit3 = 0;
    let mut mrr = 0.0;
    let mut groups: BTreeMap<String, Hit> = BTreeMap::new();
    let mut misses = Vec::new();
    for (q, qv) in data.queries.iter().zip(queries) {
        let qv = cut(qv, size);
        let expected = data
            .notes
            .iter()
            .position(|n| n.id == q.expect)
            .ok_or_else(|| format!("query '{}' expects unknown note {}", q.text, q.expect))?;
        let mut ranked: Vec<(usize, f32)> = docs.iter().enumerate().map(|(i, d)| (i, dot(&qv, d))).collect();
        ranked.sort_by(|a, b| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0)));
        let rank = ranked
            .iter()
            .position(|(i, _)| *i == expected)
            .expect("every note is in the ranking")
            + 1;
        let group = groups.entry(q.group.clone()).or_default();
        group.n += 1;
        if rank == 1 {
            hit1 += 1;
            group.hit1 += 1;
        } else {
            misses.push((q.text.clone(), q.expect.clone(), data.notes[ranked[0].0].id.clone()));
        }
        if rank <= 3 {
            hit3 += 1;
        }
        mrr += 1.0 / rank as f64;
    }
    Ok(SizeScore {
        dimension: size,
        hit1,
        hit3,
        mrr: mrr / data.queries.len() as f64,
        groups,
        misses,
    })
}

fn run(args: &[String]) -> Result<(), Box<dyn Error>> {
    let model = PathBuf::from(arg(args, "--model")?);
    let label = arg(args, "--label")?;
    let gpu = arg(args, "--gpu")?;
    let dump_path = arg(args, "--dump")?;
    let gpu_layers = match gpu.as_str() {
        "auto" => None,
        "cpu" => Some(0),
        other => return Err(format!("--gpu must be auto or cpu, got {other}").into()),
    };
    let log = install_logs();
    let data: Dataset = serde_json::from_str(&std::fs::read_to_string(DATA)?)?;
    let rt = tokio::runtime::Builder::new_current_thread().enable_all().build()?;

    let report = rt.block_on(async {
        let config = GgufEmbedderConfig::new(DIM).with_gpu_layers(gpu_layers);
        let t = Instant::now();
        let embedder = GgufEmbedder::new(model, config).await?;
        let load_ms = ms(t.elapsed());
        let (device, device_evidence) = device_from_log(&captured_text(&log));

        let t = Instant::now();
        embedder.embed(&query_text("warm up")).await?;
        let first_embed_ms = ms(t.elapsed());

        let docs_text: Vec<String> = data
            .notes
            .iter()
            .map(|n| document_text(&n.title, &n.text))
            .collect();
        // Untimed warm-up of the same batch: the first GPU batch compiles
        // shaders and would otherwise inflate batch40_ms.
        embedder.embed_batch(&docs_text).await?;
        let t = Instant::now();
        let doc_vecs = embedder.embed_batch(&docs_text).await?;
        let batch40_ms = ms(t.elapsed());

        let mut query_vecs = Vec::with_capacity(data.queries.len());
        let mut short_times = Vec::with_capacity(data.queries.len());
        for q in &data.queries {
            let t = Instant::now();
            query_vecs.push(embedder.embed(&query_text(&q.text)).await?);
            short_times.push(ms(t.elapsed()));
        }
        let short_ms = median(&mut short_times);

        // Long text: note texts in file order, each followed by a space,
        // repeating from the first note if needed, until it is long enough.
        let mut long = String::new();
        let mut next = 0;
        let mut long_tokens;
        loop {
            long_tokens = embedder.count_tokens(&document_text("long", &long));
            if long_tokens >= LONG_TOKENS_TARGET {
                break;
            }
            long.push_str(&data.notes[next % data.notes.len()].text);
            long.push(' ');
            next += 1;
        }
        let long_doc = document_text("long", &long);
        let mut long_times = Vec::with_capacity(LONG_RUNS);
        for _ in 0..LONG_RUNS {
            let t = Instant::now();
            embedder.embed(&long_doc).await?;
            long_times.push(ms(t.elapsed()));
        }
        long_times.remove(0); // the first run is a warm-up
        let long_ms = median(&mut long_times);

        let mut all = doc_vecs.clone();
        all.extend(query_vecs.iter().cloned());
        check_vectors(&all)?;
        let dump = Dump { vectors: all };
        serde_json::to_writer(std::io::BufWriter::new(std::fs::File::create(&dump_path)?), &dump)?;

        let mut scores = Vec::new();
        for size in SIZES {
            scores.push(score(size, &doc_vecs, &query_vecs, &data)?);
        }

        Ok::<Report, Box<dyn Error>>(Report {
            label,
            gpu,
            device,
            device_evidence,
            load_ms,
            first_embed_ms,
            batch40_ms,
            short_ms,
            long_tokens,
            long_ms,
            scores,
        })
    })?;

    println!("{}", serde_json::to_string(&report)?);
    Ok(())
}

fn cosine(args: &[String]) -> Result<(), Box<dyn Error>> {
    if args.len() != 2 {
        return Err("usage: compare cosine <dumpA> <dumpB>".into());
    }
    let read = |path: &str| -> Result<Vec<Vec<f32>>, Box<dyn Error>> {
        let dump: Dump = serde_json::from_reader(std::io::BufReader::new(std::fs::File::open(path)?))?;
        check_vectors(&dump.vectors).map_err(|e| format!("{path}: {e}"))?;
        if dump.vectors.len() != 60 {
            return Err(format!("{path}: expected 60 vectors, found {}", dump.vectors.len()).into());
        }
        Ok(dump.vectors)
    };
    let a = read(&args[0])?;
    let b = read(&args[1])?;
    let sims: Vec<f32> = a.iter().zip(&b).map(|(x, y)| dot(x, y)).collect();
    let min = sims.iter().cloned().fold(f32::INFINITY, f32::min);
    let mean = sims.iter().map(|&s| s as f64).sum::<f64>() / sims.len() as f64;
    println!("min={min:.6} mean={mean:.6} n={}", sims.len());
    Ok(())
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let result = match args.first().map(String::as_str) {
        Some("run") => run(&args[1..]),
        Some("cosine") => cosine(&args[1..]),
        _ => Err("usage: compare run --model <gguf> --label <name> --gpu auto|cpu --dump <file> | compare cosine <a> <b>".into()),
    };
    if let Err(e) = result {
        eprintln!("compare: {e}");
        std::process::exit(1);
    }
}

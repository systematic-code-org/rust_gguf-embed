//! Checks around 128, 256 and 512 tokens, on the CPU and on the default device.
//!
//! Real-model tests: every test is `#[ignore]` and reads the model from the
//! `GGUF` environment variable (panics if unset). Run with:
//!
//! ```text
//! GGUF=/path/to/model.gguf cargo test --release --test token_boundaries -- --ignored --test-threads=1 --nocapture
//! ```

use std::path::PathBuf;

use gguf_embed::{GgufEmbedder, GgufEmbedderConfig};

const DIM: usize = 768;
const LENGTHS: [usize; 13] = [127, 128, 129, 255, 256, 257, 511, 512, 513, 1025, 2047, 2048, 2049];
const MIN_COS: f32 = 0.999;
const WORDS: [&str; 8] = [" cat", " dog", " house", " tree", " water", " book", " green", " road"];

fn model_path() -> PathBuf {
    PathBuf::from(std::env::var("GGUF").expect("set GGUF to a GGUF model path"))
}

async fn load(gpu_layers: Option<u32>) -> GgufEmbedder {
    GgufEmbedder::new(
        model_path(),
        GgufEmbedderConfig::new(DIM).with_gpu_layers(gpu_layers),
    )
    .await
    .expect("model loads")
}

/// Text of exactly `n` tokens (start and end tokens included, as `count_tokens` counts them).
fn text_of(embedder: &GgufEmbedder, n: usize) -> String {
    let mut s = String::from("The");
    let mut i = 0;
    while embedder.count_tokens(&s) < n {
        s.push_str(WORDS[i % WORDS.len()]);
        i += 1;
    }
    assert_eq!(embedder.count_tokens(&s), n, "text_of built the wrong length");
    s
}

fn assert_good(v: &[f32]) {
    assert_eq!(v.len(), DIM, "vector length");
    assert!(v.iter().all(|x| x.is_finite()), "non-finite value");
    let norm: f32 = v.iter().map(|x| x * x).sum::<f32>().sqrt();
    assert!((norm - 1.0).abs() <= 0.001, "norm {norm} not within 1 +/- 0.001");
}

fn cosine(a: &[f32], b: &[f32]) -> f32 {
    let dot: f32 = a.iter().zip(b).map(|(x, y)| x * y).sum();
    let na: f32 = a.iter().map(|x| x * x).sum::<f32>().sqrt();
    let nb: f32 = b.iter().map(|x| x * x).sum::<f32>().sqrt();
    dot / (na * nb)
}

fn check(failures: &mut Vec<String>, label: &str, cos: f32) {
    println!("{label}: cos={cos:.6}");
    if !(cos >= MIN_COS) {
        failures.push(format!("{label}: cos={cos:.6} < {MIN_COS}"));
    }
}

fn finish(failures: Vec<String>) {
    assert!(failures.is_empty(), "failures:\n{}", failures.join("\n"));
}

#[tokio::test]
#[ignore = "loads the real GGUF model"]
async fn cpu_and_gpu_agree_at_token_boundaries() {
    assert!(
        gguf_embed::backend().expect("llama backend").supports_gpu_offload(),
        "no GPU in this build: this would compare CPU with CPU"
    );
    let cpu = load(Some(0)).await;
    let gpu = load(None).await;
    let mut failures = Vec::new();
    for n in LENGTHS {
        let text = text_of(&cpu, n);
        let a = cpu.embed(&text).await.expect("cpu embed");
        let b = gpu.embed(&text).await.expect("gpu embed");
        assert_good(&a);
        assert_good(&b);
        check(&mut failures, &format!("cpu_vs_gpu n={n}"), cosine(&a, &b));
    }
    finish(failures);
}

#[tokio::test]
#[ignore = "loads the real GGUF model"]
async fn batched_matches_alone_at_token_boundaries() {
    let mut failures = Vec::new();
    for (name, gpu_layers) in [("cpu", Some(0)), ("gpu", None)] {
        let e = load(gpu_layers).await;
        for n in LENGTHS {
            let long = text_of(&e, n);
            let shorts = ["a short note".to_string(), "another short note".to_string()];
            let batch = vec![long.clone(), shorts[0].clone(), shorts[1].clone()];
            let batched = e.embed_batch(&batch).await.expect("batch embed");
            assert_eq!(batched.len(), 3);
            for (i, text) in batch.iter().enumerate() {
                let alone = e.embed(text).await.expect("alone embed");
                assert_good(&batched[i]);
                check(
                    &mut failures,
                    &format!("{name} batch[{i}] n={n} vs alone"),
                    cosine(&batched[i], &alone),
                );
            }
        }
    }
    finish(failures);
}

#[tokio::test]
#[ignore = "loads the real GGUF model"]
async fn batch_totals_at_boundaries() {
    // Each pair is one batch of two texts with those token lengths; each
    // result is compared with the same text embedded alone.
    let pairs = [(128usize, 128usize), (128, 129), (256, 256), (256, 257)];
    let mut failures = Vec::new();
    for (name, gpu_layers) in [("cpu", Some(0)), ("gpu", None)] {
        let e = load(gpu_layers).await;
        for (a, b) in pairs {
            let batch = vec![text_of(&e, a), text_of(&e, b)];
            let batched = e.embed_batch(&batch).await.expect("batch embed");
            assert_eq!(batched.len(), 2);
            for (i, text) in batch.iter().enumerate() {
                let alone = e.embed(text).await.expect("alone embed");
                assert_good(&batched[i]);
                check(
                    &mut failures,
                    &format!("{name} pair({a},{b}) item {i} vs alone"),
                    cosine(&batched[i], &alone),
                );
            }
        }
    }
    finish(failures);
}

#[tokio::test]
#[ignore = "loads the real GGUF model"]
async fn full_width_vectors_are_768() {
    for (name, gpu_layers) in [("cpu", Some(0)), ("gpu", None)] {
        let e = load(gpu_layers).await;
        let v = e.embed("a short note about a cat").await.expect("embed");
        println!("{name}: len={} norm check", v.len());
        assert_good(&v);
    }
}

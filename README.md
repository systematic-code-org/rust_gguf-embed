# gguf-embed

Given a path to a GGUF embedding model, produce fixed-dimension, L2-normalized
embedding vectors via [llama.cpp](https://github.com/ggml-org/llama.cpp)
(through `llama-cpp-2`).

## Scope

In: the llama.cpp backend singleton (`backend()`, process-global — may only
init once per process), model + context lifetime, tokenize/batch/pool, MRL
truncate+normalize, and the one `unsafe` block that ties the context to its
model (see the SAFETY comment on `ModelAndContext::new` in `src/embedder.rs`
before touching it). `LlamaContext` is `Send` in llama-cpp-2 itself, so the
context sits in a plain `Mutex`.

Out: model *acquisition* — which URL, which model, download/caching policy.
Callers pass a `PathBuf` to an already-present file.

```rust
let config = GgufEmbedderConfig::new(768); // MRL truncation dimension
let embedder = GgufEmbedder::new(gguf_path, config).await?;
let vectors = embedder.embed_batch(&texts).await?;
```

`embedder.count_tokens(text)` returns how many tokens `text` is embedded as,
including the start and end tokens and before any cut at `n_ctx`.

Texts are embedded as given. For EmbeddingGemma, write them with
`embedding_gemma::query_text` and `embedding_gemma::document_text` first, and
store `embedding_gemma::FORMAT` with the vectors: it names the wording and how
this crate makes a vector (pooling, cutting, normalizing).

## EmbeddingGemma 2

`embeddinggemma-2-Q8_0.gguf` (`ggml-org/embeddinggemma-2-GGUF`) runs here. Its
vectors are 768 wide, like the 300m model: cut to 512, 256 or 128 and
normalised exactly as before (`embedding_gemma::FORMAT`). Never run it in
float16: the model card says so, and it gives NaN. Measured results and
the 128-dimension quality are in `docs/embeddinggemma-2-comparison.md`.

## Git pin for llama.cpp

`llama-cpp-2` and `llama-cpp-sys-2` are pinned to a git commit of
`dialai-ca/llama-cpp-rs` (`d94c594`, llama.cpp v0.9.0). No published release
has the `gemma-embedding2` architecture yet (the newest, 0.1.161, does not).
Both lines must use the same URL and rev. Move back to crates.io once a
release newer than 0.1.161 includes it.

## Comparing models

`examples/compare.rs` runs one setup against the fixed set in
`tests/data/retrieval.json` and prints one JSON line. `compare cosine` compares
two vector dumps. Build it with `cargo build --release --example compare`; the
commands are in section 9 of the comparison document.

## Settings

`GgufEmbedder::new` refuses a setting it cannot run with, before the model file
is read, with `GgufEmbedError::InvalidConfig { field, reason }`:

- `n_ctx`: a multiple of 256 from 256 to 8192 (default 2048);
- `max_seqs`: from 1 to 256 (default 8);
- `dimension`: at least 1, and not above the model's output width (768 for both
  EmbeddingGemma models; checked once the model is loaded).

## Exit on macOS

On macOS the process aborts at exit (`ggml-metal-device.m`, `rsets->data count`)
while a GPU model is still loaded. An app must drop its `GgufEmbedder`s, and any
llama.cpp model of its own, before it exits. The library does not work around
this.

## Tests

Unit tests need no model: `cargo test`. The real-model tests are `#[ignore]`d.
Set `GGUF` to an EmbeddingGemma 1 file and `GGUF_2` to an EmbeddingGemma 2 file,
then run `cargo test -- --ignored --test-threads=1`. The tests that check both
models (the end-token cut, the dimension width) panic unless both variables are
set. The boundary tests in `tests/token_boundaries.rs` read `GGUF` only.

## History

Extracted from `episutra-frb` (2026-09-21) so concordium/catuskoti could
reuse the same implementation — including the hand-justified `unsafe` model
borrow above — rather than duplicating it. Four things were fixed in the move that
were correct inside episutra but stop being correct once shared: `eprintln!`
heartbeat logging → `tracing::warn!`; a hardcoded env-var GPU-layers read →
a `GgufEmbedderConfig` field (callers that want env-var control compute it
themselves via `gpu_layers_override` and pass the result in); an unconditional
`Box::leak` per construction → a process-wide model cache keyed by GGUF path
and GPU setting, holding weak references: two constructions with the same path
and GPU setting share one model while either is alive, and the model is freed
with its last embedder (a CPU and a GPU embedder for one file never share); and `Box<dyn Error + Send + Sync>` + `format!`
strings → a `thiserror` enum, so a caller can distinguish "model missing" from
a transient embed failure.

Deliberately unchanged: the serialized single-context design (one `Mutex`
around the one `LlamaContext`) — embeds are assumed to run off any hot path
(batch ingest, not interactive request/response). Parallelizing this would
break the serialized-access argument above; don't, without re-checking the
concurrency of every llama.cpp call made on the context first.

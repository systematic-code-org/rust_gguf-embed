use std::collections::HashMap;
use std::num::NonZeroU32;
use std::path::{Path, PathBuf};
use std::sync::mpsc::RecvTimeoutError;
use std::sync::{Arc, Mutex, OnceLock, Weak};
use std::time::Duration;

use llama_cpp_2::context::params::{LlamaContextParams, LlamaPoolingType};
use llama_cpp_2::context::LlamaContext;
use llama_cpp_2::llama_backend::LlamaBackend;
use llama_cpp_2::llama_batch::LlamaBatch;
use llama_cpp_2::model::params::LlamaModelParams;
use llama_cpp_2::model::LlamaModel;
use llama_cpp_2::token::LlamaToken;

use crate::backend::backend;
use crate::vector::{truncate_and_normalize, validate_raw_vector};
use crate::GgufEmbedError;

/// Heartbeat cadence for a stalled/slow `embed_batch` call. Pick a value
/// that matches whatever caller-side stall-detection you correlate against
/// (episutra matches its outbox-worker heartbeat at 15s).
const DEFAULT_HEARTBEAT_INTERVAL: Duration = Duration::from_secs(15);

/// Configuration for a [`GgufEmbedder`]. `dimension` is the only field
/// without a sensible library default — it's an MRL-truncation target the
/// caller decides (tied to whatever vector index the embeddings feed).
#[derive(Debug, Clone)]
pub struct GgufEmbedderConfig {
    /// Truncate+normalize pooled embeddings to this many dimensions.
    pub dimension: usize,
    /// `None` leaves GPU offload at the llama.cpp library default. Callers
    /// that want an env-var-driven override can compute this via
    /// [`crate::gpu_layers_override`] and pass the result in — this crate
    /// never reads the environment itself.
    pub gpu_layers: Option<u32>,
    /// Context window. Chunks longer than this are truncated. Also bounds
    /// n_batch/n_ubatch (both pinned to this value so a whole sequence
    /// pools in a single ubatch, required for pooled embeddings).
    pub n_ctx: u32,
    /// Max chunks packed into one multi-sequence `encode()` call.
    pub max_seqs: i32,
    /// Heartbeat log cadence for a long-running `embed_batch` call.
    pub heartbeat_interval: Duration,
}

impl GgufEmbedderConfig {
    /// Default 2048, the EmbeddingGemma 1 limit. EmbeddingGemma 2 takes up to
    /// 8192; set it with `with_n_ctx`. Do not exceed 8192.
    ///
    /// 8 max sequences per batch is a reasonable default bound on per-batch
    /// KV-cache bookkeeping (see [`bucket_by_token_budget`]).
    pub fn new(dimension: usize) -> Self {
        Self {
            dimension,
            gpu_layers: None,
            n_ctx: 2048,
            max_seqs: 8,
            heartbeat_interval: DEFAULT_HEARTBEAT_INTERVAL,
        }
    }

    pub fn with_gpu_layers(mut self, gpu_layers: Option<u32>) -> Self {
        self.gpu_layers = gpu_layers;
        self
    }

    pub fn with_n_ctx(mut self, n_ctx: u32) -> Self {
        self.n_ctx = n_ctx;
        self
    }

    pub fn with_max_seqs(mut self, max_seqs: i32) -> Self {
        self.max_seqs = max_seqs;
        self
    }
}

/// Refuses settings this crate cannot run with, before any model is read.
/// `n_ctx` must be a multiple of 256 from 256 to 8192 (the llama.cpp batch
/// and KV-cache sizing this crate relies on); `max_seqs` from 1 to 256. The
/// dimension is also checked against the model's output width in
/// `load_blocking`, because that width is only known once the model is loaded.
fn check_settings(config: &GgufEmbedderConfig) -> Result<(), GgufEmbedError> {
    let invalid = |field: &'static str, reason: String| GgufEmbedError::InvalidConfig { field, reason };
    if !(256..=8192).contains(&config.n_ctx) || !config.n_ctx.is_multiple_of(256) {
        return Err(invalid(
            "n_ctx",
            format!("{} is not a multiple of 256 from 256 to 8192", config.n_ctx),
        ));
    }
    if !(1..=256).contains(&config.max_seqs) {
        return Err(invalid("max_seqs", format!("{} is not from 1 to 256", config.max_seqs)));
    }
    if config.dimension == 0 {
        return Err(invalid("dimension", "must be at least 1".into()));
    }
    Ok(())
}

/// Greedily packs chunk token-counts into buckets bounded by `max_tokens`
/// total and `max_seqs` items, preserving input order. A single chunk
/// whose own count exceeds `max_tokens` still gets a one-item bucket —
/// it never blocks packing of the chunks around it.
fn bucket_by_token_budget(token_counts: &[usize], max_tokens: usize, max_seqs: usize) -> Vec<Vec<usize>> {
    let mut buckets: Vec<Vec<usize>> = Vec::new();
    let mut current: Vec<usize> = Vec::new();
    let mut current_tokens: usize = 0;
    for (idx, &count) in token_counts.iter().enumerate() {
        let would_exceed_tokens = !current.is_empty() && current_tokens + count > max_tokens;
        let would_exceed_seqs = current.len() >= max_seqs;
        if would_exceed_tokens || would_exceed_seqs {
            buckets.push(std::mem::take(&mut current));
            current_tokens = 0;
        }
        current.push(idx);
        current_tokens += count;
    }
    if !current.is_empty() {
        buckets.push(current);
    }
    buckets
}

/// Process-wide cache of loaded models, keyed by GGUF path and GPU setting.
/// Entries are `Weak`: a model is freed when the last embedder using it is
/// dropped. While an embedder lives, a second `GgufEmbedder::new` with the
/// same path and GPU setting shares its model instead of loading another.
/// A CPU-only and a GPU model for one file are different keys, so they are
/// never shared.
type ModelKey = (PathBuf, Option<u32>);
static MODEL_CACHE: OnceLock<Mutex<HashMap<ModelKey, Weak<LlamaModel>>>> = OnceLock::new();

fn get_or_load_model(gguf_path: &Path, gpu_layers: Option<u32>) -> Result<Arc<LlamaModel>, GgufEmbedError> {
    // llama-cpp-2 panics on a missing file in debug builds, and that panic
    // would happen with the cache lock held. Check first.
    if !gguf_path.is_file() {
        return Err(GgufEmbedError::ModelLoad {
            path: gguf_path.to_path_buf(),
            reason: "file not found".into(),
        });
    }
    let cache = MODEL_CACHE.get_or_init(|| Mutex::new(HashMap::new()));
    // A panic while the lock is held only poisons it; the map itself stays
    // usable, so take the guard back instead of failing every later load.
    let mut guard = cache.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
    let key: ModelKey = (gguf_path.to_path_buf(), gpu_layers);
    if let Some(model) = guard.get(&key).and_then(Weak::upgrade) {
        return Ok(model);
    }
    // Drop entries whose models have been freed, so the map does not grow.
    guard.retain(|_, weak| weak.strong_count() > 0);
    let backend = backend()?;
    let mut params = LlamaModelParams::default();
    if let Some(n) = gpu_layers {
        params = params.with_n_gpu_layers(n);
        if n == 0 {
            // `n_gpu_layers = 0` only keeps the weights on the CPU; with a
            // GPU device still registered, llama.cpp's scheduler offloads
            // large ops (batch >= 32 tokens) to it anyway. On Intel Macs
            // with a discrete AMD GPU that path is numerically broken
            // (wrong batched vectors, intermittent NaN). Registering no
            // devices makes "CPU-only" literal.
            params = params.with_devices(&[]).map_err(|e| GgufEmbedError::ModelLoad { path: gguf_path.to_path_buf(), reason: e.to_string() })?;
        }
    }
    let model = LlamaModel::load_from_file(backend, gguf_path, &params)
        .map_err(|e| GgufEmbedError::ModelLoad { path: gguf_path.to_path_buf(), reason: e.to_string() })?;
    let model = Arc::new(model);
    guard.insert(key, Arc::downgrade(&model));
    Ok(model)
}

/// A loaded model and the one persistent context made from it.
///
/// Field order matters: Rust drops fields in declaration order, so `ctx`
/// (which borrows the model) is freed before `model` is released.
struct ModelAndContext {
    // Holds the one persistent llama.cpp context (one model, one Metal
    // queue, one KV-cache buffer) AND serializes access to it. This design
    // assumes embeds run off any hot path (batch ingest, not interactive
    // request/response) — serializing is the safe, simple choice under that
    // assumption. Built once at load time instead of per `embed_blocking`
    // call so the n_ctx-token KV-cache buffer isn't repeatedly
    // allocated/freed. Do not parallelize this without first checking that
    // the llama.cpp calls made on it are safe to run concurrently.
    ctx: Mutex<LlamaContext<'static>>,
    model: Arc<LlamaModel>,
}

impl ModelAndContext {
    fn new(model: Arc<LlamaModel>, backend: &LlamaBackend, ctx_params: LlamaContextParams) -> Result<Self, GgufEmbedError> {
        // SAFETY: the model lives at a fixed address inside its `Arc`
        // allocation, which this struct keeps alive through `model`. The
        // context is declared before `model`, so it is dropped first and
        // never outlives the model it borrows. This `'static` reference is
        // used only to build `ctx`, and it never leaves this struct.
        let model_ref: &'static LlamaModel = unsafe { &*Arc::as_ptr(&model) };
        let ctx = model_ref
            .new_context(backend, ctx_params)
            .map_err(|e| GgufEmbedError::ContextCreation(e.to_string()))?;
        Ok(Self {
            ctx: Mutex::new(ctx),
            model,
        })
    }
}

/// Loads a GGUF embedding model via llama.cpp and produces fixed-dimension,
/// L2-normalized embedding vectors. See the crate docs for scope.
pub struct GgufEmbedder {
    loaded: ModelAndContext,
    dimension: usize,
    n_ctx: usize,
    max_seqs: usize,
    heartbeat_interval: Duration,
}

impl GgufEmbedder {
    /// Load the GGUF embedding model from `gguf_path`. Blocking model load
    /// runs on a blocking thread so this doesn't stall the async executor.
    pub async fn new(gguf_path: PathBuf, config: GgufEmbedderConfig) -> Result<Self, GgufEmbedError> {
        tokio::task::spawn_blocking(move || Self::load_blocking(gguf_path, config))
            .await
            .map_err(|e| GgufEmbedError::LoadTaskPanicked(e.to_string()))?
    }

    fn load_blocking(gguf_path: PathBuf, config: GgufEmbedderConfig) -> Result<Self, GgufEmbedError> {
        check_settings(&config)?;
        let model = get_or_load_model(&gguf_path, config.gpu_layers)?;
        let width = usize::try_from(model.n_embd_out()).unwrap_or(0);
        if config.dimension > width {
            return Err(GgufEmbedError::InvalidConfig {
                field: "dimension",
                reason: format!("{} is above the model's output width {width}", config.dimension),
            });
        }
        let backend = backend()?;
        let loaded = ModelAndContext::new(model, backend, Self::ctx_params(config.n_ctx, config.max_seqs))?;
        Ok(Self {
            loaded,
            dimension: config.dimension,
            n_ctx: config.n_ctx as usize,
            max_seqs: config.max_seqs as usize,
            heartbeat_interval: config.heartbeat_interval,
        })
    }

    pub(crate) fn ctx_params(n_ctx: u32, max_seqs: i32) -> LlamaContextParams {
        // Capped at 4: on a busy machine, one thread per core makes CPU
        // embedding nearly stop (llama.cpp's threads wait on each other).
        let threads = std::thread::available_parallelism()
            .map(|n| n.get().min(4) as i32)
            .unwrap_or(4);
        LlamaContextParams::default()
            .with_n_ctx(NonZeroU32::new(n_ctx))
            .with_n_batch(n_ctx)
            .with_n_ubatch(n_ctx)
            .with_n_threads(threads)
            .with_n_threads_batch(threads)
            .with_embeddings(true)
            // Another pooling needs a new `embedding_gemma::FORMAT`.
            .with_pooling_type(LlamaPoolingType::Mean)
            .with_n_seq_max(max_seqs as u32)
            // Without this, llama.cpp splits n_ctx evenly across n_seq_max
            // sequences instead of sharing the full context window — see
            // llama-context.cpp:215-228.
            .with_kv_unified(true)
    }

    pub fn dimension(&self) -> usize {
        self.dimension
    }

    /// Tokens in `text` as embedded, including the start and end tokens, before any cut.
    pub fn count_tokens(&self, text: &str) -> usize {
        self.loaded.model.vocab().tokenize(text.as_bytes(), true, true).len()
    }

    /// The tokens `text` is embedded as: the tokenizer's start and end tokens,
    /// cut to `n_ctx` with the end token kept. [`Self::embed_blocking`] uses
    /// this and nothing else to tokenize, so a test of this method tests what
    /// is embedded.
    fn tokens_within_context(&self, text: &str) -> Vec<LlamaToken> {
        cut_to_context(self.loaded.model.vocab().tokenize(text.as_bytes(), true, true), self.n_ctx)
    }

    /// Synchronous batch embed. One context for the whole batch; each text is
    /// decoded as a single mean-pooled sequence. Returns vectors
    /// truncated+normalized to this embedder's configured dimension.
    pub fn embed_blocking(&self, texts: &[String]) -> Result<Vec<Vec<f32>>, GgufEmbedError> {
        // Heartbeat: this call is either waiting on `self.ctx`'s lock (held by
        // another embed_blocking call, since embeds are serialized) or inside
        // llama.cpp's encode() — a genuinely stuck call and a genuinely slow
        // one look identical from outside without this. `recv_timeout` (not a
        // plain `sleep` loop) so completion wakes this thread immediately
        // instead of it always waiting out a full tick before joining.
        let n_texts = texts.len();
        let interval = self.heartbeat_interval;
        let (done_tx, done_rx) = std::sync::mpsc::channel::<()>();
        let heartbeat = std::thread::spawn(move || {
            let mut elapsed = Duration::ZERO;
            loop {
                match done_rx.recv_timeout(interval) {
                    Ok(()) | Err(RecvTimeoutError::Disconnected) => break,
                    Err(RecvTimeoutError::Timeout) => {
                        elapsed += interval;
                        tracing::warn!(
                            n_texts,
                            elapsed_ms = elapsed.as_millis() as u64,
                            "gguf-embed: still embedding"
                        );
                    }
                }
            }
        });

        let result = self.embed_blocking_inner(texts);

        let _ = done_tx.send(());
        let _ = heartbeat.join();
        result
    }

    fn embed_blocking_inner(&self, texts: &[String]) -> Result<Vec<Vec<f32>>, GgufEmbedError> {
        let dim = self.dimension;
        let mut ctx = self.loaded.ctx.lock().map_err(|_| GgufEmbedError::LockPoisoned)?;

        // Tokenize + truncate every text up front. A text that tokenizes to
        // nothing gets a zero vector and never enters a batch. That branch is
        // only a guard: the tokenizer adds start and end tokens, so in
        // practice an empty text is embedded like any other. Everything else
        // is queued for bucketing so bucket decisions use real (post-
        // truncation) token counts.
        let n_ctx = self.n_ctx;
        let mut out: Vec<Vec<f32>> = vec![Vec::new(); texts.len()];
        let mut pending_idx: Vec<usize> = Vec::new();
        let mut pending_tokens: Vec<Vec<LlamaToken>> = Vec::new();
        for (i, text) in texts.iter().enumerate() {
            // add_special + parse_special both true: the same flags the old
            // `str_to_token(text, AddBos::Always)` passed to llama_tokenize.
            let tokens = self.tokens_within_context(text);
            if tokens.is_empty() {
                out[i] = vec![0.0; dim];
                continue;
            }
            pending_idx.push(i);
            pending_tokens.push(tokens);
        }

        let token_counts: Vec<usize> = pending_tokens.iter().map(Vec::len).collect();
        let buckets = bucket_by_token_budget(&token_counts, n_ctx, self.max_seqs);

        for bucket in buckets {
            let total_tokens: usize = bucket.iter().map(|&b| token_counts[b]).sum();
            let mut batch = LlamaBatch::new(total_tokens, bucket.len() as i32);
            for (seq_id, &b) in bucket.iter().enumerate() {
                // logits_all = true marks every token as an output, which mean-pooling
                // requires (otherwise llama.cpp logs an override warning per call).
                batch
                    .add_sequence(&pending_tokens[b], seq_id as i32, true)
                    .map_err(|e| GgufEmbedError::BatchConstruction(e.to_string()))?;
            }
            ctx.clear_kv_cache();
            // EmbeddingGemma is a bidirectional encoder → use encode(), not decode().
            // (decode() auto-redirects to encode() but warns on every call.)
            ctx.encode(&mut batch).map_err(|e| GgufEmbedError::Encode(e.to_string()))?;
            for (seq_id, &b) in bucket.iter().enumerate() {
                let raw = ctx
                    .embeddings_seq_ith(seq_id as i32)
                    .map_err(|e| GgufEmbedError::ReadEmbedding(e.to_string()))?;
                validate_raw_vector(raw, dim)?;
                out[pending_idx[b]] = truncate_and_normalize(raw.to_vec(), dim);
            }
        }

        Ok(out)
    }

    pub async fn embed(&self, text: &str) -> Result<Vec<f32>, GgufEmbedError> {
        let mut v = self.embed_blocking(std::slice::from_ref(&text.to_string()))?;
        v.pop().ok_or(GgufEmbedError::EmptyResult)
    }

    pub async fn embed_batch(&self, texts: &[String]) -> Result<Vec<Vec<f32>>, GgufEmbedError> {
        if texts.is_empty() {
            return Ok(Vec::new());
        }
        self.embed_blocking(texts)
    }
}

/// Cuts a token list to `n_ctx` tokens and keeps its last token. The last
/// token is the end-of-text token the tokenizer adds; a plain truncate drops
/// it, so an over-long text would be embedded without its end.
fn cut_to_context<T: Copy>(mut tokens: Vec<T>, n_ctx: usize) -> Vec<T> {
    if tokens.len() <= n_ctx {
        return tokens;
    }
    if n_ctx == 0 {
        tokens.clear();
        return tokens;
    }
    let last = tokens[tokens.len() - 1];
    tokens.truncate(n_ctx);
    tokens[n_ctx - 1] = last;
    tokens
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cut_to_context_over_the_limit_keeps_the_last_token() {
        let cut = cut_to_context((0..10u32).collect(), 4);
        assert_eq!(cut, vec![0, 1, 2, 9]);
    }

    #[test]
    fn cut_to_context_at_or_under_the_limit_is_unchanged() {
        assert_eq!(cut_to_context(vec![1u32, 2, 3, 4], 4), vec![1, 2, 3, 4]);
        assert_eq!(cut_to_context(vec![1u32, 2, 3], 4), vec![1, 2, 3]);
    }

    #[test]
    fn cut_to_context_empty_stays_empty() {
        assert_eq!(cut_to_context(Vec::<u32>::new(), 4), Vec::<u32>::new());
    }

    #[test]
    fn bucket_by_token_budget_empty_input() {
        assert_eq!(bucket_by_token_budget(&[], 2048, 8), Vec::<Vec<usize>>::new());
    }

    #[test]
    fn bucket_by_token_budget_single_small_chunk() {
        assert_eq!(bucket_by_token_budget(&[100], 2048, 8), vec![vec![0]]);
    }

    #[test]
    fn bucket_by_token_budget_packs_multiple_small_chunks_together() {
        let counts = vec![100, 200, 150];
        assert_eq!(bucket_by_token_budget(&counts, 2048, 8), vec![vec![0, 1, 2]]);
    }

    #[test]
    fn bucket_by_token_budget_splits_on_token_budget() {
        let counts = vec![1200, 1200, 100];
        assert_eq!(bucket_by_token_budget(&counts, 2048, 8), vec![vec![0], vec![1, 2]]);
    }

    #[test]
    fn bucket_by_token_budget_splits_on_max_seqs() {
        let counts = vec![10; 10];
        let buckets = bucket_by_token_budget(&counts, 2048, 8);
        assert_eq!(buckets, vec![vec![0, 1, 2, 3, 4, 5, 6, 7], vec![8, 9]]);
    }

    #[test]
    fn bucket_by_token_budget_oversized_chunk_gets_solo_bucket() {
        let counts = vec![3000, 100];
        assert_eq!(bucket_by_token_budget(&counts, 2048, 8), vec![vec![0], vec![1]]);
    }

    #[test]
    fn bucket_by_token_budget_preserves_order() {
        let counts = vec![500, 500, 500, 500, 500];
        let buckets = bucket_by_token_budget(&counts, 2048, 8);
        let flattened: Vec<usize> = buckets.into_iter().flatten().collect();
        assert_eq!(flattened, vec![0, 1, 2, 3, 4]);
    }

    #[test]
    fn ctx_params_sets_n_seq_max_for_batched_embedding() {
        assert_eq!(GgufEmbedder::ctx_params(2048, 8).n_seq_max(), 8);
    }

    #[test]
    fn ctx_params_sets_kv_unified_so_sequences_share_the_full_context() {
        // Without this, llama.cpp divides n_ctx by n_seq_max per-sequence,
        // silently corrupting any chunk over that per-seq ceiling. Verified
        // against llama-context.cpp:215-228 in the vendored llama.cpp source.
        assert!(GgufEmbedder::ctx_params(2048, 8).kv_unified());
    }

    #[test]
    fn missing_model_file_is_a_load_error_every_time() {
        // No model file needed: the path does not exist. A second failure
        // must also be a ModelLoad error, not a poisoned-lock error.
        let missing = std::env::temp_dir().join("gguf-embed-does-not-exist.gguf");
        for _ in 0..2 {
            match get_or_load_model(&missing, None) {
                Err(GgufEmbedError::ModelLoad { path, reason }) => {
                    assert_eq!(path, missing);
                    assert_eq!(reason, "file not found");
                }
                Err(other) => panic!("expected ModelLoad, got {other}"),
                Ok(_) => panic!("loaded a model from a missing file"),
            }
        }
    }

    #[test]
    fn a_poisoned_cache_lock_is_recovered() {
        // Poison the cache: panic in another thread while it holds the lock.
        let poisoner = std::thread::spawn(|| {
            let _guard = MODEL_CACHE
                .get_or_init(|| Mutex::new(HashMap::new()))
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            panic!("poison the cache lock");
        });
        assert!(poisoner.join().is_err());
        assert!(MODEL_CACHE.get().expect("cache initialised").is_poisoned());

        // The next load must still reach the normal error for a bad file,
        // not a poisoned-lock error.
        let path = std::env::temp_dir().join(format!("gguf-embed-poison-{}.gguf", std::process::id()));
        std::fs::write(&path, b"not a model").expect("write fake model");
        let result = get_or_load_model(&path, None);
        let _ = std::fs::remove_file(&path);
        match result {
            Err(GgufEmbedError::ModelLoad { path: failed, .. }) => assert_eq!(failed, path),
            Err(other) => panic!("expected ModelLoad, got {other}"),
            Ok(_) => panic!("loaded a model from a text file"),
        }
    }

    #[test]
    fn bad_settings_are_refused_before_the_model_is_read() {
        // The path does not exist: a settings refusal must come first, not a
        // model-load error.
        let missing = PathBuf::from("gguf-embed-no-such-model.gguf");
        let base = || GgufEmbedderConfig::new(128);
        let cases: [(&str, GgufEmbedderConfig); 8] = [
            ("n_ctx", base().with_n_ctx(0)),
            ("n_ctx", base().with_n_ctx(100)),
            ("n_ctx", base().with_n_ctx(2050)),
            ("n_ctx", base().with_n_ctx(8448)),
            ("max_seqs", base().with_max_seqs(0)),
            ("max_seqs", base().with_max_seqs(257)),
            ("max_seqs", base().with_max_seqs(-1)),
            ("dimension", GgufEmbedderConfig::new(0)),
        ];
        for (field, config) in cases {
            match GgufEmbedder::load_blocking(missing.clone(), config) {
                Err(GgufEmbedError::InvalidConfig { field: got, .. }) => assert_eq!(got, field),
                Err(other) => panic!("{field}: expected InvalidConfig, got {other}"),
                Ok(_) => panic!("{field}: a bad setting was accepted"),
            }
        }
    }

    #[test]
    fn settings_at_their_limits_are_accepted() {
        let base = || GgufEmbedderConfig::new(1);
        for config in [
            base().with_n_ctx(256),
            base().with_n_ctx(8192),
            base().with_n_ctx(2048),
            base().with_max_seqs(1),
            base().with_max_seqs(256),
        ] {
            check_settings(&config).expect("a setting at its limit was refused");
        }
    }

    #[test]
    fn ctx_params_caps_threads_at_four() {
        let params = GgufEmbedder::ctx_params(2048, 8);
        assert!(params.n_threads() <= 4, "n_threads {} > 4", params.n_threads());
        assert!(params.n_threads_batch() <= 4, "n_threads_batch {} > 4", params.n_threads_batch());
    }

    // ── Real-GGUF regression tests ───────────────────────────────────────
    //
    // `#[ignore]`d — these load an actual GGUF file. Set GGUF=/path/to/model.gguf
    // or drop one at ./.gguf-embed-cache/embeddinggemma-300m-qat-Q8_0.gguf
    // (episutra-frb/examples/llama_embed_ram.rs has the download step).
    // Moved verbatim from episutra-frb's embedder.rs (2026-09-21 extraction)
    // — these test this crate's own behavior, not anything episutra-specific.

    /// Removes a file when dropped (used for the test's temporary symlink).
    struct RemoveOnDrop(PathBuf);

    impl Drop for RemoveOnDrop {
        fn drop(&mut self) {
            let _ = std::fs::remove_file(&self.0);
        }
    }

    fn test_gguf_path() -> PathBuf {
        std::env::var("GGUF").map(PathBuf::from).unwrap_or_else(|_| {
            PathBuf::from("./.gguf-embed-cache/embeddinggemma-300m-qat-Q8_0.gguf")
        })
    }

    /// Same GPU policy as production callers: `gpu_layers_override` forces
    /// CPU-only on x86_64, where Metal on a discrete AMD GPU gives wrong
    /// batched vectors. `GGUF_EMBED_GPU_LAYERS=<n>` overrides it.
    fn test_config() -> GgufEmbedderConfig {
        GgufEmbedderConfig::new(128).with_gpu_layers(crate::gpu_layers_override("GGUF_EMBED_GPU_LAYERS"))
    }

    #[tokio::test]
    #[ignore = "loads the real GGUF model"]
    async fn embed_batch_matches_individual_embeds() {
        let embedder = GgufEmbedder::new(test_gguf_path(), test_config())
            .await
            .expect("load embedder");

        // Two LARGE chunks (~1300+ tokens each via repetition — comfortably
        // over the 256-token/seq ceiling that kv_unified=false would silently
        // impose, and together over n_ctx=2048, so bucket_by_token_budget is
        // forced to split them across at least two buckets) plus several
        // small chunks that pack alongside them. This is deliberately NOT a
        // set of tiny strings — a batch of tiny texts would fit in one bucket
        // under 256 tokens total and would never have exercised either the
        // kv_unified fix or the multi-bucket path.
        let large = "The quick brown fox jumps over the lazy dog. ".repeat(120);
        let texts: Vec<String> = vec![
            large.clone(),
            large,
            "Rust is a systems programming language.".to_string(),
            "SurrealDB is an embedded graph database.".to_string(),
            "EmbeddingGemma produces 768-dim vectors.".to_string(),
            "catuskoti batches chunks per note.".to_string(),
        ];

        let batched = embedder.embed_batch(&texts).await.expect("batch embed failed");

        let mut individual = Vec::with_capacity(texts.len());
        for t in &texts {
            individual.push(embedder.embed(t).await.expect("single embed failed"));
        }

        assert_eq!(batched.len(), individual.len());
        for (i, (b, s)) in batched.iter().zip(individual.iter()).enumerate() {
            assert_eq!(b.len(), s.len(), "dim mismatch at index {i}");
            let dot: f32 = b.iter().zip(s.iter()).map(|(x, y)| x * y).sum();
            assert!(
                dot > 0.999,
                "batched vs individual embedding diverged at index {i}: cosine sim {dot}"
            );
        }
    }

    #[tokio::test]
    #[ignore = "loads the real GGUF model"]
    async fn embed_repeated_calls_are_consistent() {
        let embedder = GgufEmbedder::new(test_gguf_path(), test_config())
            .await
            .expect("load embedder");

        let text = "Persistent context reuse must not leak state between calls.".to_string();

        let first = embedder.embed(&text).await.expect("first embed failed");
        let second = embedder.embed(&text).await.expect("second embed failed");

        assert_eq!(first.len(), second.len());
        let dot: f32 = first.iter().zip(second.iter()).map(|(x, y)| x * y).sum();
        assert!(
            dot > 0.9999,
            "same text embedded twice via the persistent context diverged: cosine sim {dot}"
        );

        // Re-run a multi-bucket batch (large chunk + small ones) twice in a
        // row against the now-persistent context, to catch any interaction
        // between multi-sequence batching and cross-call context reuse —
        // e.g. stale KV-cache entries from a PREVIOUS CALL's last bucket
        // bleeding into the next call's first bucket, which a single-small
        // -text batch would never surface.
        let large = "The quick brown fox jumps over the lazy dog. ".repeat(120);
        let texts: Vec<String> = vec![
            large,
            "First note in a simulated multi-note ingest.".to_string(),
            "Second note, different content entirely.".to_string(),
        ];
        let batch_one = embedder.embed_batch(&texts).await.expect("batch one failed");
        let batch_two = embedder.embed_batch(&texts).await.expect("batch two failed");
        for (i, (a, b)) in batch_one.iter().zip(batch_two.iter()).enumerate() {
            let dot: f32 = a.iter().zip(b.iter()).map(|(x, y)| x * y).sum();
            assert!(dot > 0.9999, "batch {i} diverged across repeated calls: cosine sim {dot}");
        }
    }

    #[tokio::test]
    #[ignore = "loads the real GGUF model"]
    async fn cpu_and_gpu_embedders_do_not_share_a_model() {
        let path = test_gguf_path();
        let config = |gpu: Option<u32>| GgufEmbedderConfig::new(128).with_gpu_layers(gpu);
        let a = GgufEmbedder::new(path.clone(), config(Some(0))).await.expect("load A");
        let b = GgufEmbedder::new(path.clone(), config(None)).await.expect("load B");
        let c = GgufEmbedder::new(path.clone(), config(Some(0))).await.expect("load C");
        assert!(
            !Arc::ptr_eq(&a.loaded.model, &b.loaded.model),
            "a CPU embedder and a GPU embedder for one file share one model"
        );
        assert!(
            Arc::ptr_eq(&a.loaded.model, &c.loaded.model),
            "two CPU embedders for one file did not share their model"
        );
    }

    #[tokio::test]
    #[ignore = "loads the real GGUF model"]
    async fn model_is_freed_with_its_last_embedder_and_reloads_identically() {
        // A path only this test uses, so its cache key is not shared with
        // other tests running in parallel (they would keep the model alive).
        let canonical = test_gguf_path().canonicalize().expect("canonical model path");
        let link = std::env::temp_dir().join(format!("gguf-embed-freed-{}.gguf", std::process::id()));
        let _ = std::fs::remove_file(&link);
        std::os::unix::fs::symlink(&canonical, &link).expect("symlink model");
        let _cleanup = RemoveOnDrop(link.clone());
        let path = link;
        let first = GgufEmbedder::new(path.clone(), test_config()).await.expect("load first");
        let second = GgufEmbedder::new(path.clone(), test_config()).await.expect("load second");
        assert!(
            Arc::ptr_eq(&first.loaded.model, &second.loaded.model),
            "same path and GPU setting did not share one model while an embedder was alive"
        );

        let text = "A sentence to compare across a reload.".to_string();
        let before = first.embed(&text).await.expect("embed before drop");
        let weak = Arc::downgrade(&first.loaded.model);
        let key: ModelKey = (path.clone(), test_config().gpu_layers);
        drop(first);
        drop(second);

        assert!(weak.upgrade().is_none(), "model is still alive after its last embedder was dropped");
        let cached = MODEL_CACHE
            .get()
            .expect("cache initialised")
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .get(&key)
            .and_then(Weak::upgrade);
        assert!(cached.is_none(), "cache entry still upgrades after the last embedder was dropped");

        let third = GgufEmbedder::new(path.clone(), test_config()).await.expect("reload");
        let after = third.embed(&text).await.expect("embed after reload");
        let dot: f32 = before.iter().zip(after.iter()).map(|(x, y)| x * y).sum();
        assert!(dot > 0.9999, "vector changed across a reload: cosine sim {dot}");
    }

    #[tokio::test]
    #[ignore = "loads the real GGUF model"]
    async fn count_tokens_counts_the_whole_text() {
        let embedder = GgufEmbedder::new(test_gguf_path(), test_config()).await.expect("load embedder");
        assert!(embedder.count_tokens("hello") >= 3);
        assert!(embedder.count_tokens(&"word ".repeat(3000)) > 2048);
    }

    /// The two models this crate is used with: EmbeddingGemma 1 (`GGUF`) and
    /// EmbeddingGemma 2 (`GGUF_2`). Both must be set.
    fn both_models() -> Vec<(&'static str, PathBuf)> {
        ["GGUF", "GGUF_2"]
            .into_iter()
            .map(|var| {
                let path = std::env::var(var).unwrap_or_else(|_| panic!("set {var} to a GGUF model path"));
                (var, PathBuf::from(path))
            })
            .collect()
    }

    #[tokio::test]
    #[ignore = "loads the real GGUF models: set GGUF and GGUF_2"]
    async fn dimension_is_checked_against_each_models_output_width() {
        for (var, path) in both_models() {
            let gpu = test_config().gpu_layers;
            let probe = GgufEmbedder::new(path.clone(), GgufEmbedderConfig::new(1).with_gpu_layers(gpu))
                .await
                .expect("load probe");
            let width = usize::try_from(probe.loaded.model.n_embd_out()).expect("positive width");
            drop(probe);

            let too_wide = GgufEmbedderConfig::new(width + 1).with_gpu_layers(gpu);
            match GgufEmbedder::new(path.clone(), too_wide).await {
                Err(GgufEmbedError::InvalidConfig { field: "dimension", .. }) => {}
                Err(other) => panic!("{var}: width {width} + 1: expected InvalidConfig, got {other}"),
                Ok(_) => panic!("{var}: a dimension above the width {width} was accepted"),
            }
            let at_width = GgufEmbedderConfig::new(width).with_gpu_layers(gpu);
            GgufEmbedder::new(path, at_width)
                .await
                .unwrap_or_else(|e| panic!("{var}: a dimension equal to the width {width} was refused: {e}"));
        }
    }

    #[tokio::test]
    #[ignore = "loads the real GGUF models: set GGUF and GGUF_2"]
    async fn text_over_and_at_n_ctx_is_cut_and_kept_for_both_models() {
        for (var, path) in both_models() {
            let embedder = GgufEmbedder::new(path, test_config()).await.expect("load embedder");
            let n_ctx = embedder.n_ctx;
            let vocab = embedder.loaded.model.vocab();

            // Over the limit: exactly n_ctx tokens, the first n_ctx - 1 are the
            // untruncated ones, and the last is the end token the tokenizer
            // added to the whole text.
            let over = "The quick brown fox jumps over the lazy dog. ".repeat(400);
            let full = vocab.tokenize(over.as_bytes(), true, true);
            assert!(full.len() > n_ctx, "{var}: test text is not over the limit");
            let cut = embedder.tokens_within_context(&over);
            assert_eq!(cut.len(), n_ctx, "{var}: over-limit text was not cut to n_ctx");
            assert_eq!(cut[..n_ctx - 1], full[..n_ctx - 1], "{var}: the kept tokens changed");
            assert_eq!(cut[n_ctx - 1], full[full.len() - 1], "{var}: the end token was lost");
            assert!(
                vocab.is_eog(cut[n_ctx - 1]),
                "{var}: the last token is not end-of-text (eos {:?}, eot {:?})",
                vocab.eos(),
                vocab.eot()
            );

            // Exactly at the limit: unchanged.
            let mut at_limit = String::from("The");
            while vocab.tokenize(at_limit.as_bytes(), true, true).len() < n_ctx {
                at_limit.push_str(" cat");
            }
            let full = vocab.tokenize(at_limit.as_bytes(), true, true);
            assert_eq!(full.len(), n_ctx, "{var}: built the wrong length");
            assert_eq!(embedder.tokens_within_context(&at_limit), full, "{var}: text at the limit changed");

            // Short: unchanged.
            let short = "a short note";
            assert_eq!(
                embedder.tokens_within_context(short),
                vocab.tokenize(short.as_bytes(), true, true),
                "{var}: short text changed"
            );
        }
    }

    #[tokio::test]
    #[ignore = "loads the real GGUF model, runs ~600 embed_batch calls — minutes, not seconds"]
    async fn embed_survives_many_repeated_batch_calls() {
        // Reproduces a real ingest run's shape as closely as possible against
        // one persistent context: hundreds of consecutive `embed_batch` calls,
        // each with two short chunk texts — regression test for a hang
        // observed in production after ~500 prior notes had gone through the
        // same context (episutra's tree-of-life reindex).
        let embedder = GgufEmbedder::new(test_gguf_path(), test_config())
            .await
            .expect("load embedder");

        const CALLS: usize = 600;
        const PER_CALL_TIMEOUT: Duration = Duration::from_secs(30);

        for i in 0..CALLS {
            let texts = vec![
                format!("The order Testorder{i} is a taxonomic group with 3 described descendants in the GBIF backbone."),
                format!("Section body {i}: a short unrelated sentence about a made-up organism."),
            ];
            let result = tokio::time::timeout(PER_CALL_TIMEOUT, embedder.embed_batch(&texts)).await;
            match result {
                Err(_) => panic!(
                    "embed_batch call #{i} of {CALLS} did not complete within {PER_CALL_TIMEOUT:?} \
                     — reproduces the indefinite hang seen in production after ~500 prior calls"
                ),
                Ok(Err(e)) => panic!("embed_batch call #{i} of {CALLS} returned an error: {e}"),
                Ok(Ok(vectors)) => assert_eq!(vectors.len(), texts.len(), "call #{i}: wrong vector count"),
            }
        }
    }
}

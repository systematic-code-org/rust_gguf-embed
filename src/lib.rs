//! Given a path to a GGUF embedding model, produce fixed-dimension,
//! L2-normalized embedding vectors via llama.cpp.
//!
//! Scope is deliberately narrow: the llama.cpp backend singleton, model +
//! context lifetime, tokenize/batch/pool, MRL truncate+normalize, and the one
//! `unsafe` block that ties the context to its model (see [`embedder`]
//! module docs). Model
//! *acquisition* (which URL, which model, download/caching policy) is the
//! caller's problem — this crate only ever takes a [`std::path::PathBuf`]
//! to an already-present file.
//!
//! Extracted from episutra-frb (2026-09-21) so concordium/catuskoti could
//! share the same llama.cpp embedder implementation — including its
//! hand-justified `unsafe` model borrow in `ModelAndContext` — rather than
//! duplicating it. See that block's SAFETY comment before touching it.

/// Re-exported so consumers that need raw llama.cpp types (episutra's text
/// generator) take the version from this crate instead of pinning their own;
/// two copies of `llama-cpp-sys-2` cannot link into one binary.
pub use llama_cpp_2;

mod backend;
mod embedder;
pub mod embedding_gemma;
mod vector;

pub use backend::{backend, gpu_layers_override};
pub use embedder::{GgufEmbedder, GgufEmbedderConfig};
pub use vector::{truncate_and_normalize, validate_raw_vector, EmbeddingError};

use std::path::PathBuf;

#[derive(Debug, thiserror::Error)]
pub enum GgufEmbedError {
    #[error("llama.cpp backend failed to initialize")]
    BackendInit,
    #[error("failed to load GGUF model at {path:?}: {reason}")]
    ModelLoad { path: PathBuf, reason: String },
    #[error("failed to create llama.cpp context: {0}")]
    ContextCreation(String),
    #[error("embedder load task panicked: {0}")]
    LoadTaskPanicked(String),
    #[error("embedder lock poisoned")]
    LockPoisoned,
    #[error("batch construction failed: {0}")]
    BatchConstruction(String),
    #[error("encode failed: {0}")]
    Encode(String),
    #[error("failed to read pooled embedding: {0}")]
    ReadEmbedding(String),
    #[error(transparent)]
    Validation(#[from] EmbeddingError),
    #[error("invalid embedder setting {field}: {reason}")]
    InvalidConfig { field: &'static str, reason: String },
    #[error("embed() returned no output for non-empty input")]
    EmptyResult,
}

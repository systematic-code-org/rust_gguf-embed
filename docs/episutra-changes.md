# What Episutra must change to take EmbeddingGemma 2

Branch read: `catuskoti-sqlite` (HEAD `85e0181fd` when read; the format-id change is in `d59c5a9e6`).
Line numbers are for that branch and may have moved.

Library side: `gguf-embed` branch `embeddinggemma-2`, see `docs/embeddinggemma-2-comparison.md`.

Status as of 2026-12-27:

- Vector size is **256**. The owner decided this on 2026-12-27. Section 2 is kept for the reasoning only.
- The format id is `labels-2` (`gguf_embed::embedding_gemma::FORMAT`). Vectors named `labels-1` for texts over `n_ctx` are stale.
- The re-index of stale notes exists in Episutra. Section 4 says what it has to cover.
- Episutra's pin (`episutra-frb/Cargo.toml`, section 6) is `9e3b9f4`, the head of `main`. It does not have this branch. Bump it once the branch is pushed.

## 1. Model file and URL

- `episutra-frb/src/search_model.rs` lines 19-22 hold the one pinned file: `FILE_NAME`
  `embeddinggemma-300m-qat-Q8_0.gguf`, `FILE_URL` (HF `ggml-org/embeddinggemma-300m-qat-q8_0-GGUF`
  at a fixed revision), `FILE_SIZE` `328_577_056` bytes (328.6 MB), `FILE_SHA256` `6fa0c02a…673f67`.
  For EmbeddingGemma 2: `FILE_NAME` `embeddinggemma-2-Q8_0.gguf`, `FILE_SIZE` `309_855_456` bytes
  (309.9 MB), `FILE_SHA256` `2188ac1deca4b77dffefd603c2776a9d76d9d74ec01841392982ebb840b09135`,
  and a `FILE_URL` pinned to a fixed revision of `ggml-org/embeddinggemma-2-GGUF`. The revision hash is not checked.
- A new model needs a new `FILE_NAME`. The format id contains the file name (section 4), so this is what
  makes old vectors stale.
- `EPISUTRA_EMBED_URL` plus `EPISUTRA_EMBED_SIZE` plus `EPISUTRA_EMBED_SHA256` (`search_model.rs`, `file_from`)
  is the self-hosted path. It must serve the new file with its size and sha.
- Other places that name the 300m file (found with grep on the branch):
  - `episutra-frb/examples/llama_embed_ram.rs` lines 50-52 (display name, HF repo, filename) and line 62.
  - `scripts/smoke-first-run.sh` line 34 (`EMBED_FILENAME`, used at line 52).
  - `qa/qa_model.sh` line 30.
  - `packages/episutra_frb/test/data/services/indexing/graph_db_init_progress_test.dart` lines 20 and 33.
  - `AGENTS.md` lines 26-35, the "Running on Intel Mac" paragraph. `CLAUDE.md` on this branch is a
    one-line pointer to `AGENTS.md`, so the paragraph lives there, not in `CLAUDE.md`.
  - `README.md` line 237 ("embeddinggemma-300m GGUF, ~300 MB").
  - `metadata/metadata.yaml` line 44 (assertion names "EmbeddingGemma 300M").
  - `docs/known-issues.md` lines 157-177. The entry is out of date: it still says the model is blocked
    on the binding. It needs a new entry with today's facts.
- The old model file stays on disk. Deleting it is a separate decision.

## 2. Vector size: 256 (owner's decision, 2026-12-27)

- `episutra-frb/src/embedder.rs` line 18: `EMBED_DIM = catuskoti_db::DEFAULT_VECTOR_DIM` under the
  `sqlite` feature; line 20 is the fallback `128`. At the pinned catuskoti rev `85999b8`,
  `DEFAULT_VECTOR_DIM` is `128` (`catuskoti-db/src/sqlite/schema.rs` line 12). Episutra's
  dimension is now 256, so the value in that code must be checked against the store before the switch.
- `catuskoti_instance.rs` lines 170-172 refuse a loaded embedder whose dimension is not `EMBED_DIM`.
- Stored vectors of another size cannot be compared with the new ones. The format id (section 4) contains the
  dimension, so the re-index in section 4 rewrites them.
- The quality numbers for 128, 256 and 768 are in the comparison document (hit@1, hit@3, MRR, per group).
- `embedder.rs` needs no change for the model itself. The library accepts 256 with the default `n_ctx` 2048.

## 3. Prompts: no change in Episutra

Episutra has no prompt strings. The query and document prompts are built in `gguf-embed`
(`src/embedding_gemma.rs`). Changing the model changes nothing here.

## 4. Re-index of stale notes: exists in Episutra, must cover the model switch

- The format id is built by `format_id_for` in `catuskoti_instance.rs` lines 101-104:
  `{model file name}/{first 12 chars of sha256}/{dimension}/{FORMAT}`. `FORMAT` is
  `gguf_embed::embedding_gemma::FORMAT`, now `labels-2`.
- The new model has a new file name and a new sha, so every stored concept's format id is stale.
  The change to 256 and to `labels-2` makes it stale too.
- catuskoti reports stale concepts: `stale_embeddings` (catuskoti `catuskoti-framework/src/catuskoti.rs`
  line 730) and the `concept stale` op (`catuskoti-ops/src/catalog.rs` line 110).
- The re-index of stale notes is in Episutra. Check that it runs after the switch to the new model, and
  that it covers every stale concept, not only notes edited since the switch.
- How a search treats a stored vector whose format id differs from the current one is not checked
  here. Check it before the switch, not after.

## 5. Direct `llama_cpp_2` use

- `episutra-frb/src/generator/llama.rs` lines 13-18 import `gguf_embed::llama_cpp_2` types
  (context params, context, batch, model params, model, sampler). The generator loads and runs
  Gemma 4 through these.
- The pinned gguf-embed will bring llama.cpp v0.9.0 (`d94c594`). The Rust API used here did not
  change in the bindings checked, but llama.cpp itself moved a lot. So Gemma 4 must be retested
  after the pin moves. Things to try, in order:
  1. A full macOS build. llama.cpp and whisper both bring `ggml`; `episutra-frb/build_support/rename_ggml.rs`
     renames whisper's copy. Check that the rename still works with the new llama.cpp.
  2. One real Gemma 4 answer, from the app's local model, with the file `gemma-4-E4B-it-qat-UD-Q4_K_XL.gguf`.
  3. One voice transcription.
  4. Real-model tests: `EPISUTRA_TEST_GGUF=<gemma 4 file> cargo test --features llama-llm`, and a
     tool call tried by hand.
- On macOS a process aborts at exit while a GPU model is still loaded (see the README, "Exit on macOS").
  Episutra must drop its models before exit.

## 6. Pin

- `episutra-frb/Cargo.toml` line 114: `gguf-embed` is pinned at rev `9e3b9f47895cfea6cc41f8edb4128c4cd49d6d58`.
- The branch `embeddinggemma-2` cannot be pinned until it is pushed. For a local try use
  `scripts/dev_overrides.sh` (untracked overrides, never committed), then push and bump the rev.
- The same rev appears only in `episutra-frb/Cargo.toml` on this branch.

## 7. Keeping an embedder alive

- `SwappableEmbedder` (`embedder.rs` line 63) holds the current `Arc<dyn Embedder>`.
- `search_model.rs` line 187 swaps the loaded model in (`embedder.swap(model)`).
- The loaded model is `GgufCatuskotiEmbedder` (`catuskoti_instance.rs` line 77), which holds the
  `GgufEmbedder`, which holds an `Arc<LlamaModel>`. So the model stays loaded while the swappable
  holds it.
- `switch_off` swaps in `NullEmbedder` (`search_model.rs` line 150) and drops the model. The library
  caches models weakly, so nothing else keeps it alive. Episutra's own `Arc` is the keep-alive.
- Episutra must not drop the swappable during a search.

## 8. Other users of gguf-embed

- The catuskoti pin `85999b8` (`episutra-frb/Cargo.toml` lines 117-121) has no `llama` or `gguf`
  dependency in any of its `Cargo.toml` files. So it does not add a second `llama-cpp-sys-2`.
- `docs/known-issues.md` says concordium's `catuskoti-service` pins `gguf-embed` at `8121c2a`
  (0.1.150). That repository was not checked. Its owner needs to know when the rev moves.

## Not checked

- The branch was not built or tested for this document. Nothing in the Episutra repository was edited or pushed.
- The EmbeddingGemma 2 file revision on Hugging Face.
- How search handles old-format vectors (section 4).
- The line numbers in sections 1-7 are from the earlier read.

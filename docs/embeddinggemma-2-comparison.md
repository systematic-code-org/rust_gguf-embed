# EmbeddingGemma 2 against embeddinggemma-300m

Measured 2026-12-27 on one machine, text only, Q8_0 files, 40 notes and 40 queries (20 of them "hard").
Episutra uses 128 dimensions today, so 128 is the size to read first.

## 1. What was run

**Machine:** Apple M5 Pro, 18 cores, macOS (Darwin 25.6.0). GPU is the built-in Metal GPU. The
machine was shared with other builds during the runs: the 1-minute load average before each run
was between 15 and 28 (listed per run below). Timings are noisy; see the ranges.

**Model files** (read only, never changed):

| file | size | sha256 |
|---|---|---|
| `embeddinggemma-300m-qat-Q8_0.gguf` (ggml-org/embeddinggemma-300m-qat-q8_0-GGUF) | 328,577,056 bytes (328.6 MB) | `6fa0c02a9c302be6f977521d399b4de3a46310a4f2621ee0063747881b673f67` |
| `embeddinggemma-2-Q8_0.gguf` (ggml-org/embeddinggemma-2-GGUF) | 309,855,456 bytes (309.9 MB) | `2188ac1deca4b77dffefd603c2776a9d76d9d74ec01841392982ebb840b09135` |

MB here is 10^6 bytes.

**Three setups:**

| setup | binary | library | model |
|---|---|---|---|
| `old-300m` | `.bench/compare-old` (sha256 `bdd035221ae594507d755e74865bd69ebc3bc5bef04e611dd525becf989d5f9e`) | gguf-embed `7d0b1b7`, llama-cpp-2 0.1.159 from crates.io, built with the current `compare.rs` and data | 300m |
| `new-300m` | `.bench/compare-new` (sha256 `3c89b154764af05a340ae4132481a630f2cb42bb0f5d04cf8b31f9929e0f792d`) | gguf-embed `2bd03dc`, llama-cpp-rs git `d94c594` (llama.cpp v0.9.0) | 300m |
| `new-eg2` | same binary as `new-300m` | same | EmbeddingGemma 2 |

`new-300m` separates the library change from the model change. The old library cannot load EmbeddingGemma 2.

**Commands** (run from `gguf-embed`, all under `cargo-slot --all`, 3 rounds):

```
cargo build --release --example compare                      # new binary
.bench/run.sh                                                 # 18 runs
  each run: /usr/bin/time -l <binary> run --model <file> --label <setup> --gpu <auto|cpu> --dump .bench/<setup>-<device>.json
  order: round 1 old, new-300m, new-eg2; round 2 reversed; round 3 new-300m, old, new-eg2; device auto then cpu
.bench/compare-new cosine .bench/old-300m-auto.json .bench/new-300m-auto.json
.bench/compare-new cosine .bench/old-300m-cpu.json  .bench/new-300m-cpu.json
```

Every run wrote one JSON line to `.bench/results.jsonl` (18 lines). Each run's `/usr/bin/time -l` output is
in `.bench/<setup>-<device>-<round>.log`. The loads before every run are in `.bench/load.log`.

**CPU runs use 4 threads.** `ctx_params` sets the thread count to the core count, capped at 4 (on this
machine that is 4). The device is checked in every run: GPU runs show `offloaded 25/25 layers to GPU`,
CPU runs show `offloaded 0/25 layers to GPU`.

**Scores do not depend on load.** The 3 rounds gave identical scores for every setup and device.

## 2. Speed and memory

Medians of 3 runs. A range is given where the 3 values differ by more than a third of the median.
"Load" is the 1-minute load average when the run started.

**CPU, 4 threads (the clearest table; this is the number for CPU-only machines):**

| setup | load before runs (r1, r2, r3) | load (ms) | first embed (ms) | short query (ms, median of 20) | 40 notes, one batch (ms) | long text, 509 tokens (ms, median of 20) | peak footprint (MB) | max RSS (MB) |
|---|---|---|---|---|---|---|---|---|
| old-300m | 22.1, 18.5, 26.9 | 463.5 (422.8-684.6) | 8.3 (7.1-10.7) | 6.8 (6.0-9.1) | 389.1 (342.3-610.5) | 245.5 (218.1-1287.5) | 982 (979-983) | 1343 |
| new-300m | 22.1, 15.7, 28.4 | 384.8 (283.8-412.4) | 6.6 | 7.8 (5.0-7.9) | 401.1 (315.9-892.1) | 230.0 (195.9-851.2) | 493 (491-497) | 811 |
| new-eg2 | 21.9, 17.2, 24.0 | 304.7 | 12.8 | 18.3 | 1184.1 | 629.3 | 400 (400-413) | 717 |

**GPU (Metal, auto):**

| setup | load before runs (r1, r2, r3) | load (ms) | first embed (ms) | short query (ms) | 40 notes, one batch (ms) | long text (ms) | peak footprint (MB) | max RSS (MB) |
|---|---|---|---|---|---|---|---|---|
| old-300m | 20.8, 17.2, 28.4 | 286.5 (178.5-328.5) | 15.8 | 6.0 | 43.2 | 17.3 | 704 (703-704) | 999 |
| new-300m | 20.8, 18.5, 28.1 | 190.0 (131.1-3073.3) | 11.8 | 6.0 | 45.7 | 15.5 | 182 (179-189) | 487 |
| new-eg2 | 22.1, 18.5, 28.4 | 259.9 (207.1-340.3) | 13.7 | 8.6 | 63.4 | 23.3 | 246 (246-247) | 521 |

Things to read from these tables:

- **EmbeddingGemma 2 on CPU is about 2.7 to 3 times slower than the 300m** on the same library: 40 notes
  1184 ms against 401 ms, the long text 629 ms against 230 ms, a short query 18 ms against 8 ms.
  On GPU it is about 1.4 times slower for the 40 notes (63 ms against 46 ms).
- **Memory on CPU is lower for EmbeddingGemma 2** (400 MB footprint against 493 MB for the 300m, same library).
  The file itself is smaller (309.9 MB against 328.6 MB).
- **The old and new library differ a lot on GPU memory for the same 300m file**: footprint 704 MB against 182 MB.
  I measured it but did not find the cause. Do not read it as a library speed difference: the batch timings are about equal.
- The first GPU load of the new 300m file in round 1 took 3073 ms; every other GPU load was under 340 ms.
  The median is kept, and the range shows it.
- The CPU long-text time for the old library in round 2 (1287 ms against 218 ms and 245 ms in the other rounds) is
  the same kind of outlier: the machine was busy. Trust the median and the range together.

## 3. Quality: hit@1 / hit@3 (MRR)

Each cell: correct note ranked first / ranked in the top 3 (out of the group's queries), and mean reciprocal rank.
Groups: plain 8 queries, language 6, code 6, hard 20; all 40. Vectors are cut to the size, then length 1.

**CPU runs** (the GPU runs for the 300m are identical; GPU differences for EmbeddingGemma 2 are given after the table).

| setup | size | all | plain | language | code | hard |
|---|---|---|---|---|---|---|
| old-300m / new-300m | 128 | 32/38 (0.869) | 8/8 (1.000) | 6/6 (1.000) | 4/5 (0.746) | 14/19 (0.815) |
| old-300m / new-300m | 256 | 36/39 (0.939) | 8/8 (1.000) | 6/6 (1.000) | 5/5 (0.846) | 17/20 (0.925) |
| old-300m / new-300m | 768 | 37/39 (0.951) | 8/8 (1.000) | 6/6 (1.000) | 5/5 (0.843) | 18/20 (0.950) |
| new-eg2 | 128 | 31/36 (0.835) | 7/8 (0.917) | 6/6 (1.000) | 5/5 (0.861) | 13/17 (0.745) |
| new-eg2 | 256 | 36/38 (0.930) | 8/8 (1.000) | 6/6 (1.000) | 5/5 (0.854) | 17/19 (0.904) |
| new-eg2 | 768 | 35/39 (0.927) | 8/8 (1.000) | 6/6 (1.000) | 5/6 (0.917) | 16/19 (0.879) |

**EmbeddingGemma 2 on GPU** differs from its CPU run only in MRR at 128 dimensions: all 31/36 (MRR 0.840 against 0.835 on CPU),
plain 7/8 (MRR 0.938 against 0.917), code 5/5 (MRR 0.867 against 0.861). Every hit count and every other MRR is the same as on CPU. The GPU and CPU vectors are close but not identical (see the cosine line in section 5).

Hit counts are scored by the library (`compare`), and I cross-checked hit@1 for every row with a separate
ranking of the dumped vectors. They agree. hit@3 and the per-group MRR come from that separate ranking.

## 4. Every missed query (CPU runs)

Format: query, the note that should rank first, the note that ranked first.

**300m (old and new library give the same misses):**

- 128 (8 misses): "wait until the user stops typing before calling a function" (n31 → n36); "which folders are eating my disk space" (n35 → n31); "can the owner of my flat charge me that much extra" (n13 → n22); "stop grinding my teeth while asleep" (n11 → n10); "my fingers cannot hold all the strings down" (n25 → n07); "when must the vehicle get its safety check" (n14 → n22); "how to stay focused on hard thinking" (n21 → n06); "why does every code change reinstall all my libraries in the image" (n38 → n23).
- 256 (4 misses): "which folders are eating my disk space" (n35 → n12); "stop grinding my teeth while asleep" (n11 → n10); "could we get our files back if the house burned down" (n16 → n12); "how would relatives get into our logins in a crisis" (n17 → n15).
- 768 (3 misses): "which folders are eating my disk space" (n35 → n17); "stop grinding my teeth while asleep" (n11 → n10); "where to sleep and which trains to take in Asia" (n18 → n10).

**EmbeddingGemma 2 (CPU):**

- 128 (9 misses): "the internet keeps cutting out in one room" (n15 → n39); "which folders are eating my disk space" (n35 → n39); "stop grinding my teeth while asleep" (n11 → n07); "could we get our files back if the house burned down" (n16 → n13); "how would relatives get into our logins in a crisis" (n17 → n16); "why am I always tired when the alarm goes off" (n10 → n35); "stars look blurry and doubled through the lens" (n24 → n07); "how to stay focused on hard thinking" (n21 → n35); "where to sleep and which trains to take in Asia" (n18 → n10).
- 256 (4 misses): "which folders are eating my disk space" (n35 → n16); "could we get our files back if the house burned down" (n16 → n17); "where to sleep and which trains to take in Asia" (n18 → n10); "why does every code change reinstall all my libraries in the image" (n38 → n36).
- 768 (5 misses): "which folders are eating my disk space" (n35 → n16); "could we get our files back if the house burned down" (n16 → n12); "stars look blurry and doubled through the lens" (n24 → n33); "where to sleep and which trains to take in Asia" (n18 → n10); "why does every code change reinstall all my libraries in the image" (n38 → n36).

## 5. Old library against new library, same 300m file

Cosine between the 80 vectors (40 notes, 40 queries, 768 wide) from `old-300m` and `new-300m`:

- GPU: `min=0.999998 mean=1.000000 n=80`
- CPU: `min=0.999999 mean=1.000000 n=80`

For reference, the same old binary on GPU against its own CPU run: `min=0.999818 mean=0.999931 n=80`.

So the library change did not alter the 300m vectors in any way that matters.

**Format name.** The runs in this document were made with `embedding_gemma::FORMAT` = `labels-1`. The code has since
moved to `labels-2` (commit `40ff060`): a text longer than `n_ctx` now keeps its end-of-text token. That changes only the
vectors of texts longer than `n_ctx` (2048 by default). No text in this set is that long, so the numbers hold for `labels-2`.
Checked with `count_tokens` on each model's tokenizer: the longest note is 92 tokens, the longest query 21, and the long
timing text 509; all are under 2048. Vectors named `labels-1` must not be mixed with `labels-2` vectors.

## 6. Token boundaries

`tests/token_boundaries.rs`: 13 lengths, 127 to 2049 tokens (127, 128, 129, 255, 256, 257, 511, 512, 513, 1025, 2047, 2048, 2049).
Four tests per model. Run on the branch head `c5055ce` (with `labels-2`), with output printed so
the cosines can be read: `GGUF=<model> cargo test --release --test token_boundaries -- --ignored --test-threads=1 --nocapture`.
The CPU-against-GPU test now asserts that the build has a GPU.

Lowest cosine in each test (all 13 lengths, all 4 tests):

| test | EmbeddingGemma 2 | 300m |
|---|---|---|
| CPU against GPU (13 lengths) | 0.999923 (2047 tokens) | 0.999627 (255 tokens) |
| batch against alone (13 lengths × 3 texts × 2 devices) | 0.999930 (1025 tokens) | 0.999916 (1025 tokens) |
| batch totals (128/128, 128/129, 256/256, 256/257; 2 texts × 2 devices) | 1.000000 | 1.000000 |

At the two lengths over the default `n_ctx` (2048 → 2049 tokens, the end token kept by `labels-2`), CPU against GPU is
0.999940 (EmbeddingGemma 2) and 0.999950 (300m). Every test passes for both models. Threshold 0.999; nothing was lowered.

## 7. Limits

- 40 queries (20 of them hard). With this few, a difference of 1 or 2 hits is noise.
- Text only. Images and audio are not tried.
- Not checked against Google's own Python model. The prompts are the ones in the model card.
- Q8_0 files only. No other quantisation was tried.
- One machine: an Apple M5 Pro. **An M5 Pro's CPU speed does not transfer to a 4-core hub or an Intel Mac.** The CPU numbers above are a measurement on this chip, with 4 threads, and say nothing about a slower or smaller CPU.
- **Intel and Linux builds were not tried.**
- Code queries are written with the search prompt, not the code-retrieval prompt.
- Long-text timing uses one text of 509 tokens. All texts in the set are under 2048 tokens: the longest note is 92 tokens, the longest query 21 tokens (counted with each model's tokenizer).

## 8. What the numbers say

- At 128 dimensions (Episutra's size), EmbeddingGemma 2 gets 31 of 40 first places against 32 for the 300m (MRR 0.835 against 0.869). On the 20 hard queries it is 13 against 14. Within noise.
- At 256 the two are level (36 against 36 first places); at 768 EmbeddingGemma 2 is 35 against 37 (MRR 0.927 against 0.951).
- On code queries EmbeddingGemma 2 is better at 128 (5 of 6 against 4 of 6 first places).
- On CPU with 4 threads EmbeddingGemma 2 is about 3 times slower per batch than the 300m (1184 ms against 401 ms for 40 notes); on GPU about 1.4 times slower (63 ms against 46 ms).
- Library change: same vectors for the 300m model (cosine at least 0.999998 on GPU, 0.999999 on CPU).

## 9. Run it on your own machine

**Exact commit:** the measured binary was built from `gguf-embed` at `2bd03dc` (library and example) on branch `embeddinggemma-2`. Commits after it change `FORMAT` to `labels-2` (`40ff060`, see section 5) and add tests, but do not change the numbers above. For a fresh run, use the branch head. The git pin is `llama-cpp-rs` at `d94c59486926bfbaa2e7ebfcf142fcfc3be24ede`, set in `Cargo.toml`.

**Build** (needs network the first time; llama.cpp is compiled, takes a few minutes):

```
cd <path to gguf-embed>
cargo build --release --example compare
```

The binary is at `<target dir>/release/examples/compare`. (`cargo metadata --no-deps` prints the target dir.)

**Run one setup** (placeholder paths; pick one model file):

```
<target dir>/release/examples/compare run \
  --model <path to embeddinggemma-2-Q8_0.gguf>  \
  --label eg2 --gpu auto --dump <out dir>/eg2-auto.json
<target dir>/release/examples/compare run \
  --model <path to embeddinggemma-300m-qat-Q8_0.gguf> \
  --label 300m --gpu cpu --dump <out dir>/300m-cpu.json
```

`--gpu auto` lets llama.cpp put layers on the GPU; `--gpu cpu` forces CPU. The `--dump` file holds the vectors, so the two runs can be compared:

```
<target dir>/release/examples/compare cosine <out dir>/eg2-auto.json <out dir>/300m-cpu.json
```

Run the timings on an idle machine, and run each setup at least 3 times.

**Reading the output:** the run prints one JSON line to stdout (the log goes to stderr). Its fields:

- `label`, `gpu`, `device`: which setup and which device ran (`device` is `gpu` or `cpu`, from the load log; check `device_evidence`, which shows `offloaded N/M layers to GPU`).
- `load_ms`: loading the file. `first_embed_ms`: the first embed after loading (includes GPU shader compile).
- `batch40_ms`: 40 notes in one batch. `short_ms`: median of 20 single queries. `long_tokens`, `long_ms`: the long text and its median time.
- `scores`: one entry per size (128, 256, 768): `hit1`, `hit3`, `mrr` out of 40, `groups` (hit@1 and count per group), `misses` (query, wanted note, got note).

Memory is not in the JSON. Use `/usr/bin/time -l <binary> run ...` (macOS) and read `maximum resident set size` and `peak memory footprint`.

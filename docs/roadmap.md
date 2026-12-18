# Roadmap

## Where we are

- **Phase 0** — GGUF→UKJ conversion, `.subs`, `inspect`/`verify`, native CPU
  inference, world router, `p_p` densities and operators.
- **Phase 1** — integrity and rollback, public benchmarks, OpenAI-compatible
  server with embedded GUI and world editor, AppImage/`.exe` packaging.
- **Phase 2** — sharding v2, multi-model serving, documentation and web source.
- **gpt-oss-20b** — end-to-end support (24 blocks, GQA 64/8, attention sinks,
  alternating sliding window, top-4 MoE, YaRN RoPE, harmony chat). It runs, but
  slowly.

Measured on the reference laptop (Ryzen 7 5825U, 8C/16T, 13 GB RAM, DDR4):

| Runtime | Model | Decode | Prefill | Peak RSS |
|---|---|---:|---:|---:|
| Cabrita (`p8_p`) | gpt-oss-20b Q4_K_S | 0.78–0.91 tok/s | 75–88 s / 71 tok | 1.24 GB |
| llama.cpp b12900 (8 threads) | same GGUF | 11.1–11.4 tok/s | 35–38 tok/s | 11.8–11.9 GB |

The gap is the engine, not the model: llama.cpp uses almost all RAM to keep the
weights resident; Cabrita streams each layer and releases it with
`MADV_DONTNEED`, which is why it fits in 1.2 GB and why it is ~12× slower.

## Phase 3 — “gpt-oss usable”

**Goal:** make Cabrita interactive on this laptop without giving up its low-RAM
identity. Target: **≥6 tok/s decode with ≤6 GB RSS**, stretch **10–12 tok/s**
with a bounded expert cache; prefill of a 71-token prompt **<15 s**.

| ID | Front | Deliverable | Done when |
|---|---|---|---|
| F3.1 | Numerical parity | Compare logits, top-1 tokens and perplexity against llama.cpp on a fixed prompt at temperature 0; fix every deviation | Same top-1 on the vast majority of tokens and perplexity within ~1%; golden regression test · **estado:** ids idénticos, top-1 100 % a 175 y 256 tokens (91,7 % a 512), Δlogprob 0,016–0,046; PPL **8,6343 vs 8,6378 (−0,04 %)** puntuando la misma ventana que el maestro (`--skip-first ctx/2`, ver `docs/fase3-paridad-y-gemv.md`); harness con `--ids-file` y `CABRITA_PPL_TRACE` |
| F3.2 | Quantized GEMV | Fused dequantize+dot for Q4_K/Q5_0/Q5_1/Q8_0/MXFP4 with AVX2+FMA, no `f32` temporary per block; bounded LRU expert cache (2–4 GB) instead of dropping every layer | ≥6 tok/s decode at ≤6 GB RSS; no regression in the parity test · **estado:** kernels f32 e **int8 (dot entero)** y caché LRU hechos: 1,15 → **5,95–6,03 tok/s** con 4 GB de caché y 5,20 GB de RSS (4,17 tok/s en streaming con 1,16 GB); microbanco Q4_K 29, Q5_0 23, Q8_0 34, MXFP4 16,6 GB/s; falta margen para 10–12 tok/s (precarga de expertos o más RAM) |
| F3.3 | Batched prefill | Process the prompt layer by layer (GEMM) instead of calling the token forward once per token | 71-token prefill <15 s; same output as the sequential path · **estado:** hecho — GEMM por lotes, expertos agrupados y MXFP4 decodificado una vez por fila: prefill **15,4–16,3 → 5,4–6,4 s** con 5,21 GB de RSS (5,4 s / 3,23 GB con caché 2 GB); top-5 y Δlogit idénticos, PPL 8,6343 sin cambio; `CABRITA_NO_BATCH_PREFILL=1` para volver al camino secuencial |
| F3.4 | Multi-world converter | The converter captures **all** world taxonomies, not one: embed a `worlds` array in the `.ukj` header, with architecture and checksum; `inspect` lists them; runtime loads them from the container and still accepts external JSON for compatibility | A `.ukj` converted with `--worlds-dir` carries every taxonomy; `chat`/`serve` work with no external `worlds/*.json` · **estado:** hecho — array `worlds` en la cabecera con checksum canónico, `--worlds`/`--worlds-dir` en el conversor, `inspect`/`verify` validan y el runtime prioriza `--worlds` > embebido > `worlds/<arch>.json` |
| F3.5 | Ollama-style CLI | `cabrita run <model>` with per-architecture presets, plus `list`, `pull`, `ps`, `serve`; model registry with aliases and the best config chosen automatically | `cabrita run gpt-oss-20b` starts a chat with no extra flags; `cabrita list` shows local models |
| F3.6 | Desktop app + server UI | AppImage/`.exe` with a visual model library, download, chat, settings and world editor; the same UI is served by `cabrita serve` | A user can install, pick a model, chat and edit worlds without a terminal; packaging smoke test per OS |
| F3.7 | World editor: selective pruning | Show each world's experts, compute the experts **predominant** in that world (high activation, low overlap with other worlds), prune only those on a copy, and re-run perplexity/QA before/after; never delete shared experts or the whole world by default | Pruning a world reduces its footprint while the base model keeps its QA/perplexity within the agreed margin; backup and rollback tested |
| F3.8 | 64B @ 23 tok/s study | Measure the bandwidth ceiling and state the conditions under which a 64B model can reach 23 tok/s, or reject the target | A short report with numbers; no implementation promise until the ceiling is proven |

## Phase 4 — “≤2 GB and 8 tok/s, then other hardware”

**Constraint set by the user (2026-12-06):** holding 20+ GB of RAM is not
viable on the reference laptop, so the “more expert cache” route is closed.
Phase 4 must reach **8 tok/s without exceeding 2 GB**, after all Phase 3
milestones, and then open the engine to NVIDIA and to MoE-specific formats so
anyone can run it. **Quality is not negotiable:** no cut that changes the model
(top-2 routing, experts at 2 bit, quantized KV) is accepted for speed.

### The accounting trap that decides this phase

Today's “4.17 tok/s with 1.16 GB RSS” is not a 1.16 GB workload. On this
machine, right after a run, `/proc/meminfo` reports **`Cached: 10.66 GB`**: Linux
keeps the 11 GB `.ukj` in the page cache, and the process only counts as RSS the
pages it touches. Measured as *total RAM*, streaming is ~11 GB, not 1.2 GB.

So a real 2 GB cap means the page cache cannot hold the model either, and the
missing weights come from the SSD every token. With expert traffic of 1.27 GB
per token and an NVMe at ~2.5–3 GB/s, the ceiling is **~2–2.5 tok/s**, not 8.

| Reading of “2 GB” | Weight traffic per token | Realistic ceiling |
|---|---|---:|
| Process RSS only, page cache free to hold the model | ~0 (all resident in cache) | 6+ tok/s (what we measure now) |
| Total RAM, page cache included | ~1.27 GB from SSD | ~2–2.5 tok/s |
| Total RAM, with a 2 GB resident working set | ~0.3 GB from SSD | ~4–6 tok/s |

**Honest position:** with quality untouched and 2 GB of *total* RAM, 8 tok/s is
not reachable on this laptop for gpt-oss-20b. The levers that raise speed
without touching quality are limited to: faster kernels (microbench already
shows Q4_K at 29 GB/s vs 13.7 GB/s sustained), overlapped I/O prefetch, and
**speculative decoding** with a small draft model, which is mathematically
lossless and can multiply tokens per weight pass.

The lever is not bandwidth alone, it is **bytes moved per token**. Today a token
touches ~2.29 GB (1.27 GB experts + 0.40 GB attention + 0.615 GB `output.weight`
Q8_0) and 6 tok/s means the engine already sustains ~13.7 GB/s. At that same
throughput, ~1.2 GB per token would give ~11 tok/s; the cap of 8 tok/s is
comfortable if the working set fits in RAM, because then nothing is re-read
from disk.

Where the bytes can go without changing the maths of attention:

| Tensor group | Today | Candidate | Bytes saved |
|---|---|---:|---:|
| Experts (top-4 of 32) | 1.27 GB | top-2, or top-4 at Q2/IQ2 | 0.6–0.9 GB |
| `output.weight` | 0.615 GB (Q8_0) | Q4_K / Q5_0 | ~0.3 GB |
| Attention / KV | 0.40 GB | Q4 on the projections, KV as today | ~0.2 GB |

**Rejected cuts (not available under the no-quality rule):** top-2 experts,
experts at Q2/IQ2, `output.weight` at Q4, quantized KV. Each one saves 0.2–0.9
GB per token and each one changes the output, so it is out. There is no “within
1 %” gate any more: the gate is identity.

| ID | Front | Deliverable | Done when |
|---|---|---|---|
| F4.1 | Byte budget profile | Per-tensor, per-token byte accounting with a hard `--ram-budget` ceiling that counts resident pages *and* the file's page cache; the engine refuses a config that cannot fit | A report that says exactly where the 2.29 GB go; budget enforced at load time; `Cached` measured too, not only RSS |
| F4.2 | Extreme optimization, quality intact | Faster quantized kernels (target 20–29 GB/s, the microbench ceiling), overlapped `mmap` prefetch, and **speculative decoding** with a small draft model; no change to the maths | Higher tok/s with **identical** output to the current engine (PPL 8,6343 and top-1 unchanged, not merely within 1 %); a cut that changes the model is rejected |
| F4.3 | Extreme mmap and I/O | `mmap` + `MADV_WILLNEED`/`MADV_SEQUENTIAL` prefetch of the next layer, optional `io_uring`, page-cache aware eviction, no per-layer `DONTNEED` thrash | Measured ceiling at 2 GB **total** RAM, reported as such; no OOM, no swap |
| F4.4 | Vulkan backend, honest scope | Keep and finish the Vulkan path for machines with a real GPU; state plainly that on the Vega 8 iGPU it shares the same DDR4 bus and adds no bandwidth | Measured on iGPU (no regression vs CPU) and documented as an accelerator for dGPU hosts, not a RAM fix |
| F4.5 | NVIDIA / CUDA backend | CUDA kernels for the same quantized blocks, VRAM budget and CPU fallback per layer | gpt-oss-20b runs on a CUDA host with the same output as CPU; install doc and CI job |
| F4.6 | MoE-specific formats | Import and store MoE-native layouts: per-expert quant, per-expert offsets, mixed quant by tensor role, and the GGUF MoE variants llama.cpp ships | A converter round-trip of a mixed-quant MoE GGUF keeps `verify` OK and parity within gate; documented in the format spec |

## Phase 5 — “UKJ as an architecture container”

**Decision (user, 2026-12-06):** do not trade quality, RAM or speed against each
other. Instead let **UKJ carry architectures that were designed for this
budget**, using more subparameters, the `.subs` map and tics, and eventually an
autonomous architecture-creator agent that proposes new designs without
depending on any external program.

This is the only route that satisfies all three constraints at once, because the
limit is architectural: gpt-oss-20b Q4_K_S needs 2.29 GB of weights per token by
construction. No kernel trick makes that fit in 2 GB; a different architecture
can.

| ID | Front | Deliverable | Done when |
|---|---|---|---|
| F5.1 | Architecture manifest in the header | Declare per layer: width, routing (top-k, shared experts), attention type, quant per role, and the **active bytes per token** implied by the manifest | `inspect` prints the architecture and its computed active-byte budget; a `.ukj` that cannot meet a declared budget is refused |
| F5.2 | Finer `p_p` where it pays | Per-subtree density that follows the architecture (expert slabs at high `p`, dense tensors at low `p`), with the cost of the index measured | Same payload bytes and same output; `verify` OK; load latency reported per density |
| F5.3 | `.subs` v2 as an execution map | Subparameter map carries role, routing affinity and load order, so the runtime can prefetch the next expert slab without scanning | Done: chat and serve run from `.subs` alone with bit-identical logits and no full scan. F5.3.b (ISS-43): embedded header parsed once removes the load regression (no-hash load +2.8 ms vs `.ukj`, p=0.759; old +22.5 ms, n=9); per-layer slab prefetch with 64 MB decimal budget per layer (capped at half the layer) stays opt-in because neither real route (hash warms page cache) nor cold prefill shows a significant gain (p=0.768); [results](https://github.com/unoangel27-oss/Cabrita/blob/main/benchmarks/results/f53b_subs_prefetch.json) |
| F5.4 | Tics as architecture control | Tics that steer routing and budget: cap active experts, freeze a subtree, switch layer groups on and off under a RAM budget | Done (ISS-40): `cap-experts`, `freeze-subtree` y `layer-group` validados contra `.subs` v2 y F5.2, reversibles bit a bit y sin tocar pesos; medido en OLMoE q2_k (RSS 1377 → 568 MB con cap=1 y → 722 MB apagando el grupo 0 de 2; [results](https://github.com/unoangel27-oss/Cabrita/blob/main/benchmarks/results/tics_control.json)) |
| F5.5 | Architecture schema + validator | A machine-readable schema (JSON) for a UKJ architecture, a validator, and a quality gate (perplexity, top-1, task suite) that any generator must pass | Done (ISS-41): declarative mirror [`docs/schema/architecture-manifest.schema.json`](schema/architecture-manifest.schema.json) kept in sync with the normative Rust validator (`cabrita schema`, 14 stable codes 001/101–106/201–207) plus the quality gate `cabrita gate` (schema → perplexity → top-1 vs master → task suite, binary verdict, exit 0/1/2). The real gpt-oss-20b candidate validates (1399 checks, 2 296 974 780 B/token declared = computed) and the gate accepts/rejects with numbers in [results](https://github.com/unoangel27-oss/Cabrita/blob/main/benchmarks/results/schema_gate.json). Reported divergence: the spec says `p1_p`…`p8_p` but F5.2 also accepts `p_p`/`p9_p`…`p12_p`; the validator refuses non-canonical codes (103) |
| F5.6 | Candidate architecture benchmark | Script that takes a manifest plus weights, builds a `.ukj`, and reports tok/s, RSS, active bytes and quality in one table | Done (ISS-42): `cabrita banco` builds one `.ukj` per candidate (payload copied byte for byte, manifest injected as `architecture`) and evaluates all of them on the same corpus and hardware, reusing `gate` (F5.5) for quality and `bench` (F5.4) for tok/s/RSS/Cached with n=3 median + range; table + `--json` with the exact command, environment and rows; exits 0/1/2/3 (accepted / rejected / usage-IO-build / RAM ceiling). Real 2-candidate bank on OLMoE q2_k (2.31 vs 2.42 tok/s, ranges overlap → no measurable difference) plus the three rejections in [results](https://github.com/unoangel27-oss/Cabrita/blob/main/benchmarks/results/candidate_bank.json); 4 integration + 6 unit tests |
| F5.7 | CLI with integrated tools | One command (`cabrita tools <modelo> --prompt "..."`) exposing bounded local tools to the model and running prompt → tool call → tool → final answer with no external config, service or API key | Done (ISS-44): 4 tools (`leer_fichero`, `listar_directorio`, `calcular`, `inspeccionar_ukj`) confined to the working directory, harmony and tag protocols, `--list-tools`, REPL, `--json` and exit 2 for usage/protocol errors; real gpt-oss-20b loops in [results](https://github.com/unoangel27-oss/Cabrita/blob/main/benchmarks/results/f57_tools_cli.json) (2 turns, 46.22 % and `struct Error`); details in [fase5-cli-tools-integradas.md](fase5-cli-tools-integradas.md) |

**Honest position on the creator agent:** generating a *format* is engineering;
generating an *architecture that beats gpt-oss-20b at equal quality* is
research. The realistic first win is distillation or routing changes that keep
quality on a defined task suite while cutting active bytes to ~1.2–1.5 GB, which
is what makes 8 tok/s at ≤2 GB physically possible. F5.5–F5.6 exist so that any
proposal, human or agent, is measured instead of believed.

## Order

1. **F3.1** and **F3.2** in parallel: correctness and the kernel share the same
   quantized blocks.
2. **F3.3** after F3.1: batching changes the numerical path and needs the parity
   harness.
3. **F3.4** independent; it can run in parallel with F3.2.
4. **F3.5–F3.7** after F3.2, because the GUI and the editor must not ship on top
   of a 1 tok/s engine.
5. **F3.8** as a short research spike now, before promising the 64B figure.
6. **F4.1–F4.3** after Phase 3 closes: budget, lossless optimization, extreme mmap.
   These measure the real ceiling; they do not promise 8 tok/s at 2 GB.
7. **F5.1–F5.4** as soon as F4.1 exists: the container must be able to describe
   the architecture that the budget needs, before anyone writes a generator.
8. **F5.5–F5.6** before any architecture-creator agent: a schema, a validator and
   a benchmark, so proposals are measured and never believed.
9. **F4.4–F4.6** after the 2 GB target holds on this laptop: other hardware and
   MoE-native formats, so a user with an NVIDIA card does not need this laptop's
   constraints.

## The 8 tok/s / 2 GB target

```
8 tok/s × active bytes per token ≤ ~14 GB/s  →  ≤ 1.7 GB active per token
```

and, for the working set to stay resident inside 2 GB of **total** RAM, the same
weights must be ≤~1.5 GB with KV, activations and buffers on top — impossible
without cutting quality. So the honest statement is: **speed is whatever the
lossless optimizations give inside 2 GB**, and that number is measured, not
promised. Quality first, RAM second, speed third.

**Vulkan does not change this on the reference laptop.** The Ryzen 7 5825U has
a Vega 8 iGPU that shares the same DDR4 bus; it can take work off the cores, but
it cannot add bandwidth, which is the limit. Vulkan and CUDA matter for hosts
that bring their own VRAM.


## The 64B / 23 tok/s target

The reference laptop has 13 GB of RAM and roughly **35–40 GB/s** of practical
memory bandwidth. At 23 tok/s, the ceiling is:

```
23 tok/s × active bytes per token ≤ 40 GB/s  →  ≤ 1.7 GB active per token
```

That is ~3.4B active parameters at 4-bit or ~6.8B at 2-bit. A **dense 64B** at
4-bit is ~36 GB and would need ~830 GB/s at 23 tok/s: impossible on this
machine, and llama.cpp cannot do it either. The target only makes sense for a
**very sparse 64B MoE** (≤3B active) at ≤2-bit, and even then the total weights
(16–32 GB) do not fit in RAM, so disk streaming would dominate.

**Honest position:** 23 tok/s is a north star for sparse models, not a promise
for 64B dense models. The first real milestone was 10–12 tok/s on gpt-oss-20b;
the user replaced it with **8 tok/s at ≤2 GB RSS** (Phase 4), which is stricter
in RAM and looser in speed, and is the target the engine is now built around.

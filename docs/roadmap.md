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
| F3.3 | Batched prefill | Process the prompt layer by layer (GEMM) instead of calling the token forward once per token | 71-token prefill <15 s; same output as the sequential path |
| F3.4 | Multi-world converter | The converter captures **all** world taxonomies, not one: embed a `worlds` array in the `.ukj` header, with architecture and checksum; `inspect` lists them; runtime loads them from the container and still accepts external JSON for compatibility | A `.ukj` converted with `--worlds-dir` carries every taxonomy; `chat`/`serve` work with no external `worlds/*.json` · **estado:** hecho — array `worlds` en la cabecera con checksum canónico, `--worlds`/`--worlds-dir` en el conversor, `inspect`/`verify` validan y el runtime prioriza `--worlds` > embebido > `worlds/<arch>.json` |
| F3.5 | Ollama-style CLI | `cabrita run <model>` with per-architecture presets, plus `list`, `pull`, `ps`, `serve`; model registry with aliases and the best config chosen automatically | `cabrita run gpt-oss-20b` starts a chat with no extra flags; `cabrita list` shows local models |
| F3.6 | Desktop app + server UI | AppImage/`.exe` with a visual model library, download, chat, settings and world editor; the same UI is served by `cabrita serve` | A user can install, pick a model, chat and edit worlds without a terminal; packaging smoke test per OS |
| F3.7 | World editor: selective pruning | Show each world's experts, compute the experts **predominant** in that world (high activation, low overlap with other worlds), prune only those on a copy, and re-run perplexity/QA before/after; never delete shared experts or the whole world by default | Pruning a world reduces its footprint while the base model keeps its QA/perplexity within the agreed margin; backup and rollback tested |
| F3.8 | 64B @ 23 tok/s study | Measure the bandwidth ceiling and state the conditions under which a 64B model can reach 23 tok/s, or reject the target | A short report with numbers; no implementation promise until the ceiling is proven |

## Order

1. **F3.1** and **F3.2** in parallel: correctness and the kernel share the same
   quantized blocks.
2. **F3.3** after F3.1: batching changes the numerical path and needs the parity
   harness.
3. **F3.4** independent; it can run in parallel with F3.2.
4. **F3.5–F3.7** after F3.2, because the GUI and the editor must not ship on top
   of a 1 tok/s engine.
5. **F3.8** as a short research spike now, before promising the 64B figure.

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
for 64B dense models. The first real milestone is 10–12 tok/s on gpt-oss-20b,
which llama.cpp already proves this hardware can reach.

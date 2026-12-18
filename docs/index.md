# Cabrita

**Cabrita** is the Rust runtime that executes the **UKJ** model format —
*Universal Kernelized Joint-weights*, extension **`.ukj`** — and its ecosystem of
subparameters, routes/worlds, operators and `p_p` quantization.

- **UKJ** is the format: a `.ukj` file = one model. It contains parameters,
  subparameters, routes/worlds, operators, densities and metadata.
- **Cabrita** is the runtime: local, offline, no telemetry, OpenAI-compatible HTTP
  API, MIT license.

!!! warning "Security: what `--api-key` covers"

    With `--api-key`, `/v1/*` **and** `/api/*` require
    `Authorization: Bearer <key>`. Only the GUI (`/`) and `/health` answer
    without a key, and the GUI receives the key so its own calls work. CORS
    headers go only to the instance's own origin (`Origin` must equal
    `scheme://Host`), so a page from another site cannot read the responses
    nor pass the preflight of the POST routes. The default bind address is
    `127.0.0.1`: keep it local.

## Sections

- [UKJ + Cabrita Specification](spec/index.md): identity, files, hierarchy and routes, operators, `p_p` quantization, runtime, decisions and pending.
- [UKJ v1 Format (implementation)](formato-ukj-v1.md): container bytes, checksums, `.subs`, CLI and real results.
- [F5.3: `.subs` v2 as an execution map](fase5-subs-v2-mapa-ejecucion.md): role, routing affinity and load order, standalone execution, measured results.
- [F5.4: tics as architecture control and RAM budget](fase5-tics-control-arquitectura-presupuesto.md): cap experts, freeze a subtree, switch layer groups, decimal budget, reversibility and measured RSS savings.
- [F5.5: architecture schema, validator and quality gate](fase5-schema-validador-puerta-calidad.md): JSON Schema mirror, 14 stable error codes, perplexity/top-1/task gate with a binary verdict.
- [F5.6: candidate architecture bank](fase5-banco-arquitecturas-candidatas.md): `cabrita banco` builds a `.ukj` per candidate and compares them in one table (tok/s median+range, RSS, Cached, bytes/token, gate quality) on the same corpus and hardware.
- [F5.7: CLI with integrated tools](fase5-cli-tools-integradas.md): `cabrita tools <modelo> --prompt "..."` runs prompt → model tool call → local tool → final answer with four confined tools (`leer_fichero`, `listar_directorio`, `calcular`, `inspeccionar_ukj`), harmony and tag protocols, no external services or API keys; real gpt-oss-20b evidence.

## Status

!!! success "Spec v1 approved by the user (2026-11-23)"

    - [x] Approval of the official `p1_p` definition (D54) — §4.1 closed.
    - [x] Confirmation of the `.subs` reading (§1).
    - [x] Degradation threshold above `p8_p` (D55) — set by F1.2: same perplexity and QA up to `p12_p`, so `p9_p`–`p12_p` stay experimental by cost.

    The review is still pending before publishing.

!!! info "Phase 0 prototype (2026-11-23)"

    - [x] GGUF→UKJ conversion, `.subs`, `inspect` and `verify`.
    - [x] Native inference without llama.cpp: prefill, decode, streaming, system prompt and metrics (tokens/s, RAM, latency, TTFT).
    - [x] Router of 8 worlds (95.8% held-out) and loading only activated routes: `chat` routes by default (`Code 88% · 16 experts per layer`, RSS 819 MB); `--world` forces a world.
    - [x] Densities `p1_p`, `p3_p` and `p5_p` converted, loaded and executed.
    - [x] Tics (2/s normal, 20/s anomalous) and `stop-subparameter` with hot offload and audit visible in `cabrita inspect --log`.
    - [x] `continue parameter` (definition 46): irregular parameters split into independent parameters and reassembled on load.

    The review is still pending before publishing.

!!! info "Phase 1 (2026-11-25)"

    - [x] ISS-14 — integrity: corruption and truncation detection, atomic checkpoints with rollback, `world backup|restore|retrain` with a SHA-256 manifest.
    - [x] ISS-15 — public benchmarks: `eval perplexity|qa`, the `p1_p`…`p12_p` degradation experiment (identical quality; D55 sets `p8_p` as the ceiling) and the full conversions of `p1_p`…`p8_p`, which share the payload byte for byte. Resolution of the published figures: perplexity over **160 tokens** (corpus of **798 bytes**) and QA over **10 questions** (80.0% = **8/10**; one answer = **10 pp**).
    - [x] ISS-16 — OpenAI-compatible server with embedded GUI and world editor, HTTPS and API key; Linux AppImage and Windows `.exe` builds. `dist/cabrita.exe` was **never executed**: it is validated only as a PE32+ binary, because the machine has no Windows and no Wine.

!!! warning "Router percentage ≠ model quality"

    The `89%` published in the videos is the **router's confidence for the prompt `rust error`** (world `codigo`), not a quality metric. It is reproducible with `cabrita route --text "rust error"` → `codigo 89.0%`. The model-level figure is the held-out accuracy of 95.8%.

!!! info "gpt-oss-20b (2026-11-30)"

    - [x] `gpt-oss` architecture detected from the header: 24 blocks, GQA 64/8, attention sinks, alternating sliding window 128, top-4 MoE with biased router and clipped activation, YaRN RoPE (32/4096), harmony chat with `final`-channel filtering.
    - [x] `p1_p`, `p8_p` and `p12_p` converted and exercised with real chat; `p_p` does not requantize, so the payload is identical across densities. Measured on CPU: 1.02–1.10 tok/s decode for `p1_p`, 0.78–0.91 for `p8_p` and 0.88 for `p12_p` (spread is load/noise, the arithmetic is identical), ~1.24 GB peak RSS and 70–88 s prefill for a 71-token prompt. A 256-token Spanish prompt on `p8_p` returned a complete four-line poem and stopped at eos.
    - [x] Streaming per block: each layer's experts are released with `MADV_DONTNEED`, keeping peak RSS around 1.2 GB for an 11 GB model. Optional bounded LRU expert cache (`--expert-cache-mb`, default 3 GB) keeps the hot experts resident instead.
    - [x] Phase 3 so far: AVX2+FMA fused quantized GEMV for Q4_K/Q5_0/Q5_1/Q8_0/MXFP4, now with **integer (q8) activation dots** (decode **1.15 → 5.95–6.03 tok/s** at 5.2 GB RSS (4.2 tok/s at 1.16 GB)); **batched prefill** (GEMM, experts grouped, MXFP4 decoded once per row) cutting a 65-token prompt from **15.4–16.3 s to 5.4–6.4 s** with identical top-5 and logits; the o200k pre-tokenizer fix that makes Cabrita produce the **same token ids as llama.cpp**; and **perplexity parity: 8.6343 vs 8.6378 (−0.04 %)** once both engines score the same window (`--skip-first ctx/2`, llama-perplexity skips the first half of every chunk). Parity harness in `benchmarks/parity/compare_parity.py`; details and open items in [fase3-paridad-y-gemv.md](fase3-paridad-y-gemv.md).
    - [x] World taxonomy bound to the model architecture (`worlds/<arch>.json`); gpt-oss never inherits `worlds/olmoe.json`.
    - [x] F4.1 byte budget: `cabrita budget` itemises the **2.30 GB/token** (experts 1.27, output 0.62, attention 0.40, shared 9 MB), `--ram-budget` refuses a config whose non-evictable resident set exceeds the ceiling (exit 3), and `bench` reports peak RSS **plus** system `Cached` and effective GB/s. Cold ceiling with `--drop-page-cache`: **3.94 tok/s** (4 GB cache, 5.59 GB peak) and **3.46 tok/s** (streaming, 1.34 GB peak); the page cache, not the disk, is why the file's ~11 GB still occupy RAM. Details in [fase4-presupuesto-ram.md](fase4-presupuesto-ram.md).
    - [x] F5.1 architecture manifest: the header can carry an optional `architecture` object (per layer: width, attention type, routing, quant per role) with the active bytes/token it declares. The runtime recomputes it and refuses a model whose manifest is off by >1 % or whose 2.30 GB/token exceeds `--ram-budget`; old `.ukj` files load with an unknown budget. Converter (Python) and runtime (Rust) agree exactly: 2,296,974,780 B/token. Details in [fase5-manifiesto-arquitectura.md](fase5-manifiesto-arquitectura.md).
    - [x] F5.5 architecture schema + validator + quality gate: the declarative mirror [schema/architecture-manifest.schema.json](schema/architecture-manifest.schema.json) is kept in sync with the normative Rust validator (`cabrita schema`, codes 001/101–106/201–207), and `cabrita gate` accepts or rejects a candidate with numbers (schema → perplexity → top-1 vs master → task suite, exit 0/1/2). The real gpt-oss-20b candidate validates (1399 checks, 2,296,974,780 B/token declared = computed) and the gate numbers live in [benchmarks/results/schema_gate.json](https://github.com/unoangel27-oss/Cabrita/blob/main/benchmarks/results/schema_gate.json). Reported divergence: the spec says `p1_p`…`p8_p` but F5.2 also accepts `p_p`/`p9_p`…`p12_p`; the validator refuses non-canonical codes. Details in [fase5-schema-validador-puerta-calidad.md](fase5-schema-validador-puerta-calidad.md).
    - [x] F5.6 candidate architecture bank: `cabrita banco --candidata <name>=<manifest.json>,<weights.ukj>` (repeatable) copies each source payload byte for byte, injects the manifest as `architecture`, then runs `gate` (F5.5) for quality and `bench` (F5.4, n=3 median + range) for tok/s/RSS/Cached, printing one table plus `--json` with the exact command, environment (CPU, RAM, ctx, runs, whether the page cache was purged) and rows; exits 0 all accepted / 1 rejected / 2 usage-IO-build / 3 over `--ram-budget`. Real 2-candidate bank on OLMoE q2_k (2.31 vs 2.42 tok/s, ranges overlap → no measurable difference) and the three rejections live in [benchmarks/results/candidate_bank.json](https://github.com/unoangel27-oss/Cabrita/blob/main/benchmarks/results/candidate_bank.json); only one real model exists per family, so a genuine two-architecture comparison needs a second model. Details in [fase5-banco-arquitecturas-candidatas.md](fase5-banco-arquitecturas-candidatas.md).
    - [x] F5.7 CLI with integrated tools (ISS-44): `cabrita tools <modelo> --prompt "..."` runs the full loop prompt → model-decided tool call → local execution → final answer with four confined tools (`leer_fichero`, `listar_directorio`, `calcular`, `inspeccionar_ukj`), harmony (gpt-oss) and tag (OLMoE) protocols, `--list-tools`, REPL and `--json`; no external config, services or API keys. Real gpt-oss-20b runs: `calcular` returned 46.21824457824739 and `leer_fichero` read 719 bytes of `rust/src/error.rs` before answering `struct Error`, in 2 turns each ([results](https://github.com/unoangel27-oss/Cabrita/blob/main/benchmarks/results/f57_tools_cli.json)). Details in [fase5-cli-tools-integradas.md](fase5-cli-tools-integradas.md).

## Next steps

1. Review of the v1 spec.
2. Publish the MkDocs site.
3. Phase 3 — “gpt-oss usable”: see the [Roadmap](roadmap.md). The measured
   baseline is llama.cpp at **11.1–11.4 tok/s** with **11.8 GB** RSS versus
   Cabrita at **~6 tok/s** with **5.2 GB** RSS on the same GGUF (4.2 tok/s with 1.16 GB). Done:
   quantized SIMD kernels (float and integer dots), bounded expert cache, batched
   prefill (F3.3), the parity harness and the multi-world converter (F3.4). Next:
   Phase 4 — byte budget done (F4.1, `--ram-budget` and cold measurement) and
   Phase 5 started: the header carries the architecture manifest (F5.1), so a
   container can declare and validate its own active-byte budget. Next, lossless
   optimization and extreme mmap, then F5.2–F5.6 architectures, other hardware
   and the product layer. Quality is a hard limit: no cut that changes the model ships for speed.

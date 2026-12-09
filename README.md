# UKJ / Cabrita

**UKJ** (`.ukj`) is a model container format with checksummed payloads and
sub-parameter metadata. **Cabrita** is its native Rust runtime: mmap loading,
CPU and Vulkan inference, streaming chat, a world router with lazy route
loading, and auditable operators.

Phase 0 covered conversion, inspection, verification, `.subs` extraction,
native inference and the operators described below; Phase 1 adds integrity
(checkpoints and rollback), public benchmarks and the OpenAI-compatible server
with its embedded GUI and world editor. Models are not bundled; build a `.ukj`
from a GGUF you provide.

## Quick start

```bash
# 1. Convert a GGUF (density code p3_p in this example)
./bin/ukj-convert convert path/to/model.gguf -p p3_p -o out/model-p3_p.ukj

# 2. continue parameter: split irregular parameters while converting.
#    Tested on the tiny fixture; see "Status and limits".
./bin/ukj-convert convert path/to/tiny-olmoe.gguf -p p8_p \
  -o out/tiny-olmoe-p8-continue.ukj --continue-irregular --no-subs --force

# 3. Build and inspect
cd rust && cargo build --release
./target/release/cabrita inspect ../out/model-p3_p.ukj --tensors --subs
./target/release/cabrita verify ../out/model-p3_p.ukj
```

### Chat

```bash
# The router picks a world from the prompt (worlds/olmoe.json by default)
./target/release/cabrita chat ../out/model-p1_p.ukj \
  --prompt "Write a Python function that adds two numbers" --max-tokens 64 --ctx 512

# Force a world
./target/release/cabrita chat ../out/model-p1_p.ukj \
  --prompt "Write a Python function that adds two numbers" --world codigo --no-stream

# Deterministic benchmark with JSON metrics
./target/release/cabrita bench ../out/model-p1_p.ukj --tokens 32 --json
```

`chat` verifies the payload and trailer SHA-256 before loading the model. Pass
`--no-verify-payload` to skip verification; the runtime prints an explicit
"payload no verificado" warning in that case.

### gpt-oss-20b

The runtime detects `general.architecture = gpt-oss` and switches to the
architecture-specific path: q/k/v and output biases, attention sinks,
alternating sliding-window (128) and full attention, `post_attention_norm`,
top-4 MoE with a biased router and clipped activation
`(up + 1) · gate · sigmoid(1.702 · gate)`, and YaRN RoPE (factor 32, original
context 4096). Chat uses the harmony format and returns only the `final`
channel.

```bash
./bin/ukj-convert convert model/gpt-oss-20b-Q4_K_S.gguf -p p8_p \
  -o out/gpt-oss-20b-p8_p.ukj
./target/release/cabrita verify out/gpt-oss-20b-p8_p.ukj
./target/release/cabrita chat out/gpt-oss-20b-p8_p.ukj \
  --prompt "Name the largest planet in the Solar System. One word." \
  --max-tokens 32 --ctx 512 --no-memory --no-stream
```

Measured on this machine (CPU, `p8_p`): **5.95–6.03 tok/s** decode with
**5.2 GB** peak RSS (4.17 tok/s streaming with 1.16 GB) after the quantized
AVX2 GEMV kernels and the bounded LRU expert cache. **Batched prefill** (GEMM,
experts grouped by layer, MXFP4 decoded once per row) cuts a 65-token prompt
from **15.4–16.3 s to 5.4–6.4 s** (5.4 s at 3.23 GB with a 2 GB cache) with
identical top-5 tokens and logits. Perplexity matches llama.cpp within 0.04 %
when both score the same window (`--skip-first ctx/2`).

Limits: the model declares a 131072-token context but only 512 tokens were
exercised; Vulkan rejects the GGUF types gpt-oss uses (Q5_0, Q5_1, Q8_0, Q4_K,
MXFP4) and falls back to the CPU path. World taxonomies can be embedded in the
container (`convert --worlds`/`--worlds-dir`), so a `.ukj` carries its own
`worlds` array; without one, gpt-oss runs with the full model instead of
borrowing the OLMoE taxonomy.

### RAM budget (F4.1)

`cabrita budget` reports where the bytes go, and `--ram-budget` is a hard
ceiling checked before generating:

```bash
# tensor by tensor and per token (2.30 GB for gpt-oss p8_p)
./target/release/cabrita budget out/gpt-oss-20b-p8_p.ukj --ctx 512 \
  --expert-cache-mb 4096 --tensors

# 4 GB of expert cache does not fit in 2 GB: exits 3 and says how much is missing
./target/release/cabrita bench out/gpt-oss-20b-p8_p.ukj --tokens 1 --ctx 512 \
  --expert-cache-mb 4096 --ram-budget 2048

# streaming does fit, with a warning about the part read from disk
./target/release/cabrita bench out/gpt-oss-20b-p8_p.ukj --tokens 16 --ctx 512 \
  --expert-cache-mb 0 --ram-budget 2048

# real cold ceiling: evict the .ukj from page cache first (no root needed)
CABRITA_DEBUG_CACHE=1 ./target/release/cabrita bench out/gpt-oss-20b-p8_p.ukj \
  --tokens 48 --ctx 512 --expert-cache-mb 4096 --drop-page-cache
```

`bench` now prints peak RSS **and** system `Cached` next to bytes/token and
effective GB/s. Cold measurement: 4.38 → 3.94 tok/s (cache 4 GB) and
1.34 GB peak RSS with 3.46 tok/s streaming; details and the byte table in
[fase4-presupuesto-ram.md](docs/fase4-presupuesto-ram.md).

### Architecture manifest (F5.1)

New conversions embed an optional `architecture` object in the header: per-layer
width, attention type, routing and quant per role, plus the active bytes per
token the container claims to need. The runtime recomputes that number and
refuses a model whose manifest does not match, or whose active bytes exceed
`--ram-budget`. Old `.ukj` files load unchanged with an unknown budget.

```bash
./target/release/cabrita inspect out/gpt-oss-20b-p8_p-manifest.ukj --json | jq .architecture
# a manifest that declares 2.30 GB/token cannot run under a 2 GB ceiling
./target/release/cabrita bench out/gpt-oss-20b-p8_p-manifest.ukj --tokens 1 --ctx 512 --expert-cache-mb 0 --ram-budget 2048 --prompt hi
```

Details and the exact byte breakdown in
[fase5-manifiesto-arquitectura.md](docs/fase5-manifiesto-arquitectura.md).

### Density per subtree (F5.2)

`--density-map` chooses `p_p` by architectural role instead of one value for the
whole model, and writes the result to `densities.subtrees` plus
`architecture.density_by_role`. The runtime rejects a header whose subtrees
disagree with the real `subs` or with the manifest. The payload is byte-identical
to a uniform conversion.

```bash
./bin/ukj-convert convert out/tiny-olmoe.gguf -o out/tiny-olmoe-subtrees.ukj \
    --density-map "experts=p8_p,dense=p1_p" --no-subs --force
./target/release/cabrita loadbench out/olmoe-q2_k-p1_p.ukj out/olmoe-q2_k-p8_p.ukj \
    --repeat 7 --json
```

Measured index/latency table in
[fase5-manifiesto-arquitectura.md](docs/fase5-manifiesto-arquitectura.md#medición-real-no-estimada).

### Router

```bash
./target/release/cabrita route ../out/model-p1_p.ukj \
  --worlds ../worlds/olmoe.json --eval

./target/release/cabrita route ../out/model-p1_p.ukj \
  --worlds ../worlds/olmoe.json \
  --text "Write a Python function" --load --unload
```

`chat` trains the tiny router on the taxonomy (`--worlds`; by default it looks
for `worlds/olmoe.json` in the current directory or its parents) and masks the
experts of the selected world for each prompt. `--world` forces a world and
`--mask-all` is diagnostic. If no world passes the threshold, `chat` warns and
falls back to the full base model (incomplete mode).

```bash
# Backup, restore with rollback, and retrain the world router
./target/release/cabrita world backup --worlds ../worlds/olmoe.json
./target/release/cabrita world restore --worlds ../worlds/olmoe.json \
  --backup ../worlds/backups/olmoe-YYYYMMDDTHHMMSS.mmmZ.json
./target/release/cabrita world retrain --worlds ../worlds/olmoe.json --eval --json
```

Backups carry a SHA-256 manifest. Restore validates the backup, writes through
a temporary file and rolls back from `<worlds>/checkpoints` if validation
fails. `world retrain` writes `<worlds>.router.json`.

### Operators

```bash
./target/release/cabrita tics --demo --json
./target/release/cabrita chat ../out/model-p1_p.ukj \
  --prompt "Hello" --tics --tics-normal 2 --tics-anomalous 20 --log
./target/release/cabrita inspect ../out/model-p1_p.ukj --log
```

Tics use hysteresis (2/s normal, 20/s anomalous). `stop-subparameter` deploys
and offloads expert ranges with `MADV_WILLNEED` / `MADV_DONTNEED` without
deleting `.subs`. Operator logs default to `<model>.ops.jsonl`.

### Evaluation and API

```bash
./target/release/cabrita eval perplexity ../out/model-p1_p.ukj \
  --text ../benchmarks/corpus.txt --ctx 512 --json

# comparable with llama-perplexity (it skips the first ctx/2 positions)
./target/release/cabrita eval perplexity ../out/model-p8_p.ukj \
  --ids /tmp/corpus-ids.json --ctx 512 --skip-first 256 --json
./target/release/cabrita eval qa ../out/model-p1_p.ukj \
  --data ../benchmarks/qa.jsonl --ctx 512 --json

# OpenAI-compatible API + embedded GUI
./target/release/cabrita serve ../out/model-p1_p.ukj \
  --addr 127.0.0.1:8080 --ctx 512 --worlds ../worlds/olmoe.json

# Several models at once: the first is the default, pick another with "model"
./target/release/cabrita serve ../out/model-p1_p.ukj ../out/model-p8_p.ukj \
  --addr 127.0.0.1:8080 --ctx 512

# HTTPS with a local certificate
./target/release/cabrita serve ../out/model-p1_p.ukj \
  --addr 127.0.0.1:8443 --tls-cert cert.pem --tls-key key.pem
```

The server exposes `/v1/models`, `/v1/chat/completions` and
`/v1/completions` (streaming SSE included). The GUI at `/` chats and edits
worlds: it lists the taxonomy, opens a world and deploys its expert ranges.

> **Security notice: `--api-key` protects `/v1/*` and `/api/*`.**
> With a key set, `/api/status`, `/api/worlds/deploy` and `/api/worlds/retrain`
> require `Authorization: Bearer <key>` like the OpenAI routes; only the GUI
> (`/`) and `/health` stay open. CORS answers only the server's own origin
> (`scheme://Host`), so a page from another site cannot read responses or post
> to the API. The default bind address is `127.0.0.1` (local only): keep it
> that way unless you really need remote access.
>
> Each connection runs in its own thread and each model has a mutex: different
> models answer concurrently, while requests to the same model are serialized.
> Each socket has a 30 s read/write timeout so an idle or stalled client cannot
> block the rest. There is no batch endpoint (one prompt per request).

### Distribution

```bash
bash scripts/package_linux.sh          # dist/Cabrita-<version>-x86_64.AppImage
bash scripts/package_windows_cross.sh  # dist/cabrita.exe, cross-built on Linux
powershell -File scripts/package_windows.ps1  # native build on Windows
bash scripts/package_macos.sh          # dist/Cabrita-<version>-<arch>-apple-darwin.tar.gz (run on macOS)
```

The AppImage bundles the binary, desktop entry and icon; the `.exe` imports only
Windows system DLLs (`kernel32`, `msvcrt`, `user32`, `d3dcompiler_47`…), so it
needs no mingw runtime. `scripts/package_windows_cross.sh` downloads the
mingw-w64 Debian packages into a local cache and links with the headers
included in the crate, so it does not require root or distro packages.

The GitHub Action (`.github/workflows/release.yml`) runs the tests on Linux
and Windows, packages with `scripts/package_linux.sh` and
`scripts/package_windows.ps1`; pushing a `v*` tag also publishes the AppImage
and `cabrita.exe` to a GitHub Release. The macOS job has been removed from the
workflow due to lack of runners in this account; `.github/workflows/release.yml`
no longer includes `macos` (it was cancelled every run without a macOS runner),
and macOS binaries are not packaged or published.

**Nota:** macOS no está disponible en esta cuenta de GitHub (no hay runners
`macos-latest`). Si en el futuro se habilitan runners macOS, el workflow y los
scripts de empaquetado pueden reincorporarse.

> **Cross-compilación macOS desde Linux: no soportada.** El target Rust
> `aarch64-apple-darwin` está instalado, pero no hay SDK Darwin. `cargo check`
> falla en `ring v0.17.14` porque `cc-rs` invoca el `cc` del host con flags
> macOS (`-arch arm64 -mmacosx-version-min=...`). Con `zig 0.17.1` +
> `cargo-zigbuild 0.24.1` (probado el 29-11-2026) se compilan todas las
> dependencias, pero el enlace falla por falta de los stubs de `Metal`,
> `QuartzCore`, `CoreGraphics`, `CoreFoundation` y `libobjc`; no se generó
> binario. Ruta soportada: macOS real o el job `macos-latest` de CI.

### Vulkan

```bash
./target/release/cabrita vulkan --probe
./target/release/cabrita vulkan --selftest
./target/release/cabrita bench ../out/model-p1_p.ukj --tokens 16 \
  --backend vulkan --vulkan-cache-mb 4096
```

CPU is the default backend; Vulkan is opt-in.

## Charts

Measured metrics exported as images (PNG, 200 dpi, no overlaps) from
`benchmarks/results/*.json` and `docs/*.md`. Every chart states its own
source; no estimated numbers.

OLMoE (reference test model):

![OLMoE quality per density](docs/graficas/olmoe_01-calidad.png)

![OLMoE load latency and index size per density](docs/graficas/olmoe_02-rendimiento.png)

gpt-oss-20b:

![gpt-oss evolution of the conversion](docs/graficas/gpt-oss_01-evolucion.png)

![gpt-oss speed vs peak RAM](docs/graficas/gpt-oss_02-velocidad-vs-ram.png)

![gpt-oss bytes per token](docs/graficas/gpt-oss_03-bytes-por-token.png)

## Layout

- `converter/ukj_convert/`: GGUF reader, UKJ container, converter, `.subs`, CLI.
- `rust/src/`: UKJ/SUBS parser, `inspect`, `verify`, `.subs`, inference engine
  (`model`, `quant`, `tokenizer`, `chat`), router (`router`), lazy route loading
  (`routes`), operators and tics (`operators`), GPU backend (`vulkan` +
  `vulkan_matvec.wgsl`).
- `worlds/olmoe.json`: 8-world taxonomy with examples and per-layer expert
  measurements.
- `docs/formato-ukj-v1.md`: binary layout, checksums, CLI and results.
- `docs/graficas/`: metric charts exported as PNG (see "Charts").
- `spec/`: functional specification.
- `rust/tests/fixtures/`: tiny fixtures used by the test suite.

## Tests

```bash
cd converter && PYTHONPATH=. python3 -m unittest discover -s tests -t .
cd ../rust && cargo test
```

Current result: **33 Python tests** and **75 Rust tests** (49 library + 4 CLI +
22 integration) green. The Rust engine matches an independent NumPy OLMoE
reference: `max_abs_diff=2.7e-5` on the logits. The Vulkan self-test compares
F32/F16/Q2_K/Q3_K/Q6_K against CPU with a maximum relative difference of
`5.352e-6`.

## Status and limits

- The format defines density codes `p1_p`…`p8_p`; `p9_p`–`p12_p` exist only as
  experimental variants. All eight official densities were converted from the
  real GGUF and verified: they share the payload byte for byte
  (`25e12a6e…e0acee02`) and differ only in the subparameter index.
- gpt-oss-20b artifacts live in `out/`: `out/gpt-oss-20b-p8_p.ukj` (3672
  subparameters) and `out/gpt-oss-20b-p12_p.ukj` (5508). Both verify and answer
  a real chat, and their payload is byte-identical
  (`94897a76…f103d9ffc5`, 11,605,483,776 bytes): only the subparameter index
  and the header size change (11,615,242,616 vs 11,615,383,698 bytes).
- Quality baseline on OLMoE q2_K: perplexity **20.870** on
  `benchmarks/corpus.txt` and **80%** on `benchmarks/qa.jsonl`, identical for
  `p1_p`…`p12_p` because `p_p` does not touch the weights. **Resolution of
  those numbers**: perplexity is computed over **160 tokens** from a
  **798-byte** corpus and QA over **10 questions** (80% = **8/10**), so one
  answer moves QA by **10 percentage points** — the same width as the
  ≥10% / −10 pp rule. That is
  the D55 threshold decision: no quality cliff up to `p12_p`, so `p8_p` stays
  the ceiling and higher densities are experimental by cost.
- Performance on the same corpus (`cabrita bench`, 16 tokens, ctx 512):
  2.61–2.93 tok/s, TTFT 7.7–9.9 s and 2.12 GB RSS for `p1_p`, `p3_p`, `p5_p`
  and `p8_p`; the spread is noise, the arithmetic is identical.
- Native CPU and Vulkan inference: Q2_K/Q3_K/Q6_K, RoPE, GQA-aware KV cache,
  MoE top-8, prefill, decode, streaming and metrics (tokens/s, RSS, latency,
  TTFT).
- World router: 95.8% held-out (23/24); `chat` routes by default and falls back
  to incomplete mode with a warning when no world passes the threshold. The
  percentage shown next to a route (`Code 88%`) is the router's **confidence for
  that prompt**, not a model quality metric: `cabrita route --text "rust error"`
  returns world `codigo` at **89.0%**, the figure used in the chat capture.
- Memory (measured with `/usr/bin/time -v`): full model 1.39 GB (1.48 GB with
  streaming); automatic routed chat with the Código route (16 experts/layer)
  817–819 MB. A single world maps about 812 MB of the 2.56 GB payload (31.7%);
  routes with more experts per layer use more memory.
- `continue parameter`: 5 irregular norms → 20 independent parameters,
  reassembled at load time and exercised with real chat on the tiny fixture.
  On the full OLMoE model `--continue-irregular` converts without error and
  reports `continued_tensors: 0`, because every tensor splits into at least 12
  subparameters; a `p12_p` file built that way loads and answers.
- Vulkan on RADV Renoir (wgpu): same output text as CPU; 2.64 vs 2.53 tok/s.
- Reproducible `eval perplexity` / `eval qa` and the OpenAI-compatible server
  with embedded GUI and world editor are implemented.
- Distribution: `dist/Cabrita-0.1.0-x86_64.AppImage` (5.1 MB, `--version` and
  `serve --help` verified) and `dist/cabrita.exe` (21 MB, PE32+ that imports only
  Windows system DLLs), built with `scripts/package_linux.sh` and
  `scripts/package_windows_cross.sh` (mingw-w64 extracted from Debian packages,
  no `sudo`). `.github/workflows/release.yml` builds it natively on Windows.
- **`dist/cabrita.exe` was never executed.** The machine has neither Windows nor
  Wine, so the `.exe` is validated only as a binary: PE32+ header, architecture
  and imported DLLs. Nobody has run it or its GUI/API on Windows.
- Persistent memory (`.mem`, ISS-17) is implemented, not pending: `chat --memory
  <file>` saves and replays conversation state, `cabrita memory show|clear|path`
  inspects or removes it, and `serve` persists it per session unless
  `--no-memory` is passed.

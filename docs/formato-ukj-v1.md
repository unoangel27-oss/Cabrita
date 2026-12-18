# UKJ v1 Format — implementation

> Technical implementation document of Phase 0 (ISS-6 and ISS-7).
> The functional specification lives in [`spec/ukj-spec-v1.md`](spec/ukj-spec-v1.md).
> This document describes the bytes, not the intentions.

## 1. `.ukj` Container

Everything in the file is little endian.

| Offset | Size | Field |
|---:|---:|---|
| 0 | 4 | magic `UKJ1` |
| 4 | 4 | schema version (`u32`, value 1) |
| 8 | 8 | `header_len` (`u64`) |
| 16 | 32 | SHA-256 of the JSON header |
| 48 | 8 | `payload_len` (`u64`) |
| 56 | 32 | SHA-256 of the payload |
| 88 | `header_len` | JSON header UTF-8 |
| 88 + `header_len` | `payload_len` | payload |
| final | 32 | SHA-256 of all previous (preamble + header + payload) |

The preamble is packed with `struct.Struct("<4sIQ32sQ32s")` (88 bytes).

### Payload

- Tensors are copied in the physical order of the GGUF.
- Each tensor starts at an offset that is a multiple of **64** relative to the payload.
- The gaps between tensors and the end of the payload are zeros.
- The bytes of each tensor are **exactly** those of the GGUF: no requantization, no reordering and no touching of the `q*` blocks.
- `payload_len` includes the final padding up to a multiple of 64.

### Header

The header is compact JSON, UTF-8, with keys ordered by the Python converter. Rust does not depend on that order: the checksum is computed over the bytes as saved.

```json
{
  "format": "UKJ",
  "version": 1,
  "created_at": "2026-11-22T20:00:00+00:00",
  "generator": "ukj-convert 0.1.0",
  "layout": {
    "header": "json-utf8",
    "tensor_offset_base": "payload",
    "sub_offset_base": "tensor",
    "endianness": "little",
    "alignment": 64
  },
  "model": {
    "id": "olmoe-q2_k-p3_p",
    "name": "Olmoe Instruct Hf",
    "architecture": "olmoe",
    "quantization": "q2_k",
    "tensor_count": 195,
    "parameter_count": 6919161856,
    "metadata_sha256": "…",
    "source": {"format": "GGUF", "version": 3, "file": "…", "size": 2562763232, "data_start": 1782240},
    "metadata": {"general.architecture": "olmoe", "tokenizer.ggml.tokens": ["…"]}
  },
  "payload": {"length": 2560980992, "alignment": 64, "sha256": "…"},
  "routes": [
    {"id": "global", "label": "Global", "kind": "global", "auto": true, "tensors": ["token_embd.weight", "output_norm.weight"]},
    {"id": "capa.0", "label": "Layer 0", "kind": "layer", "auto": true, "tensors": ["blk.0.attn_norm.weight"]}
  ],
  "operators": [
    {"name": "stop-subparameter", "enabled": true, "tics": {"normal": 2, "anomalous": 20}},
    {"name": "continue parameter", "enabled": true, "definition": 46}
  ],
  "densities": {"default": "p3_p", "allowed": ["p1_p", "…", "p8_p"]},
  "tensors": [
    {
      "name": "blk.0.attn_norm.weight",
      "dims": [2048],
      "ggml_type": 0,
      "type": "F32",
      "offset": 0,
      "nbytes": 8192,
      "rows": null,
      "route": "capa.0",
      "density": "p3_p",
      "sha256": "…",
      "subs": [
        {"index": 0, "row_start": 0, "row_count": 0, "byte_offset": 0, "nbytes": 2732},
        {"index": 1, "row_start": 0, "row_count": 0, "byte_offset": 2732, "nbytes": 2732},
        {"index": 2, "row_start": 0, "row_count": 0, "byte_offset": 5464, "nbytes": 2728}
      ]
    }
  ]
}
```

Tensor fields:

| Field | Meaning |
|---|---|
| `name` | original GGUF name |
| `dims` | GGUF dimensions (dims[0] is the fast dimension) |
| `ggml_type` / `type` | numeric GGML type and name (`Q2_K`, `F32`, …) |
| `offset` | offset relative to the payload, multiple of 64 |
| `nbytes` | exact size of the tensor in bytes |
| `rows` | complete contiguous rows (`dims[1] * …`), or `null` in 1D |
| `route` | id of the route containing the tensor |
| `density` | effective density of that tensor |
| `sha256` | SHA-256 of the tensor, informational |
| `subs` | contiguous subparameters that sum `nbytes` |
| `continued_from` | name of the source tensor if the portion comes from `continue parameter` |
| `independent` | `true` in continued portions: they do not share subparameters with the source |
| `source_offset` | byte offset of the portion in the original tensor |

`routes`, `operators` and `densities` are extensible tables. In Phase 0 the routes are automatic and provisional: `global` for what is not `blk.N.*`, and `capa.N` per block. They are marked with `auto: true` so that manual labeling replaces them.

### Architecture manifest (F5.1)

New conversions embed an optional `architecture` object describing the model and declaring the active bytes per token it needs:

```json
"architecture": {
  "version": 1,
  "kind": "moe",
  "hidden": 2880, "layers": 24, "heads": 64, "kv_heads": 8, "head_dim": 64,
  "vocab": 201088, "context": 131072,
  "active_bytes_per_token": 2296974780,
  "quant_by_role": {"output": "Q8_0", "embedding": "Q5_0"},
  "layer": [
    {"index": 0, "width": 2880, "attention": "sliding", "window": 128,
     "experts": 32, "top_k": 4, "shared_experts": 0,
     "intermediate": 2880, "expert_intermediate": 2880,
     "post_attention_norm": true,
     "quant": {"attn_q": "Q5_0", "attn_k": "Q5_0", "attn_v": "Q5_1",
               "attn_o": "Q4_K", "expert_gate": "MXFP4", "expert_up": "MXFP4",
               "expert_down": "MXFP4", "router": "F32"}}
  ]
}
```

| Field | Meaning |
|---|---|
| `kind` | `moe` or `dense` |
| `layer[]` | one entry per block: width, attention type (`full`/`sliding` + `window`), routing (`experts`, `top_k`, `shared_experts`), FFN widths and quant per role |
| `quant_by_role` | quant for the roles outside the blocks (`output`, `embedding`) |
| `active_bytes_per_token` | **declared ceiling**: what the converter says the architecture costs per token |

The runtime recomputes `active_bytes_per_token` from the same fields (block bytes of each GGML type, top-k experts, shared experts, router, norms, output and one embedding row). If the declared value is off by more than 1 %, the model is **refused at load** with the breakdown; `inspect` still opens it and shows `consistent: false`. `--ram-budget` below the computed value is also refused. A `.ukj` without the object keeps loading with an *unknown* budget.

### Density per subtree (F5.2)

`densities` can declare an optional `subtrees` list; each entry groups architectural roles that share one `p_p` density:

```json
"densities": {
  "default": "p1_p",
  "subtrees": [
    {"id": "experts", "code": "p8_p", "roles": ["experts"],
     "tensors": 3, "subs": 24, "index_bytes": 2350},
    {"id": "dense", "code": "p1_p", "roles": ["dense"],
     "tensors": 12, "subs": 12, "index_bytes": 3543}
  ]
}
```

| Field | Meaning |
|---|---|
| `id` | unique, human-readable name |
| `code` | requested effective density (`p1_p`…`p8_p`) |
| `roles` | selectors covered: `expert`/`experts`, `attention`, `router`, `shared`, `embedding`, `output`, `norm`, `other`, `dense` |
| `tensors`, `subs` | real counts written by the converter (0 = not declared) |
| `index_bytes` | measured size of those tensor entries in the header |

`architecture.density_by_role` records the resolved role → density map. The header is rejected if a tensor of a covered role does not carry the subtree density, if the counts disagree, or if the manifest and the subtree contradict each other. Without `subtrees`, density stays per tensor as before. Implementation and measurements: `docs/fase5-manifiesto-arquitectura.md`.

### Architecture schema and quality gate (F5.5)

Two artifacts validate a candidate before anyone spends tokens on it:

1. **Declarative mirror** (for editors, CI and other languages): [`docs/schema/architecture-manifest.schema.json`](schema/architecture-manifest.schema.json), JSON Schema draft 2020-12. It mirrors the root/layer/quant property sets, the enum of known quants and the density pattern of the validator; a unit test (`espejo_json_y_validador_no_divergen`) reads the file and fails if the two ever drift apart.
2. **Normative validator + gate** (Rust): `rust/src/schema.rs` and `rust/src/gate.rs`, driven by `cabrita schema` and `cabrita gate`. When the JSON mirror and the code disagree, **the Rust validator wins**.

`cabrita schema <file>` validates the embedded manifest with stable codes:

| Code | Meaning | Severity |
|---|---|---|
| `UKJ-SCHEMA-001` | manifest absent (F5.1 allows it) | warning, error with `--require-manifest` |
| `UKJ-SCHEMA-101` | required field missing (including `sliding` without `window`) | error |
| `UKJ-SCHEMA-102` | wrong type | error |
| `UKJ-SCHEMA-103` | enum/pattern violation (unknown property, bad `kind`, bad density) | error |
| `UKJ-SCHEMA-104` | shape (`layers` ≠ `layer` length, misaligned `index`) | error |
| `UKJ-SCHEMA-105` | out-of-range value (zero `hidden`, `window` < 1) | error |
| `UKJ-SCHEMA-106` | manifest `version` newer than supported | warning |
| `UKJ-SCHEMA-201` | declared `active_bytes_per_token` ≠ computed (>1 %) | error |
| `UKJ-SCHEMA-202` | unknown quantization type | error |
| `UKJ-SCHEMA-203` | manifest ≠ container (`layers`, `hidden`, `heads`, `context`, `vocab`) | error |
| `UKJ-SCHEMA-204` | subtree counts/roles incoherent | error |
| `UKJ-SCHEMA-205` | tensor density vs `density_by_role` mismatch | error |
| `UKJ-SCHEMA-206` | `.subs` v2 map incoherent with the manifest | error |
| `UKJ-SCHEMA-207` | does not fit `--ram-budget` (decimal MB) | error |

Exit code `0` = valid (warnings allowed), `1` = invalid, `2` = usage/IO error. `--json` prints the full report (`checks`, `issues[]`, `declared_bytes_per_token`, `computed_bytes_per_token`, `ram_budget_mb`).

`cabrita gate <candidate> --text <corpus> --master <reference> [--ids <tokens.json>] [--qa <tasks.jsonl>] [--ctx N]` runs the quality gate: manifest validation first (an invalid manifest rejects **before** any measurement), then perplexity on the corpus, top-1 agreement with the master on the same positions, and accuracy on the multiple-choice task suite. Thresholds are flags: `--perplexity-max` (default 30), `--top1-min` (0.9), `--qa-min` (0.5); a metric that cannot be measured (no QA file, no master) counts as a rejection with a note explaining why. Verdict is binary: `accepted` → exit `0`, `rejected` → exit `1`; usage/IO errors are `2`. The master is evaluated first and released (only its top-1 ids are kept), so two 11.6 GB models never sit in RAM together on a 13 GB machine. `--json` reports `verdict`, `thresholds`, `metrics[]` (name, threshold, value, pass, note), `schema`, `tokens` and `executed`.

**Known divergence (reported, not hidden):** `parse_density` (F5.2) also accepts the alias `p_p` and the codes `p9_p`…`p12_p`, which are real densities the converter can write; the validator and the JSON mirror reject them with `UKJ-SCHEMA-103` so that a *manifest* only ever declares the canonical `p1_p`…`p8_p`. Measured numbers for the gate (real gpt-oss-20b candidate + master and the tiny fixture) are in [`benchmarks/results/schema_gate.json`](https://github.com/unoangel27-oss/Cabrita/blob/main/benchmarks/results/schema_gate.json).

### Candidate architecture bank (F5.6)

`cabrita banco --candidata <name>=<manifest.json>,<weights.ukj> [--candidata …] --text <corpus> --master <reference> --qa <tasks.jsonl>` builds one `.ukj` per candidate and evaluates all of them **on the same corpus and the same hardware**, printing one comparison table (`candidata · esquema · tok/s (mediana [min-max]) · RSS pico MB · Cached MB · bytes/token · ppl · top1 · qa · veredicto`).

Construction copies the source payload byte for byte (streaming, so an 11.6 GB file never lands in RAM), injects the manifest as `architecture` and recomputes header and trailer; the result is an ordinary `.ukj` that `verify`, `inspect`, `chat`, `schema` and `gate` open as usual. Quality is **not** re-implemented: each row comes from `cabrita gate` (F5.5) and each measurement from `cabrita bench` (n runs, median + range like F5.4). Exit codes: `0` all candidates accepted, `1` some rejected (schema or threshold), `2` usage/IO/build error, `3` some candidate does not fit `--ram-budget`. `--build-only` limits the run to construction + schema (no corpus or master needed), `--json` writes the exact command, the environment (CPU, RAM, ctx, runs, whether the page cache was purged) and the rows. Details in [`fase5-banco-arquitecturas-candidatas.md`](fase5-banco-arquitecturas-candidatas.md); measured numbers in [`benchmarks/results/candidate_bank.json`](https://github.com/unoangel27-oss/Cabrita/blob/main/benchmarks/results/candidate_bank.json).

### Sharding v2

A model can be distributed as N valid `.ukj` parts. Each part repeats the header but lists only its own tensors and adds:

| Field | Meaning |
|---|---|
| `partes` | total number of parts (integer ≥ 1); absent or `1` means a single file |
| `parte` | 1-based index of this part; required when `partes > 1`, and invalid without `partes` |

Parts are named `{stem}.part{k}of{n}.ukj`. Tensor offsets are local to each part's payload, and every `continue parameter` group stays in one part so the runtime can reassemble the logical tensor. Opening part 1 discovers its siblings and merges their tensor lists, exposing the same tensors as the non-split file.

```bash
./bin/ukj-convert split out/model-p3_p.ukj 3 -o out/parts
./target/release/cabrita chat out/parts/model-p3_p.part1of3.ukj --prompt hola
```

## 2. `p_p` Quantization in the file

`p_p` is **structural**: it splits each tensor into `p` contiguous subparameters. It does not change bits, blocks or values.

1. If the tensor has complete rows (`rows >= p`) and each row is a multiple of a GGUF block, it is cut by rows: `p` subparameters of complete rows.
2. If not, it is cut by bytes, respecting complete GGUF blocks (`block_bytes` of the type: 84 for `Q2_K`, 110 for `Q3_K`, 4 for `F32`, …).
3. If the tensor is too small for valid `p` cuts, the effective number is reduced and the header declares the real density of that tensor (`p2_p`, `p1_p`, …). The model default remains the requested one.

Concatenating the `subs` in order reproduces the exact tensor. The subparameter offsets are relative to the start of the tensor.

## 3. Operators and tics

The header declares the operators in `operators`; the runtime applies them and leaves each change in an auditable JSONL log.

```json
[
  {"name": "stop-subparameter", "enabled": true, "scope": "hot",
   "tics": {"normal": 2, "anomalous": 20},
   "condition": {"type": "memory_threshold", "value_bytes": null}},
  {"name": "continue parameter", "enabled": true, "definition": 46,
   "condition": {"type": "route_match", "value": null}}
]
```

### `continue parameter` (definition 46)

It splits an irregular parameter into independent parameters, each with a single subparameter of its own:

1. If the tensor has complete rows, cut by rows; if not, by complete GGUF blocks. The rest of the bytes go to the last portion.
2. The portions are written contiguously in the payload as `<base>.c0`, `<base>.c1`, …; the original name is not duplicated.
3. Each portion declares `continued_from`, `independent: true`, `source_offset` (source byte) and a `subs` with a single entry.
4. `model.continued_tensors` counts the source tensors that were split.
5. On load, the runtime validates that the portions are contiguous and that the total is a multiple of `row_bytes`; then it reassembles them under the original name in a separate `logical` map. The portions remain addressable for offload.

Real example: `out/tiny-olmoe-p8-continue.ukj` splits 5 norms of 16 bytes into 20 parameters of 4 bytes; `cabrita chat` loads and generates with the reassembled tensor.

### Convention: tensor without subparameters

A tensor without subparameters is serialized with a single sub that is the full slice. It is an implementation convention derived from definition 46, not a spec change: when there are no subparameters to distribute, the single declared sub is the complete portion of the tensor.

### `stop-subparameter` and tics

A **tic** is an expert activation on a layer. The engine keeps a 1 second sliding window per layer and computes `tics/s`.

| Observed rate | State | Action |
|---|---|---|
| `>=` anomalous (default 20/s) | `deployed` | `MADV_WILLNEED` on the expert pages |
| `<=` normal (default 2/s) | `stopped` | `MADV_DONTNEED` (hot offload) |
| between both | `holding` | keeps the previous state (hysteresis) |

- `stop-subparameter` only restricts deployment and prefetch: the weights stay readable via mmap and **the `.subs` is never deleted**; a stop does not disable the model.
- `cabrita chat --tics --tics-normal 2 --tics-anomalous 20` activates the tic engine; `forward_token` calls `tick_tics` before each token, so an inactive layer for more than the window goes to `stopped` without waiting for the end.
- `cabrita tics --demo` simulates normal → anomalous → offload without loading the model.
- Thresholds are calibratable; 2/s and 20/s are the default, not a format constant.

### Architecture tics and RAM budget (F5.4)

The same tic engine can steer execution without touching stored weights. The
state (`TicState`: `cap_experts`, `frozen[]`, `layer_groups{groups, off[]}`)
lives only in memory; the `.ukj` and `.subs` bytes are unchanged.

| Tic | New term | Effect | Reversible |
|---|---|---|---|
| `cap-experts { per_layer }` | **expert cap** | Truncates the effective top-k per layer to `min(top_k, cap)` in all four MoE paths (OLMoE/gpt-oss sequential and batched); fewer experts are read and activated. | Yes: `revert_tic` restores the original top-k. |
| `freeze-subtree { subtree }` | **frozen subtree** | Resolves a `densities.subtrees` id (F5.2) or role/affinity selector (`experts`, `dense`, `attention`, `router`, `shared`, `embedding`, `output`, `norm`, `other`) and pins its pages with `MADV_WILLNEED`; frozen experts are excluded from LRU eviction and `MADV_DONTNEED` offload. | Yes: `revert_tic`/`revert_tics`; output is bit-identical. |
| `layer-group { groups, group, on }` | **layer group** | Splits layers into `groups` contiguous groups (`0..G-1`). An off group skips its layers in `forward_token`/`prefill_batch` and releases their pages with `MADV_DONTNEED`. | Yes: turning it on or reverting restores bit-identical output. |

The **tic budget plan** (`TicBudget`, same decimal units as F4.1: `MB = 1e6 B`,
`1 GB = 1000 MB`) extends F4.1:

```
resident = expert_cache + frozen_extra + kv + activations + 64 MB
frozen_extra = max(0, frozen_expert_bytes - expert_cache_bytes) + frozen_other_bytes
working_bytes = tensors of active layers + tensors without a layer
fits = resident <= ram_budget
```

A tic that does not fit is rejected with exit code 3 and the F4.1 style:
`no cabe en --ram-budget 512 MB: faltan 2054 MB para el tic congelar subárbol
'expert' (residente planificado 2566 MB = caché de expertos 256 MB + congelado
2076 MB + KV 134 MB + activaciones 36 MB + base 64 MB)`. The MB breakdown uses
largest-remainder rounding, so the shown components add up to the rounded total
(256 + 2076 + 134 + 36 + 64 = 2566 MB); the exact bytes remain those of the
plan. The effective
architecture manifest (`arch::breakdown_controlled`) applies the cap and skips
off layers, so a manifest that exceeds `--ram-budget` after tics is also
rejected. A group cannot be switched off if it contains a frozen subtree, and a
subtree cannot be frozen inside an off group.

Validation with `.subs` v2 (F5.3): when the model is opened from a `.subs` v2,
`execution_map` keeps its entries. Freezing a subtree checks that each entry
of its roles has the affinity required by `subs_affinity(role)`, that its
density matches the declared subtree density (F5.2), and that the map's bytes
equal the tensor bytes. Unknown/overlapping subtrees and inconsistent maps are
rejected with explicit messages.

CLI flags (common to `chat`, `tics` and `bench`): `--tics-cap-experts N`,
`--tics-freeze SUBTREE` (repeatable/comma-separated), `--tics-layer-groups G`,
`--tics-disable-group K`. `cabrita tics --model … --verify-reversal --json`
runs apply → forward → revert → forward and reports `reversal.reversible`
(true when `reverted == baseline`) plus `reversal.tic_changed_output` (whether
the tic changed the output while active, independently of reversibility).
JSON output adds `tic_state`, `tic_reports` and `tic_budget`; control events go
to `.ops.jsonl` as `operator: "tic-control"`. Measurements, test coverage and
the full rationale are in
[`fase5-tics-control-arquitectura-presupuesto.md`](fase5-tics-control-arquitectura-presupuesto.md)
and [`benchmarks/results/tics_control.json`](https://github.com/unoangel27-oss/Cabrita/blob/main/benchmarks/results/tics_control.json).

### Audit log

Each transition writes a JSON line to `<model>.ops.jsonl` (by default, next to the `.ukj`; `--log-file` changes it):

```json
{"ts_ms":1763956940200,"operator":"stop-subparameter","target":"blk.10.ffn_*_exps",
 "tics_per_s":8.0,"state":"deployed","action":"deploy","rss_bytes":306708480}
```

`cabrita inspect <model> --log` first looks for `<model>.ops.jsonl` and, if it does not exist, the latest `~/.cabrita/logs/session-*.jsonl`. `cabrita tics --json` emits the same event to stdout.

### Vulkan backend

`--backend vulkan` replaces the CPU matvec with a WGSL compute shader over `wgpu` 0.19 (Vulkan backend):

- One workgroup of 256 threads per output row; each thread accumulates a part of the product and reduces in shared memory.
- Weights are uploaded once per tensor and cached in GPU; expert portions are addressed by byte offset.
- `--vulkan-cache-mb` limits the cache (default 4096 MB). If the tensor does not fit, it falls back to CPU for that tensor.
- `cabrita vulkan --probe` lists adapter, version and limits; `cabrita vulkan --selftest` compares F32/F16/Q2_K/Q3_K/Q6_K against CPU.
- CPU remains the default backend; Vulkan is explicit.

## 4. `.subs` Container

Same 88-byte preamble, magic `SUBS`. Two versions exist:

| Version | Payload | Embedded UKJ header | Runs standalone |
| --- | --- | --- | --- |
| 1 | padded to 64 bytes | no | no (needs the `.ukj`) |
| 2 | **dense**, no padding | yes | **yes** |

Version 2 turns the `.subs` into an execution map: it carries the role, the
routing affinity and the load order of every subparameter, so `cabrita chat`
and `cabrita serve` can open the model from the `.subs` alone, without the
`.ukj`. Version 1 is still readable (`verify`, `inspect`, repair), but it must
be regenerated to be executed standalone:

```sh
cabrita subs extract out/olmoe-q2_k-p8_p.ukj --subs-dir ~/.cabrita/models --force
# or, from the Python converter
PYTHONPATH=converter python3 -m ukj_convert subs extract out/olmoe-q2_k-p8_p.ukj
```

Header (v2):

```json
{
  "format": "SUBS",
  "version": 2,
  "model_id": "olmoe-q2_k-p8_p",
  "source": {
    "file": "olmoe-q2_k-p8_p.ukj",
    "size": 2562329332,
    "header_sha256": "…",
    "payload_sha256": "…",
    "payload_len": 2560980992
  },
  "execution": {
    "version": 1,
    "payload": "denso",
    "order": "load_order",
    "entries": 1560,
    "roles": {"attention": 512, "embedding": 8, "expert": 384, "norm": 520, "output": 8, "router": 128},
    "affinities": {"attention": 512, "embedding": 8, "experts": 384, "norm": 520, "output": 8, "router": 128}
  },
  "ukj_header": { "format": "UKJ", "tensors": [ … ] },
  "entries": [
    {
      "tensor": "blk.0.ffn_gate_exps.weight",
      "index": 3,
      "offset": 611234560,
      "nbytes": 11010048,
      "sha256": "…",
      "role": "expert",
      "affinity": "experts",
      "density": "p8_p",
      "load_order": 742,
      "row_start": 4096,
      "row_count": 512
    }
  ]
}
```

- `entries[].offset` is relative to the `.subs` payload. In v2 the entries are
  **contiguous and start at 0**: `offset[i+1] = offset[i] + nbytes[i]` and the
  last one closes exactly at `payload_len`. Version 1 keeps its 64-byte
  alignment rule.
- The v2 payload holds real copies of the subparameters with **no padding**
  (dense), so a v2 file may be a few MB smaller than a v1 of the same model:
  the padding disappears, but the embedded UKJ header is added.
- `ukj_header` is the original header verbatim: tokenizer, architecture,
  routes, tensor list and subparameter index. The offsets are retargeted to the
  dense payload when the model is opened, so no `.ukj` is needed.
- `execution` summarises the map. `version: 1` is the map schema version,
  `payload: "denso"` the layout, `order: "load_order"` the only supported
  order, `entries` the entry count, and `roles`/`affinities` the counts that
  must match the entries.
- `source.header_sha256` and `source.payload_sha256` identify the exact
  `.ukj` it was extracted from. If they do not match, the `.subs` is **out of
  sync**.
- Default path: `$CABRITA_HOME/models/<model_id>/subs.subs`, or
  `~/.cabrita/models/<model_id>/subs.subs` if there is no `CABRITA_HOME`.
- The `.subs` is regenerated from the `.ukj`; it does not need the original
  GGUF.

### 4.1 Execution map

Three new fields describe *what* each copy is for and *when* to load it:

| Field | Meaning |
| --- | --- |
| `role` (rol) | Architectural role of the copy: `embedding`, `attention`, `router`, `shared`, `expert`, `norm`, `output` or `other`. |
| `affinity` (afinidad) | Routing destination that consumes it: `embedding`, `attention`, `router`, `shared`, `experts`, `norm`, `output` or `dense`. |
| `load_order` (orden de carga) | Position in the execution order: `0..n-1`, a permutation of all entries. |

`load_order` walks the model in the order it runs: embeddings, then layer by
layer (norms, attention, router, shared experts, experts ordered by
subparameter index), and finally the output norm and the output projection.
The entry list itself stays in payload order, so offsets keep growing; the
order is an explicit permutation so a tool can prefetch, pin or stream the
copies in execution order without re-sorting the file.

Affinity depends only on the role: `expert → experts`, `router → router`,
`shared → shared`, `attention → attention`, `embedding → embedding`,
`output → output`, `norm → norm` and `other → dense`. Both Rust and Python
validate the pair, so an unknown role, an affinity that does not match, a
duplicated `load_order` or a map whose counts do not match the entries makes
the file invalid.

### 4.2 Prefetch from the map

The runtime builds a per-layer prefetch plan from the `.subs` v2 map: expert
slabs (`role=expert`) are grouped by layer in `load_order`; when layer L starts,
`MADV_WILLNEED` is issued for the slabs of the next enabled layer so they overlap
with L. Layer 0 is not prefetched because it is needed immediately. It is
**opt-in** because the F5.3.b measurements show no measurable gain:

| Variable | Effect |
| --- | --- |
| `CABRITA_SUBS_PREFETCH=1` | enables the per-layer prefetch (off by default) |
| `CABRITA_PREFETCH_MB` | budget per layer in decimal MB when enabled (default 64 = 64,000,000 B; `0` disables it) |

The budget of each layer is additionally capped at half its expert bytes: slabs
are taken in load order and the plan stops at the first slab that does not fit,
so no layer is ever prefetched whole and the total advised can never reach the
whole expert set. For OLMoE it advises 928,604,160 B out of 2,332,033,024 B of
expert bytes (39.8%). With `CABRITA_SUBS_PREFETCH=1`, `CABRITA_PREFETCH_MB=64`
the plan takes one slab of 40,000,000 B per layer in the unit test; the real
model uses its actual slab sizes (5.5–7.2 MB).

Measured with `out/olmoe-q2_k-p8_p.ukj` and a `.subs` v2 extracted from it
(2,562,329,332 B and 2,562,748,576 B; headers 1,348,220 B and 1,767,464 B),
Ryzen 7 5825U, 14.48 decimal GB RAM (13.5 GiB), Linux 6.14.0-37-generic,
release build. Before each process the target file is evicted with `mmap` +
`madvise(MADV_DONTNEED)` + `posix_fadvise(POSIX_FADV_DONTNEED)` and verified
with `mincore(2)` to have 0 resident pages (no root). Real route: `cabrita chat
<file> --prompt hi --max-tokens 1 --ctx 64 --no-memory --json --no-stream
--temperature 0` with default SHA-256 verification, n=9 per variant, shuffled
order, Welch two-sided approximate t:

| Run (default hash) | n | Load median (range) ms | Load mean ms | Prefill median (range) ms | Prefill mean ms |
| --- | ---: | --- | ---: | --- | ---: |
| `.ukj` | 9 | 9061.0 (8290.5–9448.1) | 9015.2 | 4969.2 (4447.0–6407.9) | 5208.2 |
| `.subs` v2, prefetch off (default) | 9 | 9145.6 (7837.0–9873.9) | 9019.9 | 5105.5 (4303.1–5723.4) | 5061.1 |
| `.subs` v2, prefetch on (64 MB/layer) | 9 | 9171.4 (8558.0–9371.9) | 9069.0 | 4637.0 (4446.2–6238.3) | 4914.6 |

`.subs` off vs `.ukj`: load +4.7 ms mean (t=0.021; p=0.983), prefill −147.0 ms
(t=−0.554; p=0.588). Prefetch on vs off: load +49.1 ms (t=0.246; p=0.810),
prefill −146.5 ms (t=−0.547; p=0.593). None is significant. Hashing dominates
load (~8.97–9.07 s median) and leaves the payload in page cache, so the later
prefill no longer reads the disk. Forcing cold weights after the hash with
`--drop-page-cache` gives prefill 5953.5 ms median (5864.6–7181.5) with
prefetch on vs 6227.9 ms (5770.2–6569.0) off: −50.2 ms mean (t=−0.301;
p=0.768), again not significant. The prefetch stays off by default; it is
implemented and bounded, not a measured win on this route.

The F5.3 load regression was the embedded UKJ header being parsed twice
(`SubsHeader` parsed it as `Value`, cloned it and parsed it again with
`from_value`). F5.3.b stores `ukj_header` as raw JSON (`Box<RawValue>`) and
parses it once to `Header`; `into_standalone_header` consumes the `.subs`
without cloning. With unverified open (`cabrita bench ... --json
--drop-page-cache`, `CABRITA_OPEN_PROFILE=1`, same external cold eviction,
n=9):

| Run (no hash) | n | Load median (range) ms | Load mean ms | Parse+validate+embedded median ms |
| --- | ---: | --- | ---: | ---: |
| `.ukj` | 9 | 60.0 (49.9–93.5) | 64.8 | 13.3 |
| `.subs` v2 new | 9 | 65.9 (41.1–99.2) | 67.6 | 14.2 |
| `.subs` v2 old (pre-F5.3.b) | 9 | 87.4 (57.6–112.8) | 87.3 | 32.6 |

Old `.subs` vs `.ukj`: +22.5 ms mean load (t=2.919; p=0.010), with
parse+validate+embedded explaining +20.8 ms (t=7.782; p<0.001) and `rest` not
significant (−1.3 ms; p=0.680). New vs old `.subs`: −19.7 ms mean load
(t=−2.036; p=0.060, borderline), parse+validate+embedded −17.1 ms
(t=−5.413; p=0.0001: parse −10.6 ms, embedded −6.3 ms), rest unchanged
(p=0.790). New `.subs` vs `.ukj`: +2.8 ms mean (t=0.313; p=0.759), no
significant regression. The old header-size difference is 1,767,464 B vs
1,348,220 B (+419,244 B, from the preamble length field).

Raw samples, commands and protocol: `benchmarks/results/f53b_subs_prefetch.json`
and `benchmarks/f53b_prefetch.py`; the script derives `<ukj>.subs` (and
regenerates it with `cabrita subs extract` if missing), while `--baseline-bin`
is optional and its suite is omitted with a warning when absent. Historical
F5.3 n=3 data remains in `benchmarks/results/subs_v2.json`.


## 5. Integrity and rejection

Three layers are validated:

1. **Header**: magic, version, declared sizes, SHA-256 of the header.
2. **Payload**: SHA-256 of the payload in the preamble.
3. **File**: final SHA-256 over preamble + header + payload.

In addition, the header is validated structurally: unique tensors, offsets within the payload and non-overlapping, contiguous subparameters that sum `nbytes`, coherent density, `partes`/`parte` consistent with each other, routes that cover all tensors exactly once, operators with valid name and default density.

A truncated file, with wrong magic, with altered header or payload is rejected with a concrete message; it never loads halfway. `cabrita inspect` validates header and trailer by default; `--deep` adds the payload. `cabrita chat` verifies payload and trailer by default; `--no-verify-payload` skips it with an explicit warning.

Small updates are written through a checkpoint: the previous file is copied to `<file>/checkpoints`, the new content goes to a temporary file, and the checkpoint is restored if validation fails. This applies to `.subs` repair, world restore and router retraining.

Density only redistributes the subparameter index; the payload is not
requantized. The gpt-oss-20b artifacts `out/gpt-oss-20b-p8_p.ukj` (3672
subparameters) and `out/gpt-oss-20b-p12_p.ukj` (5508) share the same payload
(`94897a76…f103d9ffc5`, 11,605,483,776 bytes) and differ only in the header
size (11,615,242,616 vs 11,615,383,698 bytes).

## 6. CLI

### Python (`ukj-convert`)

```bash
# convert and materialize .subs
./bin/ukj-convert convert model/olmoe-q2_k.gguf -p p3_p -o out/olmoe-q2_k-p3_p.ukj

# gpt-oss-20b: same command, architecture detected from the GGUF
./bin/ukj-convert convert model/gpt-oss-20b-Q4_K_S.gguf -p p8_p -o out/gpt-oss-20b-p8_p.ukj
./bin/ukj-convert convert model/gpt-oss-20b-Q4_K_S.gguf -p p12_p -o out/gpt-oss-20b-p12_p.ukj

# inspect routes, tensors and checksums
./bin/ukj-convert inspect out/olmoe-q2_k-p3_p.ukj --tensors
./bin/ukj-convert inspect out/olmoe-q2_k-p3_p.ukj --json

# validate payload and .subs
./bin/ukj-convert verify out/olmoe-q2_k-p3_p.ukj --subs

# extract, verify or repair .subs
./bin/ukj-convert subs extract out/olmoe-q2_k-p3_p.ukj
./bin/ukj-convert subs verify out/olmoe-q2_k-p3_p.ukj
./bin/ukj-convert subs repair out/olmoe-q2_k-p3_p.ukj
```

### Rust (`cabrita`)

```bash
cd rust
cargo build --release
./target/release/cabrita inspect ../out/olmoe-q2_k-p3_p.ukj --tensors
./target/release/cabrita inspect ../out/olmoe-q2_k-p3_p.ukj --json --subs
./target/release/cabrita verify ../out/olmoe-q2_k-p3_p.ukj

# chat native on CPU, streaming and metrics
./target/release/cabrita chat ../out/olmoe-q2_k-p1_p.ukj \
  --prompt "Write a Python function that sums two numbers" --system "Answer in Spanish, briefly." --max-tokens 64 --ctx 512

# deterministic bank (no sampler)
./target/release/cabrita bench ../out/olmoe-q2_k-p1_p.ukj --tokens 32 --json

# world router + route plan + measured RAM
./target/release/cabrita route ../out/olmoe-q2_k-p1_p.ukj \
  --worlds ../worlds/olmoe.json --eval
./target/release/cabrita route ../out/olmoe-q2_k-p1_p.ukj \
  --worlds ../worlds/olmoe.json \
  --text "write a Python function" --load --unload

# chat: the router picks the world from the prompt (no --world)
./target/release/cabrita chat ../out/olmoe-q2_k-p1_p.ukj \
  --prompt "Write a Python function that sums two numbers" --max-tokens 32

# inference restricted to the experts measured in a world (forced)
./target/release/cabrita chat ../out/olmoe-q2_k-p1_p.ukj \
  --prompt "Write a Python function that sums two numbers" --world codigo --no-stream

# tics + stop-subparameter + audit
./target/release/cabrita tics --demo --json
./target/release/cabrita chat ../out/olmoe-q2_k-p1_p.ukj --tics \
  --tics-normal 2 --tics-anomalous 20 --log
./target/release/cabrita inspect ../out/olmoe-q2_k-p1_p.ukj --log

# architecture tics (F5.4): cap experts, freeze subtree, switch layer groups
./target/release/cabrita chat ../out/olmoe-q2_k-p8_p.ukj --prompt hi \
  --tics-cap-experts 1 --expert-cache-mb 0 --no-stream --json
./target/release/cabrita chat ../out/olmoe-q2_k-p8_p.ukj --prompt hi \
  --tics-layer-groups 2 --tics-disable-group 0 --expert-cache-mb 0 --no-stream
./target/release/cabrita chat ../out/tiny-olmoe-subtrees.ukj --prompt hi \
  --tics-freeze experts --json
./target/release/cabrita tics --model ../out/olmoe-q2_k-p8_p.ukj \
  --tics-cap-experts 1 --tics-freeze output --verify-reversal --json
./target/release/cabrita chat ../out/olmoe-q2_k-p8_p.ukj --no-verify-payload \
  --ram-budget 512 --expert-cache-mb 256 --tics-freeze expert --prompt hi

# world taxonomy: backup, restore with rollback and light retraining
./target/release/cabrita world backup --worlds ../worlds/olmoe.json
./target/release/cabrita world restore --worlds ../worlds/olmoe.json \
  --backup ../worlds/backups/olmoe-YYYYMMDDTHHMMSS.mmmZ.json
./target/release/cabrita world retrain --worlds ../worlds/olmoe.json --eval --json

# reproducible evaluation and OpenAI-compatible server
./target/release/cabrita eval perplexity ../out/olmoe-q2_k-p1_p.ukj \
  --text ../benchmarks/corpus.txt --ctx 512 --json
./target/release/cabrita eval qa ../out/olmoe-q2_k-p1_p.ukj \
  --data ../benchmarks/qa.jsonl --ctx 512 --json

# architecture manifest validation with stable codes (F5.5)
./target/release/cabrita schema ../out/gpt-oss-20b-p8_p-manifest.ukj --json
./target/release/cabrita schema ../out/model.ukj --require-manifest --ram-budget 2048

# quality gate: schema + perplexity + top-1 vs master + task suite (F5.5)
./target/release/cabrita gate ../out/gpt-oss-20b-p8_p-manifest.ukj \
  --text ../benchmarks/corpus.txt --master ../out/gpt-oss-20b-p8_p.ukj \
  --qa ../benchmarks/qa.jsonl --ctx 512 --json

# candidate architecture bank: build + measure + compare in one table (F5.6)
./target/release/cabrita banco \
  --candidata p8=p8.json,../out/olmoe-q2_k-p8_p.ukj \
  --candidata p1=p1.json,../out/olmoe-q2_k-p1_p.ukj \
  --text ../benchmarks/corpus.txt --master ../out/olmoe-q2_k-p8_p.ukj \
  --qa ../benchmarks/qa.jsonl --ctx 512 --runs 3 --drop-page-cache \
  --json banco.json
./target/release/cabrita banco --candidata alpha=a.json,../out/model.ukj \
  --out-dir out/banco --build-only --json build.json   # solo construir y validar
./target/release/cabrita serve ../out/olmoe-q2_k-p1_p.ukj \
  --addr 127.0.0.1:8080 --ctx 512 --worlds ../worlds/olmoe.json

# HTTPS with a local certificate
./target/release/cabrita serve ../out/olmoe-q2_k-p1_p.ukj \
  --addr 127.0.0.1:8443 --tls-cert cert.pem --tls-key key.pem

# distribution
bash scripts/package_linux.sh          # dist/Cabrita-<version>-x86_64.AppImage
bash scripts/package_windows_cross.sh  # dist/cabrita.exe cross-built on Linux (mingw-w64)
powershell -File scripts/package_windows.ps1  # dist/cabrita.exe native build on Windows

# degradation experiment p1_p…p12_p (perplexity + QA)
python3 scripts/run_degradation.py --base ../out/olmoe-q2_k-p1_p.ukj --ctx 512

# full conversions p1_p…p8_p and payload comparison
python3 scripts/check_full_conversions.py --gguf ../olmoe-q2_k.gguf \
  --reference ../out/olmoe-q2_k-p1_p.ukj

# Vulkan backend (CPU is still the default)
./target/release/cabrita vulkan --probe
./target/release/cabrita vulkan --selftest
./target/release/cabrita bench ../out/olmoe-q2_k-p1_p.ukj --tokens 16 \
  --backend vulkan --vulkan-cache-mb 4096
```

`--subs-dir` changes the model root (by default `~/.cabrita/models`). `cabrita verify --quick` omits the payload SHA-256. `cabrita chat` uses mmap and dequantizes per block: there is no full model copy in RAM. `chat` trains the router with `--worlds` (by default it looks for `worlds/olmoe.json` or `../worlds/olmoe.json`) and masks the experts of the chosen world; if the text does not exceed the threshold, it warns and uses the base model. `--world` forces a world; `--mask-all` and `--no-renorm` are diagnostics. `--tics` activates the tic engine and `--log` writes `<model>.ops.jsonl`; `inspect --log` shows it. `--backend vulkan` is explicit and `--vulkan-cache-mb` limits the GPU weight cache. `cabrita world backup` copies the taxonomy with a SHA-256 manifest; `world restore` validates the backup and rolls back to `<worlds>/checkpoints` on failure; `world retrain` trains the linear router and writes `<worlds>.router.json`. `cabrita serve` accepts one or more `.ukj` files; each model is loaded once, `/v1/models` lists them all and a request picks one by `model` (unknown names return 404). Each connection runs in its own thread and each model has a mutex, so different models answer concurrently and requests to the same model are serialized. It exposes `/v1/models`, `/v1/chat/completions` and `/v1/completions` plus an embedded GUI at `/`; the GUI lists worlds, opens a world and deploys its expert ranges. HTTPS is enabled with `--tls-cert`/`--tls-key`, and `--api-key` protects `/v1/*` and `/api/*`.

**Multi-model acceptance (F2.2).** Scope: N `.ukj` files loaded once, one session per model; a request selects its model with `model`; an unknown name returns 404 with the available list; `/v1/models` and `/api/status.models` list every model; connections run concurrently and requests to the same model are serialized. Covered by `cli_serve_multiple_models_and_unknown_model_404` (two models, unknown-model 404, two simultaneous requests and a `/health` check afterwards). Out of scope: batch inference (one prompt per request) and sharing one GPU cache across models.

## 7. Real results (OLMoE q2_K)

Test model: `allenai/OLMoE-1B-7B-0924-Instruct-GGUF`, `olmoe-1b-7b-0924-instruct-q2_k.gguf`, 2.562.763.232 bytes.

| Check | Result |
|---|---|
| GGUF read | v3, 195 tensors, 38 metadata |
| Parameters | 6.919.161.856 |
| UKJ payload | 2.560.980.992 bytes (2.56 GB decimal) |
| SHA-256 payload | `25e12a6e…e0acee02` (identical in `p1_p` and `p3_p`) |
| Roundtrip | 195/195 tensors identical to the GGUF, byte to byte |
| `p1_p` | 195 subparameters |
| `p3_p` | 585 subparameters |
| `p1_p` conversion without `.subs` | ~15.5 s |
| `p3_p` conversion with `.subs` | ~35 s (includes extraction and verification) |
| `cabrita inspect --subs` | ~11 s on release |
| Repair of deleted `.subs` | ~35 s; action `created` |
| Repair of corrupted `.subs` | ~40 s; action `repaired` |

The payload matches the GGUF in this model because its offsets were already multiples of 64. If a GGUF brings offsets at 32, the converter inserts padding up to 64; the tensors are still identical, but the full payload no longer is a contiguous copy of the GGUF.

### Native inference (without llama.cpp)

Own engine in `rust/src/model.rs`, `quant.rs`, `tokenizer.rs` and `chat.rs`: mmap over the payload, Q2_K/Q3_K/Q6_K dequantization per block, parallel matvec, RoPE, KV cache, MoE top-8 and sampler with temperature/top-k/top-p.

| Check | Result |
|---|---|
| Dequantization vs numpy reference | Q2_K/Q3_K/Q6_K identical (diff 0.0) |
| Logits vs numpy OLMoE reference | `max_abs_diff=2.7e-5`, `mean_abs_diff=4e-6` |
| Tokenizer vs Hugging Face | 80/80 strings |
| `p1_p` chat (25 token prompt, ctx 128) | prefill ~11.5 s · decode 2.3 tok/s · RSS 1.39 GB |
| `p3_p` chat | prefill ~8.9 s · decode 2.5 tok/s · RSS ~1.4 GB |
| `p5_p` chat | prefill ~8.5 s · decode 3.1 tok/s · RSS ~1.4 GB |
| KV cache | 32 MB at ctx 128 (128 MB at ctx 512) |

RSS measured with `/usr/bin/time -v`; the old 1.88 GB figure does not reproduce and was corrected after independent verification.

`p1_p`, `p3_p` and `p5_p` share the payload byte for byte; `pN_p` only changes the subparameter splitting, not the weights.

### Densities `p1_p`…`p12_p`, degradation threshold (F1.2)

Experiment of 2026-11-25 with `scripts/run_degradation.py`: every density is produced from the same `olmoe-q2_k-p1_p.ukj` (header-only rewrite, `converter/tools/resplit_density.py`), then evaluated with `cabrita eval perplexity` on `benchmarks/corpus.txt` (160 tokens) and `cabrita eval qa` on `benchmarks/qa.jsonl` (10 items), ctx 512, `p1_p` as baseline.

!!! info "Resolution of these numbers"

    Perplexity is computed over **160 tokens**; the corpus file is **798
    bytes**. QA is computed over **10 questions**, so 80.0% means **8/10** and
    **one answer moves QA by 10 percentage points** — exactly the width of the
    ≥10% / −10 pp rule. Differences smaller than a step cannot be measured with
    this suite.

| Density | Subparameters | Perplexity | Δ vs `p1_p` | QA | Δ QA |
|---|---:|---:|---:|---:|---:|
| `p1_p` | 195 | 20.870 | +0.0% | 80.0% | +0.0 pp |
| `p2_p` | 390 | 20.870 | +0.0% | 80.0% | +0.0 pp |
| `p3_p` | 585 | 20.870 | +0.0% | 80.0% | +0.0 pp |
| `p4_p` | 780 | 20.870 | +0.0% | 80.0% | +0.0 pp |
| `p5_p` | 975 | 20.870 | +0.0% | 80.0% | +0.0 pp |
| `p6_p` | 1170 | 20.870 | +0.0% | 80.0% | +0.0 pp |
| `p7_p` | 1365 | 20.870 | +0.0% | 80.0% | +0.0 pp |
| `p8_p` | 1560 | 20.870 | +0.0% | 80.0% | +0.0 pp |
| `p9_p` | 1755 | 20.870 | +0.0% | 80.0% | +0.0 pp |
| `p10_p` | 1950 | 20.870 | +0.0% | 80.0% | +0.0 pp |
| `p11_p` | 2145 | 20.870 | +0.0% | 80.0% | +0.0 pp |
| `p12_p` | 2340 | 20.870 | +0.0% | 80.0% | +0.0 pp |

The twelve variants carry the same payload and the same weights: `p_p` only changes how each tensor is cut into subparameters. The measured consequence is that the quality cliff §4 was looking for does not exist up to `p12_p`; what grows is the cost — 195 subparameters per step, 2,340 in `p12_p`, and a bigger subparameter index in the header — with no gain in perplexity or QA. Hence the decision recorded in D55: `p8_p` stays the official ceiling and `p9_p`–`p12_p` remain experimental by cost, not by quality. The rule set in advance (a variant counts as degraded at ≥10% perplexity or ≤−10 QA points) never triggers, so there is no threshold density to publish.

### Full conversions from the GGUF (`p1_p`…`p8_p`)

`scripts/check_full_conversions.py` converts the real GGUF once per density (not a header rewrite), verifies each container and compares its payload SHA-256 with `p1_p`:

| Density | File bytes | Payload bytes | Tensors | Payload SHA-256 | `cabrita verify` | Seconds |
|---|---:|---:|---:|---|---:|---:|
| `p1_p` | 2,562,220,570 | 2,560,980,992 | 195 | same | yes | 52 |
| `p2_p` | 2,562,236,261 | 2,560,980,992 | 195 | same | yes | 51 |
| `p3_p` | 2,562,251,808 | 2,560,980,992 | 195 | same | yes | 33 |
| `p4_p` | 2,562,267,542 | 2,560,980,992 | 195 | same | yes | 33 |
| `p5_p` | 2,562,283,024 | 2,560,980,992 | 195 | same | yes | 29 |
| `p6_p` | 2,562,298,476 | 2,560,980,992 | 195 | same | yes | 30 |
| `p7_p` | 2,562,313,731 | 2,560,980,992 | 195 | same | yes | 29 |
| `p8_p` | 2,562,329,323 | 2,560,980,992 | 195 | same | yes | 30 |

The eight containers are valid and share the payload `25e12a6e…e0acee02`; the file only grows with the subparameter index (+108,753 bytes from `p1_p` to `p8_p`). The source GGUF (2,562,763,232 bytes) lives outside the repository and is never committed.

!!! note "Regenerated artifacts (M5): why `p1_p` has two byte counts"

    This table reports `p1_p` = 2,562,220,570 bytes, while the `q*` table below
    reports 2,562,220,548. Both are correct: `conversions` **regenerated** the
    `.ukj` files from the GGUF with a header listing `p1_p`…`p12_p`, which is
    **22 bytes longer** than the Phase 0 header (eight allowed densities). The
    payload — and its SHA-256 — is identical in both. The original output
    folders were deleted, so neither artifact is reproducible in place.
    Quality: perplexity over **160 tokens**, QA over **10 questions** (80.0% =
    8/10; one answer = 10 pp).

`--continue-irregular` on the full model: the flag converts without error and reports `continued_tensors: 0` for OLMoE q2_K, because all 195 tensors always split into at least 12 valid subparameters. A `p12_p` file built this way loads and answers (`chat --prompt "Say hi" --max-tokens 2` → `"Hello"`, RSS 1.49 GB). The irregular path itself (tensors that cannot be split) is covered by the `tiny-olmoe` fixture: 5 norms of 16 B become 20 independent parameters of 4 B and the model chats with them.

### Quality/performance table `q*` × `p_p`

`converter/tools/bench_public.py` runs three fixed prompts (16 tokens, ctx 512) through `cabrita bench` and adds the same perplexity and QA suite; results in `benchmarks/results/q_star.{json,md}`.

| Model | `q*` | `p_p` | tok/s | TTFT ms | Latency ms | RSS MB | Perplexity | QA |
|---|---|---|---:|---:|---:|---:|---:|---:|
| `olmoe-q2_k-p1_p.ukj` | q2_k | `p1_p` | 2.72 | 8301 | 14207 | 2124.3 | 20.870 | 80.0% |
| `olmoe-q2_k-p3_p.ukj` | q2_k | `p3_p` | 2.67 | 9900 | 15918 | 2124.9 | 20.870 | 80.0% |
| `olmoe-q2_k-p5_p.ukj` | q2_k | `p5_p` | 2.93 | 7704 | 13185 | 2123.8 | 20.870 | 80.0% |
| `olmoe-q2_k-p8_p.ukj` | q2_k | `p8_p` | 2.61 | 8238 | 14362 | 2124.4 | 20.870 | 80.0% |

!!! note "Resolution and regenerated artifacts"

    Perplexity: **160 tokens**; QA: **10 questions**, so 80.0% = **8/10** and
    one answer = **10 pp**. The `p1_p` measured here is the Phase 0 file
    (2,562,220,548 bytes), 22 bytes smaller than the regenerated `p1_p` in the
    conversions table above, whose header lists `p1_p`…`p12_p`; the payload
    SHA-256 is the same.

The spread in tokens/s (2.61–2.93) and TTFT (7.7–9.9 s) is run-to-run noise on the same CPU: all four models do the same arithmetic over the same payload. RSS stays at 2.12 GB because the whole 2.56 GB payload is mapped and touched during the three prompts. `q*` and `p_p` are independent: `q*` fixes the bits per weight, `p_p` fixes how many subparameters each tensor is cut into.

### Router and routes

Taxonomy of 8 worlds in `worlds/olmoe.json` (code, math, cooking, travel, health, law, science, languages). The tiny router is trained with labeled examples; the novelty gate uses centroids and a noise class.

| Check | Result |
|---|---|
| Held-out accuracy (24 reserved examples) | 23/24 = 95.8% |
| Query "write a Python function…" | world `codigo`, p=88.2% |
| Query "rust error" | world `codigo`, p=89.0% |
| Nonsensical query | incomplete mode, similarity 0.05 |
| World plan (16 experts/layer) | 811.9 MB of 2.56 GB = 31.7% |
| RAM after loading the plan | 28.2 MB → 840.2 MB |
| Plan download | 840.2 MB → 63.5 MB |
| Chat restricted to `codigo` | RSS 817 MB (vs 1.39 GB full) |
| Chat restricted to `codigo`+`matematicas` | 19 experts/layer · RSS 885.2 MB |
| `chat` without `--world` (automatic router) | `Code 88% · 16 experts/layer` · RSS 819 MB |
| `chat --mask-all` (diagnostic) | 64 experts/layer · RSS 1.83 GB |

The experts per layer were measured with `examples/experts.rs`, which runs the real OLMoE router on examples from each world. The worlds share many experts: OLMoE has no clean separation by topic, so per-layer masks are the honest label, not an arbitrary partition.

!!! info "What a router percentage measures (the published 89%)"

    The figures `p=88.2%`, `Code 88%` and **`89%`** are the linear router's
    **confidence for one concrete prompt**, not a model quality metric. They
    are reproducible and prompt-dependent:
    `cabrita route ../out/olmoe-q2_k-p1_p.ukj --worlds ../worlds/olmoe.json --text "rust error"`
    prints `mundo: codigo … p=89.0%` with the candidate list
    (`codigo 89% · cocina 3% · idiomas 2% · derecho 2%`). The 89% shown in the
    TikTok videos is exactly this value for the prompt `rust error`, and the
    same line appears in the real `cabrita chat` capture. The held-out router
    accuracy above (95.8%) is the separate, model-level quality figure.

### OpenAI-compatible API, GUI and distribution

| Check | Result |
|---|---|
| Endpoints | `/v1/models`, `/v1/chat/completions` (JSON and SSE), `/v1/completions` (JSON and SSE), `/health`, `/api/status`, `/api/worlds`, `/api/worlds/deploy`, `/api/worlds/retrain`, embedded GUI at `/` |
| Integration test | `cli_serve_openai_and_gui`: models, chat, streaming, completions, 401 without key, GUI HTML, world list, deploy and retrain |
| HTTPS | `--tls-cert`/`--tls-key` with rustls 0.23; `curl -k https://127.0.0.1:18443/api/status` returns JSON |
| `/api/status` on the fixture | `{"ctx":64,"density":"p8_p","experts":2,"heads":1,"hidden":4,"layers":1,"model":"tiny-olmoe-p8_p","payload_bytes":9344,"rss_mb":17.19,"top_k":1,"uptime_s":31}` |
| AppImage | `dist/Cabrita-0.1.0-x86_64.AppImage`, 5.1 MB; `--version` → `cabrita 0.1.0` |
| Windows `.exe` | `dist/cabrita.exe`, 21 MB, PE32+; imports only `kernel32`, `msvcrt`, `user32`, `d3dcompiler_47`… (no mingw runtime DLLs) |

The server is single-threaded over a plain `TcpListener`: each request is served
in order, which keeps the KV cache and the loaded world consistent, and every
socket carries a 30 s read/write timeout so an idle client cannot block the GUI
and the API.

!!! warning "Security: what `--api-key` covers"

    With `--api-key`, `/v1/*` **and** `/api/*` require
    `Authorization: Bearer <key>`. Only the GUI (`/`) and `/health` answer
    without a key, and the GUI receives the key so its own calls work. CORS
    headers are returned only to the instance's own origin (`Origin` must
    equal `scheme://Host`): a page from another site gets no
    `Access-Control-Allow-Origin`, cannot read responses and cannot pass the
    preflight of `POST /api/worlds/deploy` or `/api/worlds/retrain`. The
    default bind address is `127.0.0.1`: keep it local.

!!! note "The Windows `.exe` was never executed"

    `dist/cabrita.exe` is validated only as a binary: PE32+ header,
    architecture and imported DLLs (`kernel32`, `msvcrt`, `user32`,
    `d3dcompiler_47`…). The build machine has neither Windows nor Wine, so no
    one has run it or its GUI/API on Windows. The AppImage, in contrast, was
    run: `--version` and `serve --help`.

### Tics, `continue parameter` and Vulkan

| Check | Result |
|---|---|
| Real tics (16 layers, thresholds 1/5) | 16 deploys of 145,764,352 bytes/layer at 8 tics/s |
| Offload after silence (thresholds 2/20) | 16 `offload` + 32 `deploy` in 3 turns |
| Audit log | `<model>.ops.jsonl`, readable with `inspect --log` |
| `continue parameter` (fixture) | 5 norms of 16 B → 20 parameters of 4 B; loads and generates |
| Vulkan selftest F32/F16/Q2_K/Q3_K/Q6_K | max relative difference 5.352e-6 |
| CPU vs Vulkan (16 tokens) | same text; CPU 2.53 tok/s · Vulkan 2.64 tok/s |
| Prefill CPU vs Vulkan | 9562 ms · 10924 ms |
| RSS CPU vs Vulkan | 2.12 GB · 2.47 GB |

Vulkan does not accelerate this OLMoE on Renoir: the bottleneck is the bandwidth and the initial weight upload. The phase value is that the GPU path exists, gives the same result and is ready for hardware with more memory.

### Architecture tics under a RAM budget (F5.4)

Measured with `out/olmoe-q2_k-p8_p.ukj` (2,562,329,332 B file, 16 layers, 64
experts, top-k 8, q2_k/p8_p), Ryzen 7 5825U, 13.5 GB RAM, NVMe, release build,
`cabrita chat` from `/tmp` (no `worlds/olmoe.json`, full model, no router
mask), 3 repetitions, `--drop-page-cache`, `--no-verify-payload --ctx 512
--expert-cache-mb 0 --prompt hi --max-tokens 2 --temperature 0 --seed 42
--no-stream --json`; medians (decimal MB = 1e6 B):

| Case | Peak RSS | Δ RSS | Prefill | Decode |
|---|---:|---:|---:|---:|
| No tics | 1377.34 MB | — | 6763.47 ms | 990.87 ms |
| `--tics-cap-experts 1` | 567.64 MB | −809.70 MB (−58.8 %) | 2539.86 ms | 422.25 ms |
| `--tics-layer-groups 2 --tics-disable-group 0` | 722.15 MB | −655.19 MB (−47.6 %) | 3767.73 ms | 604.71 ms |
| `--tics-freeze attention` | 1377.37 MB | +0.04 MB (0.0 %) | 6578.65 ms | 930.97 ms |

The cap and the off layer group save memory/time because they execute fewer
weights; their outputs change while active and become bit-identical to the
baseline after reverting. Freezing `attention` keeps output identical and does
not save RAM by itself (it pins and reserves pages). Rejection under
`--ram-budget 512 --expert-cache-mb 256 --tics-freeze expert` exits 3 with
`no cabe en --ram-budget 512 MB: faltan 2054 MB para el tic congelar subárbol
'expert' (residente planificado 2566 MB = caché de expertos 256 MB + congelado
2076 MB + KV 134 MB + activaciones 36 MB + base 64 MB)`; the MB breakdown adds
up to the rounded total (largest-remainder rounding). Raw runs:
[`benchmarks/results/tics_control.json`](https://github.com/unoangel27-oss/Cabrita/blob/main/benchmarks/results/tics_control.json).

## 8. Interoperability and tests

- `converter/tests/` (Python, `unittest`): 51 tests of densities, `p1_p`, `p3_p`, `p5_p`, roundtrip, header, `partes`/`parte`, `.subs` v1/v2, rejection of invalid files, `--continue-irregular`, density re-splitting and splitting into parts.
- `rust/tests/ukj.rs`: 22 tests of parser, `inspect`, extraction, verification, repair, desync, truncation, world backup/restore/retrain, checkpoints, evaluation, OpenAI server/GUI, multi-model serving with concurrent requests, automatic routing of `chat` (world chosen, missing world and incomplete mode) and split-model loading equal to the single file.
- `rust/src/*` (36 tests): dequantization, matvec, tokenizer, RMSNorm, RoPE, sampler, router, route planes, tics/transitions, operator log, checkpoints, evaluation, embedded GUI, persistence and `continue parameter`.
- Independent reference: `ref_olmoe.py` (numpy, without llama.cpp) compares the Rust engine logits tensor to tensor.
- The `.subs` generated by Python is verified with Rust and vice versa; tested with the fixture and with real OLMoE.
- Small fixtures: `rust/tests/fixtures/tiny.gguf`, `tiny.ukj`, `tiny.subs` and `out/tiny-olmoe-p8-continue.ukj` for reassembly.

## 9. Limits of this phase

- The OpenAI-compatible HTTP API and the persistent memory `.mem` are implemented. There is no batch endpoint: each request carries one prompt. Several models are served at once; requests to the same model are serialized.
- Vulkan uses a single device, no GPU batching or multi-GPU. The weight cache has a cap (`--vulkan-cache-mb`, 4096 MB default); if a tensor does not fit, that tensor falls back to CPU.
- No requantization: `p_p` only splits; the bits are those of the GGUF.
- The automatic routes of the `.ukj` remain per layer; the semantic taxonomy lives in `worlds/olmoe.json` and uses expert masks.
- Tics use a 1 s window and default thresholds 2/s and 20/s; per-hardware calibration is still manual (`--tics-normal`, `--tics-anomalous`).
- The full payload is only a contiguous copy of the GGUF if its offsets were already multiples of 64; what is guaranteed is tensor to tensor.
- Restricted inference to a world is coherent but not identical to the full model: by limiting the MoE the available experts per token change.

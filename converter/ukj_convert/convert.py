"""Conversor GGUF → UKJ v1."""

from __future__ import annotations

import hashlib
import json
import os
import re
import struct
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

from .container import open_ukj
from .format import (
    ALIGN,
    MAGIC,
    PREAMBLE,
    PREAMBLE_LEN,
    VERSION,
    UkjError,
    align_up,
    build_routes,
    default_operators,
    DENSITY_ROLE_SELECTORS,
    density_code,
    density_for_role,
    density_table,
    json_bytes,
    json_safe,
    parse_density,
    parse_density_map,
    plan_subs,
    resolve_density_map,
    read_exact,
    slugify,
    strip_density_subtrees,
    tensor_role,
    utc_now,
    validate_header,
    build_embedded_worlds,
)
from .gguf import GGML_TYPES, GGUFReader

CHUNK = 16 * 1024 * 1024

GGUF_FILE_TYPE = {
    0: "f32",
    1: "f16",
    2: "q4_0",
    3: "q4_1",
    7: "q8_0",
    8: "q5_0",
    9: "q5_1",
    10: "q2_k",
    11: "q3_k_s",
    12: "q3_k_m",
    13: "q3_k_l",
    14: "q4_k_s",
    15: "q4_k_m",
    16: "q5_k_s",
    17: "q5_k_m",
    18: "q6_k",
}


def detect_quantization(reader: GGUFReader, stem: str) -> str:
    m = re.search(r"(iq\d+_[a-z0-9]+|q\d+_k(?:_[sml])?|q\d+_\d|bf16|f16|f32)", stem.lower())
    if m:
        return m.group(1)
    ft = reader.metadata.get("general.file_type")
    if isinstance(ft, int) and ft in GGUF_FILE_TYPE:
        return GGUF_FILE_TYPE[ft]
    return "desconocida"


def _iter_entry_bytes(reader: GGUFReader, entry: Dict[str, Any], chunk: int = CHUNK):
    """Bytes de una entrada del layout.

    Una entrada normal copia el tensor GGUF completo. Una entrada creada por
    `continue parameter` copia solo su rango de origen, de modo que varias
    entradas independientes comparten el mismo tensor fuente.
    """
    by_name = {t.name: t for t in reader.tensors}
    source = entry.get("continued_from")
    if source is None:
        yield from reader.iter_tensor_bytes(by_name[entry["name"]], chunk=chunk)
        return
    t = by_name[source]
    start = int(entry.get("source_offset", 0))
    remaining = int(entry["nbytes"])
    if start + remaining > t.nbytes:
        raise UkjError(
            f"corte de '{source}' fuera del tensor: {start}+{remaining} > {t.nbytes}"
        )
    reader.f.seek(reader.data_start + t.offset + start)
    while remaining:
        b = reader.f.read(min(chunk, remaining))
        if not b:
            raise UkjError(f"GGUF truncado al leer el corte de '{source}'")
        remaining -= len(b)
        yield b


def _hash_layout(
    reader: GGUFReader, layout: List[Dict[str, Any]]
) -> tuple[str, Dict[str, str]]:
    """SHA-256 del payload UKJ (con padding a 64) y de cada tensor.

    El payload se recompone en el orden físico del GGUF, alineando cada
    tensor a 64 bytes; los bytes de cada tensor no cambian.
    """
    h_payload = hashlib.sha256()
    hashes: Dict[str, str] = {}
    pos = 0
    for entry in layout:
        off = int(entry["offset"])
        if off < pos:
            raise UkjError("layout de tensores solapado")
        if off > pos:
            h_payload.update(b"\0" * (off - pos))
        h = hashlib.sha256()
        for b in _iter_entry_bytes(reader, entry):
            h.update(b)
            h_payload.update(b)
        hashes[entry["name"]] = h.hexdigest()
        pos = off + int(entry["nbytes"])
    payload_len = int(reader_layout_len(layout))
    if payload_len < pos:
        raise UkjError("layout de tensores excede el payload")
    if payload_len > pos:
        h_payload.update(b"\0" * (payload_len - pos))
    return h_payload.hexdigest(), hashes


def reader_layout_len(layout: List[Dict[str, Any]]) -> int:
    if not layout:
        return 0
    last = layout[-1]
    return align_up(int(last["offset"]) + int(last["nbytes"]), ALIGN)


def _write_payload_layout(
    reader: GGUFReader,
    layout: List[Dict[str, Any]],
    out,
    payload_len: int,
    file_hasher=None,
) -> str:
    h = hashlib.sha256()
    pos = 0
    for entry in layout:
        off = int(entry["offset"])
        if off < pos:
            raise UkjError("layout de tensores solapado")
        if off > pos:
            zeros = b"\0" * (off - pos)
            out.write(zeros)
            h.update(zeros)
            if file_hasher is not None:
                file_hasher.update(zeros)
        for b in _iter_entry_bytes(reader, entry):
            out.write(b)
            h.update(b)
            if file_hasher is not None:
                file_hasher.update(b)
        pos = off + int(entry["nbytes"])
    if pos > payload_len:
        raise UkjError("layout de tensores excede el payload")
    if pos < payload_len:
        zeros = b"\0" * (payload_len - pos)
        out.write(zeros)
        h.update(zeros)
        if file_hasher is not None:
            file_hasher.update(zeros)
    return h.hexdigest()


def _continued_entries(
    t, p: int, route: str
) -> List[Dict[str, Any]]:
    """Divide un tensor irregular en parámetros independientes (definición 46).

    Cada rebanada conserva un solo subparámetro (ella misma), no tiene
    subparámetros propios y declara `continued_from` para que el runtime pueda
    reensamblar el tensor lógico si lo necesita.
    """
    slices = plan_subs(t.nbytes, t.rows, p, t.block_bytes)
    row_bytes = t.nbytes // t.rows if t.rows else 0
    entries: List[Dict[str, Any]] = []
    for s in slices:
        nbytes = int(s["nbytes"])
        row_count = int(s.get("row_count") or 0)
        if row_count == 0 and row_bytes and nbytes % row_bytes == 0:
            row_count = nbytes // row_bytes
        dims = list(t.dims)
        rows = None
        if row_count and len(dims) >= 2:
            dims[1] = row_count
            rows = row_count
        entries.append(
            {
                "name": f"{t.name}.c{s['index']}",
                "dims": dims,
                "ggml_type": t.ggml_type,
                "type": t.type_name,
                "nbytes": nbytes,
                "rows": rows,
                "route": route,
                "density": "p1_p",
                "subs": [
                    {
                        "index": 0,
                        "row_start": 0,
                        "row_count": row_count,
                        "byte_offset": 0,
                        "nbytes": nbytes,
                    }
                ],
                "continued_from": t.name,
                "independent": True,
                "source_offset": int(s["byte_offset"]),
            }
        )
    return entries


def collect_worlds(
    source: str,
    arch: Optional[str],
    worlds: Optional[str] = None,
    worlds_dir: Optional[str] = None,
) -> List[Dict[str, Any]]:
    """Taxonomías a embeber: `--worlds` manda; si no, todo `--worlds-dir`;
    si tampoco, `worlds/<arch>.json` junto al GGUF o en el directorio actual.

    Se embeben todas las que haya: el runtime elige por arquitectura y una
    taxonomía de otro modelo no se aplica nunca.
    """
    paths: List[Path] = []
    if worlds:
        paths = [Path(worlds)]
    elif worlds_dir:
        paths = sorted(Path(worlds_dir).glob("*.json"))
    elif arch:
        for base in (Path(source).parent, Path.cwd()):
            cand = base / "worlds" / f"{arch}.json"
            if cand.is_file():
                paths = [cand]
                break
    out: List[Dict[str, Any]] = []
    for p in paths:
        if not p.is_file():
            raise UkjError(f"no existe la taxonomía de mundos: {p}")
        try:
            tax = json.loads(p.read_text(encoding="utf-8"))
        except json.JSONDecodeError as exc:
            raise UkjError(f"{p}: JSON inválido: {exc}") from exc
        out.append(build_embedded_worlds(tax, p.stem))
    return out


def _arch_meta_int(metadata: Dict[str, Any], arch: str, key: str) -> Optional[int]:
    value = metadata.get(f"{arch}.{key}", metadata.get(key))
    if isinstance(value, bool):
        return None
    if isinstance(value, int):
        return int(value)
    if isinstance(value, list) and value and all(isinstance(v, int) for v in value):
        # Por capa: nos quedamos con el primer valor; el manifiesto detalla
        # cada capa por separado solo en lo que el GGUF expone de forma global.
        return int(value[0])
    return None


def _quant_bytes(quant: str, elements: int) -> int:
    """Bytes de `elements` valores con la cuantización GGML indicada."""
    qt = GGML_TYPES_BY_NAME.get(quant)
    if qt is None:
        raise UkjError(f"cuantización desconocida en el manifiesto: {quant}")
    blocks = (elements + qt.block_elems - 1) // qt.block_elems
    return blocks * qt.block_bytes


GGML_TYPES_BY_NAME = {t.name: t for t in GGML_TYPES.values()}


def build_architecture_manifest(
    reader: GGUFReader, tensors: List[Dict[str, Any]]
) -> Optional[Dict[str, Any]]:
    """Manifiesto de arquitectura (F5.1) a partir de los metadatos del GGUF.

    Devuelve `None` cuando el GGUF no declara lo mínimo (block_count,
    embedding_length, head_count): un contenedor sin manifiesto sigue siendo
    válido y carga con presupuesto "desconocido".
    """
    md = reader.metadata
    arch = md.get("general.architecture")
    if not isinstance(arch, str) or not arch:
        return None
    layers = _arch_meta_int(md, arch, "block_count")
    hidden = _arch_meta_int(md, arch, "embedding_length")
    heads = _arch_meta_int(md, arch, "attention.head_count")
    if not layers or not hidden or not heads:
        return None
    kv_heads = _arch_meta_int(md, arch, "attention.head_count_kv") or heads
    head_dim = _arch_meta_int(md, arch, "attention.key_length") or hidden // heads
    expert_count = _arch_meta_int(md, arch, "expert_count") or 0
    top_k = _arch_meta_int(md, arch, "expert_used_count") or 0
    inter = _arch_meta_int(md, arch, "feed_forward_length") or hidden
    expert_inter = _arch_meta_int(md, arch, "expert_feed_forward_length") or inter
    context = _arch_meta_int(md, arch, "context_length") or 0
    sliding = _arch_meta_int(md, arch, "attention.sliding_window") or 0

    by_name: Dict[str, Dict[str, Any]] = {}
    for t in tensors:
        by_name.setdefault(t["name"], t)

    def tq(name: str) -> Optional[str]:
        t = by_name.get(name)
        return t.get("type") if t else None

    def tf(i: int, suffix: str) -> Optional[str]:
        return tq(f"blk.{i}.{suffix}")

    output_q = tq("output.weight") or "F32"
    embed_q = tq("token_embd.weight") or "F32"
    out_t = by_name.get("output.weight")
    token_t = by_name.get("token_embd.weight")
    vocab = 0
    if out_t and len(out_t.get("dims") or []) >= 2:
        vocab = int(out_t["dims"][1])
    elif token_t and len(token_t.get("dims") or []) >= 2:
        vocab = int(token_t["dims"][1])
    if vocab <= 0:
        tokens = md.get("tokenizer.ggml.tokens")
        vocab = len(tokens) if isinstance(tokens, list) else 0
    if vocab <= 0:
        return None

    total = 0
    layer_entries: List[Dict[str, Any]] = []
    q_dim = heads * head_dim
    kv_dim = kv_heads * head_dim
    for i in range(layers):
        quant: Dict[str, str] = {}
        for role, suffix in (
            ("attn_q", "attn_q.weight"),
            ("attn_k", "attn_k.weight"),
            ("attn_v", "attn_v.weight"),
            ("attn_o", "attn_output.weight"),
            ("expert_gate", "ffn_gate_exps.weight"),
            ("expert_up", "ffn_up_exps.weight"),
            ("expert_down", "ffn_down_exps.weight"),
            ("router", "ffn_gate_inp.weight"),
        ):
            value = tf(i, suffix)
            if value:
                quant[role] = value
        shared = 0
        for role, suffix in (
            ("shared_gate", "ffn_gate_shexp.weight"),
            ("shared_up", "ffn_up_shexp.weight"),
            ("shared_down", "ffn_down_shexp.weight"),
        ):
            value = tf(i, suffix)
            if value:
                quant[role] = value
                shared = 1
        if shared == 0:
            for role, suffix in (
                ("shared_gate", "ffn_gate.weight"),
                ("shared_up", "ffn_up.weight"),
                ("shared_down", "ffn_down.weight"),
            ):
                value = tf(i, suffix)
                if value:
                    quant[role] = value
                    shared = 1
        post_norm = tf(i, "post_attention_norm.weight") is not None
        attention = "full"
        window = None
        if sliding > 0:
            # gpt-oss alterna ventana deslizante en las capas pares.
            if arch == "gpt-oss" and i % 2 == 0:
                attention = "sliding"
                window = sliding
        def qv(role: str) -> str:
            return quant.get(role) or "F32"
        top = top_k if (expert_count and top_k) else 1
        layer_total = 0
        layer_total += _quant_bytes(qv("attn_q"), hidden * q_dim)
        layer_total += _quant_bytes(qv("attn_k"), hidden * kv_dim)
        layer_total += _quant_bytes(qv("attn_v"), hidden * kv_dim)
        layer_total += _quant_bytes(qv("attn_o"), q_dim * hidden)
        if expert_count and top_k:
            layer_total += _quant_bytes(qv("expert_gate"), hidden * expert_inter * top)
            layer_total += _quant_bytes(qv("expert_up"), hidden * expert_inter * top)
            layer_total += _quant_bytes(qv("expert_down"), expert_inter * hidden * top)
        if shared:
            layer_total += _quant_bytes(qv("shared_gate"), hidden * inter * shared)
            layer_total += _quant_bytes(qv("shared_up"), hidden * inter * shared)
            layer_total += _quant_bytes(qv("shared_down"), inter * hidden * shared)
        layer_total += _quant_bytes(qv("router"), hidden * max(expert_count, 1))
        layer_total += hidden * 4 * (3 if post_norm else 2)
        total += layer_total
        layer_entries.append(
            {
                "index": i,
                "width": hidden,
                "attention": attention,
                "window": window,
                "experts": expert_count,
                "top_k": top_k,
                "shared_experts": shared,
                "intermediate": inter,
                "expert_intermediate": expert_inter,
                "post_attention_norm": post_norm,
                "quant": quant,
            }
        )
    total += _quant_bytes(output_q, vocab * hidden)
    total += _quant_bytes(embed_q, hidden)

    return {
        "version": 1,
        "kind": "moe" if expert_count else "dense",
        "hidden": hidden,
        "layers": layers,
        "heads": heads,
        "kv_heads": kv_heads,
        "head_dim": head_dim,
        "vocab": vocab,
        "context": context,
        "active_bytes_per_token": total,
        "quant_by_role": {"output": output_q, "embedding": embed_q},
        "layer": layer_entries,
    }


def build_header(
    reader: GGUFReader,
    density: str,
    model_id: str,
    source_path: str,
    continue_irregular: bool = False,
    embedded_worlds: Optional[List[Dict[str, Any]]] = None,
    density_map: Optional[str] = None,
) -> Dict[str, Any]:
    p = parse_density(density)
    density = density_code(p)
    role_map = parse_density_map(density_map)
    names = [t.name for t in reader.tensors]
    route_of: Dict[str, str] = {}
    for r in build_routes(names):
        for name in r["tensors"]:
            route_of[name] = r["id"]

    groups: List[List[Dict[str, Any]]] = []
    continued = 0
    for t in reader.tensors:
        role = tensor_role(t.name)
        p_eff = parse_density(density_for_role(role, role_map, density))
        subs = plan_subs(t.nbytes, t.rows, p_eff, t.block_bytes)
        if continue_irregular and len(subs) < p_eff:
            entries = _continued_entries(t, p_eff, route_of[t.name])
            continued += 1
            groups.append(entries)
            continue
        groups.append(
            [
                {
                    "name": t.name,
                    "dims": list(t.dims),
                    "ggml_type": t.ggml_type,
                    "type": t.type_name,
                    "nbytes": t.nbytes,
                    "rows": t.rows,
                    "route": route_of[t.name],
                    "density": density_code(len(subs)),
                    "subs": subs,
                }
            ]
        )

    # Los cortes de un mismo tensor van contiguos; la alineación se aplica
    # entre grupos para que el runtime pueda tratarlos como un solo bloque.
    tensors: List[Dict[str, Any]] = []
    cursor = 0
    for group in groups:
        cursor = align_up(cursor, ALIGN)
        for entry in group:
            entry["offset"] = cursor
            cursor += int(entry["nbytes"])
            tensors.append(entry)
    payload_len = align_up(cursor, ALIGN)

    names = [e["name"] for e in tensors]
    routes = build_routes(names)
    # Reasignar la ruta de cada entrada (los nombres cambiaron al continuar).
    route_of = {}
    for r in routes:
        for name in r["tensors"]:
            route_of[name] = r["id"]
    for entry in tensors:
        entry["route"] = route_of[entry["name"]]

    metadata = json_safe(reader.metadata)
    metadata_sha = hashlib.sha256(json_bytes(metadata)).hexdigest()
    total_params = sum(t.n_elements for t in reader.tensors)
    quant = detect_quantization(reader, Path(source_path).stem)

    subtrees: List[Dict[str, Any]] = []
    density_by_role: Dict[str, str] = {}
    if role_map:
        resolved = resolve_density_map(role_map)
        roles_here = [tensor_role(e["name"]) for e in tensors]
        for selector in role_map:
            selected = [
                e for e, r in zip(tensors, roles_here) if resolved.get(r) == selector
            ]
            if not selected:
                continue
            codes = {e["density"] for e in selected}
            if len(codes) != 1:
                example = sorted(codes)
                raise UkjError(
                    f"density-map: el subárbol '{selector}' produce densidades "
                    f"mixtas ({', '.join(example)}); declara el mapa por rol"
                )
            actual = codes.pop()
            subtrees.append(
                {
                    "id": selector,
                    "code": actual,
                    "roles": [selector],
                    "tensors": len(selected),
                    "subs": sum(len(e["subs"]) for e in selected),
                    "index_bytes": 0,  # se mide al final, con sha256 incluido
                }
            )
            for role, sel in resolved.items():
                if sel == selector:
                    density_by_role[role] = actual

    header: Dict[str, Any] = {
        "format": "UKJ",
        "version": VERSION,
        "created_at": utc_now(),
        "generator": "ukj-convert 0.1.0",
        "layout": {
            "header": "json-utf8",
            "tensor_offset_base": "payload",
            "sub_offset_base": "tensor",
            "endianness": "little",
            "alignment": ALIGN,
        },
        "model": {
            "id": model_id,
            "name": reader.metadata.get("general.name") or model_id,
            "architecture": reader.metadata.get("general.architecture"),
            "quantization": quant,
            "tensor_count": len(tensors),
            "continued_tensors": continued,
            "parameter_count": total_params,
            "metadata_sha256": metadata_sha,
            "source": {
                "format": "GGUF",
                "version": reader.version,
                "file": os.path.basename(source_path),
                "size": reader.file_size,
                "data_start": reader.data_start,
            },
            "metadata": metadata,
        },
        "payload": {
            "length": payload_len,
            "alignment": ALIGN,
            "sha256": None,  # se rellena tras la pasada de checksum
        },
        "routes": routes,
        "operators": default_operators(),
        "densities": density_table(density, subtrees),
        "tensors": tensors,
    }
    if embedded_worlds:
        header["worlds"] = embedded_worlds
    manifest = build_architecture_manifest(reader, tensors)
    if manifest:
        if density_by_role:
            manifest["density_by_role"] = density_by_role
        header["architecture"] = manifest
    return header


def fill_subtree_index_bytes(header: Dict[str, Any]) -> None:
    """Mide el coste real del índice de cada subárbol en la cabecera.

    Se llama al final, cuando cada entrada de tensor ya lleva su sha256, para
    que `index_bytes` sea el tamaño exacto de esas entradas en el JSON escrito.
    """
    subtrees = header.get("densities", {}).get("subtrees")
    if not subtrees:
        return
    # rol → subárbol que lo posee, con la misma precedencia que la validación:
    # un selector de rol exacto gana sobre los grupos `dense`/`experts`.
    owner: Dict[str, tuple[int, str]] = {}
    for st in subtrees:
        for selector in st["roles"]:
            specificity = 0 if selector in ("dense", "experts") else 1
            for role in DENSITY_ROLE_SELECTORS[selector]:
                if role not in owner or specificity > owner[role][0]:
                    owner[role] = (specificity, st["id"])
    totals: Dict[str, int] = {st["id"]: 0 for st in subtrees}
    for entry in header["tensors"]:
        hit = owner.get(tensor_role(entry["name"]))
        if hit:
            totals[hit[1]] += len(json_bytes(entry))
    for st in subtrees:
        st["index_bytes"] = totals[st["id"]]


def convert_gguf(
    source: str,
    output: str,
    density: str = "p1_p",
    model_id: Optional[str] = None,
    write_subs: bool = True,
    subs_dir: Optional[str] = None,
    force: bool = False,
    continue_irregular: bool = False,
    worlds: Optional[str] = None,
    worlds_dir: Optional[str] = None,
    density_map: Optional[str] = None,
    log: Optional[Callable[[str], None]] = None,
) -> Dict[str, Any]:
    """Convierte un GGUF a .ukj y, opcionalmente, materializa su .subs."""
    log = log or (lambda msg: None)
    source = os.path.abspath(source)
    output = os.path.abspath(output)
    if not os.path.isfile(source):
        raise UkjError(f"no existe el GGUF: {source}")
    if source == output:
        raise UkjError("la salida no puede ser el mismo archivo que la entrada")
    if os.path.exists(output) and not force:
        raise UkjError(f"la salida ya existe: {output} (usa --force para reemplazarla)")
    if not output.endswith(".ukj"):
        output += ".ukj"

    t0 = time.time()
    with GGUFReader(source) as reader:
        stem = Path(source).stem
        quant = detect_quantization(reader, stem)
        mid = model_id or f"{stem}-{density}"
        mid = slugify(mid)
        log(
            f"GGUF v{reader.version}: {len(reader.tensors)} tensores, "
            f"{reader.file_size / 1e9:.2f} GB, cuantización {quant}"
        )

        embedded = collect_worlds(
            source,
            reader.metadata.get("general.architecture"),
            worlds=worlds,
            worlds_dir=worlds_dir,
        )
        if embedded:
            log(
                "taxonomías embebidas: "
                + ", ".join(f"{e['id']} ({e['architecture']})" for e in embedded)
            )
        header = build_header(
            reader,
            density,
            mid,
            source,
            continue_irregular=continue_irregular,
            embedded_worlds=embedded,
            density_map=density_map,
        )
        payload_len = header["payload"]["length"]
        log(
            f"plan {density}: {sum(len(t['subs']) for t in header['tensors'])} "
            f"subparámetros; calculando checksums de {payload_len / 1e9:.2f} GB…"
        )
        payload_sha, tensor_sha = _hash_layout(reader, header["tensors"])
        header["payload"]["sha256"] = payload_sha
        for t in header["tensors"]:
            t["sha256"] = tensor_sha[t["name"]]
        fill_subtree_index_bytes(header)

        header_bytes = json_bytes(header)
        header_sha = hashlib.sha256(header_bytes).hexdigest()
        log(
            f"cabecera {len(header_bytes) / 1e6:.1f} MB; escribiendo {output}…"
        )

        os.makedirs(os.path.dirname(output) or ".", exist_ok=True)
        tmp = f"{output}.tmp-{os.getpid()}"
        try:
            with open(tmp, "wb") as out:
                file_hasher = hashlib.sha256()
                preamble = PREAMBLE.pack(
                    MAGIC,
                    VERSION,
                    len(header_bytes),
                    bytes.fromhex(header_sha),
                    payload_len,
                    bytes.fromhex(payload_sha),
                )
                out.write(preamble)
                file_hasher.update(preamble)
                out.write(header_bytes)
                file_hasher.update(header_bytes)
                copied_sha = _write_payload_layout(
                    reader, header["tensors"], out, payload_len, file_hasher
                )
                if copied_sha != payload_sha:
                    raise UkjError(
                        "el GGUF cambió durante la conversión: el payload copiado "
                        "no coincide con el checksum calculado"
                    )
                out.write(file_hasher.digest())
                out.flush()
                os.fsync(out.fileno())
            os.replace(tmp, output)
        except Exception:
            try:
                os.unlink(tmp)
            except OSError:
                pass
            raise

    result: Dict[str, Any] = {
        "ok": True,
        "output": output,
        "model_id": mid,
        "density": density,
        "payload_sha256": payload_sha,
        "header_sha256": header_sha,
        "size": os.path.getsize(output),
        "seconds": round(time.time() - t0, 2),
        "subs": None,
        "continued_tensors": header["model"].get("continued_tensors", 0),
        "worlds_embedded": len(header.get("worlds", [])),
        "worlds_ids": [w["id"] for w in header.get("worlds", [])],
        "density_map": density_map or None,
        "subtrees": header["densities"].get("subtrees", []),
    }
    log(f".ukj escrito: {result['size'] / 1e9:.2f} GB")

    if write_subs:
        from .subs import extract_subs

        subs_path = extract_subs(output, subs_dir=subs_dir, force=True, log=log)
        result["subs"] = subs_path
    return result


def split_ukj(
    source: str,
    partes: int,
    output_dir: str | None = None,
    log=None,
) -> list[str]:
    """Divide un .ukj en N partes válidas.

    Cada parte contiene un subconjunto de tensores con su propio payload
    y cabecera (partes/parte). Las partes pueden abrirse juntas con
    OlmoeModel::open sobre la parte 1.
    """
    if partes < 1:
        raise ValueError("partes debe ser >= 1")
    src = os.path.abspath(source)
    out_dir = os.path.abspath(output_dir or os.path.dirname(src) or ".")
    os.makedirs(out_dir, exist_ok=True)
    ukj = open_ukj(src, verify_payload=True, verify_trailer=True)
    header = ukj.header
    payload_len = ukj.payload_len
    validate_header(header, payload_len)
    if int(header.get("partes", 1)) > 1:
        raise ValueError("no se puede dividir un archivo que ya es una parte")
    with open(src, "rb") as f:
        f.seek(ukj.payload_offset)
        payload = f.read(payload_len)
    if len(payload) != payload_len:
        raise UkjError("payload UKJ truncado")

    tensors = header.get("tensors", [])
    # Agrupa los cortes de `continue parameter`: el runtime solo reensambla el
    # tensor lógico si sus fragmentos son contiguos y viven en la misma parte.
    units: List[List[Dict[str, Any]]] = []
    unit_of: Dict[str, int] = {}
    for t in tensors:
        base = t.get("continued_from")
        if base:
            idx = unit_of.get(base)
            if idx is None:
                unit_of[base] = len(units)
                units.append([t])
            else:
                units[idx].append(t)
        else:
            units.append([t])
    if partes > len(units):
        raise ValueError(
            f"partes ({partes}) supera el número de grupos de tensores ({len(units)}); cada parte debe tener al menos un grupo"
        )
    # Reparte por bytes conservando el orden de los grupos y garantizando
    # exactamente `partes` bloques no vacíos.
    total_bytes = sum(int(t.get("nbytes", 0)) for t in tensors)
    cumulative = [0]
    for unit in units:
        cumulative.append(
            cumulative[-1] + sum(int(t.get("nbytes", 0)) for t in unit)
        )
    cuts = [0]
    for k in range(1, partes):
        ideal = total_bytes * k / partes
        lo = cuts[-1] + 1
        hi = len(units) - (partes - k)
        cut = min(range(lo, hi + 1), key=lambda j: abs(cumulative[j] - ideal))
        cuts.append(cut)
    cuts.append(len(units))
    chunks: List[List[Dict[str, Any]]] = []
    for i in range(partes):
        chunk: List[Dict[str, Any]] = []
        for unit in units[cuts[i]:cuts[i + 1]]:
            chunk.extend(unit)
        chunks.append(chunk)
    for k, chunk in enumerate(chunks, start=1):
        if not chunk:
            raise ValueError(
                f"split inválido: la parte {k}/{partes} quedaría vacía"
            )

    stem = os.path.splitext(os.path.basename(src))[0]
    # si el stem ya es .partXofY, quitar ese sufijo
    m = re.match(r"^(.*)\.part\d+of\d+$", stem)
    if m:
        stem = m.group(1)

    out_paths = []
    for k, part_tensors in enumerate(chunks, start=1):
        local_payload = bytearray()
        local_tensors = []
        for i, t in enumerate(part_tensors):
            src_off = int(t.get("offset", 0))
            nbytes = int(t.get("nbytes", 0))
            tensor_bytes = payload[src_off:src_off + nbytes]
            local_off = len(local_payload)
            local_payload.extend(tensor_bytes)
            # No alinear entre fragmentos del mismo tensor lógico: el runtime
            # exige offsets contiguos para reensamblarlo.
            base = t.get("continued_from")
            next_same = (
                i + 1 < len(part_tensors)
                and base is not None
                and part_tensors[i + 1].get("continued_from") == base
            )
            if not next_same:
                pad = (-len(local_payload)) % ALIGN
                if pad:
                    local_payload.extend(b"\x00" * pad)
            lt = dict(t)
            lt["offset"] = local_off
            lt["nbytes"] = nbytes
            local_tensors.append(lt)

        part_header = dict(header)
        part_header["format"] = "UKJ"
        part_header["version"] = VERSION
        part_header["partes"] = partes
        part_header["parte"] = k
        part_header["tensors"] = local_tensors
        # Cada parte describe un subconjunto: los recuentos/índice de los
        # subárboles del archivo completo ya no valen. Las densidades por
        # tensor se conservan.
        part_header["densities"] = dict(header.get("densities", {}))
        if header.get("architecture"):
            part_header["architecture"] = dict(header["architecture"])
        strip_density_subtrees(part_header)
        local_names = {t["name"] for t in local_tensors}
        local_routes = []
        for route in header.get("routes", []):
            kept = [n for n in route.get("tensors", []) if n in local_names]
            if kept:
                r = dict(route)
                r["tensors"] = kept
                local_routes.append(r)
        part_header["routes"] = local_routes
        model = dict(part_header.get("model", {}))
        model["tensor_count"] = len(local_tensors)
        part_header["model"] = model
        part_header["payload"] = dict(header.get("payload", {}))
        part_header["payload"]["length"] = len(local_payload)
        part_header["payload"]["alignment"] = ALIGN
        part_header["payload"].pop("sha256", None)

        out_path = os.path.join(out_dir, f"{stem}.part{k}of{partes}.ukj")
        _write_ukj_from_parts(out_path, part_header, bytes(local_payload))
        out_paths.append(out_path)
        if log:
            log(f"  parte {k}/{partes}: {len(local_tensors)} tensores, {len(local_payload)/1e6:.1f} MB -> {out_path}")

    return out_paths


def _write_ukj_from_parts(path: str, header: dict, payload: bytes) -> None:
    """Escribe un .ukj con cabecera/payload ya preparados (sin padding header-payload)."""
    header = dict(header)
    header.setdefault("format", "UKJ")
    header.setdefault("version", VERSION)
    header["payload"] = dict(header.get("payload", {}))
    header["payload"]["length"] = len(payload)
    header["payload"]["alignment"] = ALIGN
    header["payload"]["sha256"] = hashlib.sha256(payload).hexdigest()

    header_bytes = json.dumps(header, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    header_sha = hashlib.sha256(header_bytes).digest()
    payload_sha = hashlib.sha256(payload).digest()

    pre = bytearray(PREAMBLE_LEN)
    pre[0:4] = MAGIC
    struct.pack_into("<I", pre, 4, VERSION)
    struct.pack_into("<Q", pre, 8, len(header_bytes))
    pre[16:48] = header_sha
    struct.pack_into("<Q", pre, 48, len(payload))
    pre[56:88] = payload_sha

    tmp = path + ".tmp"
    file_hasher = hashlib.sha256()
    with open(tmp, "wb") as out:
        for chunk in (bytes(pre), header_bytes, payload):
            out.write(chunk)
            file_hasher.update(chunk)
        out.write(file_hasher.digest())
    os.replace(tmp, path)

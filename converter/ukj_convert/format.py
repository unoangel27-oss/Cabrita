"""Formato UKJ v1: contenedor, cabecera y plan de subparámetros.

Layout del archivo .ukj (little endian):

    magic        4 bytes   b"UKJ1"
    version      u32       1
    header_len   u64
    header_sha   32 bytes  SHA-256 de la cabecera JSON tal cual se guarda
    payload_len  u64
    payload_sha  32 bytes  SHA-256 del bloque de datos (con padding)
    header       header_len bytes de JSON UTF-8
    payload      payload_len bytes
    file_sha     32 bytes  SHA-256 de todo lo anterior

Los offsets de tensor son relativos al inicio del payload y están alineados
a 64 bytes. Los offsets de subparámetro son relativos al inicio del tensor.
El payload conserva el bloque de datos GGUF byte a byte (incluido su padding),
de modo que un roundtrip no toca ni un bit de los pesos.
"""

from __future__ import annotations

import base64
import hashlib
import json
import math
import re
import struct
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Sequence

MAGIC = b"UKJ1"
VERSION = 1
PREAMBLE = struct.Struct("<4sIQ32sQ32s")
PREAMBLE_LEN = PREAMBLE.size  # 88
TRAILER_LEN = 32
ALIGN = 64

SUBS_MAGIC = b"SUBS"
# v2: mapa de ejecución (rol, afinidad, orden de carga) y payload denso.
SUBS_VERSION = 2
SUBS_VERSION_MIN = 1

ALLOWED_DENSITIES = [f"p{i}_p" for i in range(1, 9)]
EXPERIMENTAL_DENSITIES = [f"p{i}_p" for i in range(9, 13)]
DENSITY_ALIASES = {"p_p": "p1_p", "p": "p1_p"}


class UkjError(Exception):
    """Contenedor .ukj/.subs inválido o incoherente."""


def utc_now() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


def parse_density(code: str) -> int:
    """Devuelve p (subparámetros por parámetro) a partir del código p_p."""
    if code is None:
        return 1
    c = code.strip().lower()
    c = DENSITY_ALIASES.get(c, c)
    m = re.fullmatch(r"p([1-9]|1[0-2])_p", c)
    if not m:
        raise ValueError(
            f"densidad '{code}' inválida; usa p1_p…p8_p "
            "(p_p equivale a p1_p; p9_p…p12_p son experimentales)"
        )
    return int(m.group(1))


def density_code(p: int) -> str:
    return f"p{p}_p"


def canonical_json(obj: Any) -> str:
    """JSON canónico compartido con el verificador Rust.

    Claves ordenadas, sin espacios y UTF-8 sin escapar. La huella de las
    taxonomías embebidas se calcula sobre este texto, así que el conversor
    (Python) y `inspect`/`verify` (Rust) deben producirlo byte a byte igual.
    """
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def canonical_checksum(obj: Any) -> str:
    return "sha256:" + hashlib.sha256(canonical_json(obj).encode("utf-8")).hexdigest()


def build_embedded_worlds(taxonomy: Dict[str, Any], tax_id: str) -> Dict[str, Any]:
    """Empaqueta una taxonomía para la cabecera del `.ukj`."""
    if not isinstance(taxonomy, dict):
        raise UkjError("la taxonomía de mundos no es un objeto JSON")
    worlds = taxonomy.get("worlds")
    if not isinstance(worlds, list) or len(worlds) < 2:
        raise UkjError(f"la taxonomía {tax_id} necesita al menos dos mundos")
    arch = taxonomy.get("architecture")
    if not arch or not isinstance(arch, str):
        raise UkjError(f"la taxonomía {tax_id} no declara architecture")
    try:
        feature_dim = int(taxonomy.get("feature_dim", 512))
    except (TypeError, ValueError) as exc:
        raise UkjError(f"la taxonomía {tax_id} tiene feature_dim inválido") from exc
    if not 32 <= feature_dim <= 65536:
        raise UkjError(f"la taxonomía {tax_id} tiene feature_dim fuera de rango")
    seen = set()
    for w in worlds:
        wid = w.get("id") if isinstance(w, dict) else None
        if not wid or not isinstance(wid, str) or wid in seen:
            raise UkjError(f"la taxonomía {tax_id} tiene un mundo inválido o duplicado")
        seen.add(wid)
    return {
        "id": tax_id,
        "architecture": arch,
        "feature_dim": feature_dim,
        "version": int(taxonomy.get("version", 1)),
        "worlds": worlds,
        "checksum": canonical_checksum(worlds),
    }


def json_bytes(obj: Any) -> bytes:
    return json.dumps(
        obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False
    ).encode("utf-8")


def json_safe(value: Any) -> Any:
    """Convierte metadatos GGUF a algo serializable sin perder información."""
    if isinstance(value, dict):
        return {str(k): json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_safe(v) for v in value]
    if isinstance(value, bytes):
        return {"__ukj_bytes__": base64.b64encode(value).decode("ascii")}
    if isinstance(value, float) and not math.isfinite(value):
        return {"__ukj_float__": str(value)}
    return value


def sha256_file(path: str, chunk: int = 16 * 1024 * 1024) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            b = f.read(chunk)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def align_up(value: int, alignment: int = ALIGN) -> int:
    return (value + alignment - 1) // alignment * alignment


def plan_subs(
    nbytes: int, rows: int | None, p: int, block_bytes: int = 1
) -> List[Dict[str, int]]:
    """Divide un tensor en subparámetros contiguos.

    Si es una matriz con filas completas suficientes, el corte es por filas
    (lo útil para cargar solo una parte del tensor). Si no, se reparte por
    bytes, respetando bloques GGUF completos para no romper la cuantización.
    En ambos casos la concatenación reproduce el tensor exacto.

    Devuelve entre 1 y p subparámetros: si el tensor es demasiado pequeño para
    p cortes válidos, se reduce el número efectivo (la cabecera declara la
    densidad real de ese tensor).
    """
    if p < 1:
        raise ValueError("p debe ser >= 1")
    if nbytes <= 0:
        raise ValueError("un tensor no puede tener 0 bytes")

    if rows and rows >= p and nbytes % rows == 0:
        row_bytes = nbytes // rows
        if row_bytes % max(1, block_bytes) == 0:
            base = rows // p
            rem = rows % p
            out: List[Dict[str, int]] = []
            start = 0
            for k in range(p):
                nrows = base + (1 if k < rem else 0)
                out.append(
                    {
                        "index": k,
                        "row_start": start,
                        "row_count": nrows,
                        "byte_offset": start * row_bytes,
                        "nbytes": nrows * row_bytes,
                    }
                )
                start += nrows
            return out

    block = max(1, block_bytes)
    max_blocks = nbytes // block
    p_eff = min(p, max(1, max_blocks))
    base_b = max_blocks // p_eff
    rem_b = max_blocks % p_eff
    out = []
    start = 0
    for k in range(p_eff):
        nb = (base_b + (1 if k < rem_b else 0)) * block
        out.append(
            {
                "index": k,
                "row_start": 0,
                "row_count": 0,
                "byte_offset": start,
                "nbytes": nb,
            }
        )
        start += nb
    # Si nbytes no es múltiplo del bloque, el resto pertenece al último sub.
    if start < nbytes:
        out[-1]["nbytes"] += nbytes - start
    return out


def slugify(text: str) -> str:
    s = text.strip().lower()
    s = re.sub(r"[^a-z0-9._-]+", "-", s)
    s = re.sub(r"-{2,}", "-", s).strip("-.")
    return s or "modelo"


def build_routes(tensor_names: Sequence[str]) -> List[Dict[str, Any]]:
    """Taxonomía automática provisional por capas.

    La spec pide etiquetado manual; hasta que exista el editor de mundos,
    cada bloque `blk.N.*` es una ruta y el resto va a `global`. Queda marcada
    como `auto: true` para que el etiquetado manual la sustituya.
    """
    layers: Dict[int, List[str]] = {}
    global_tensors: List[str] = []
    for name in tensor_names:
        m = re.match(r"blk\.(\d+)\.", name)
        if m:
            layers.setdefault(int(m.group(1)), []).append(name)
        else:
            global_tensors.append(name)

    routes: List[Dict[str, Any]] = []
    if global_tensors:
        routes.append(
            {
                "id": "global",
                "label": "Global",
                "kind": "global",
                "auto": True,
                "tensors": global_tensors,
            }
        )
    for i in sorted(layers):
        routes.append(
            {
                "id": f"capa.{i}",
                "label": f"Capa {i}",
                "kind": "layer",
                "auto": True,
                "tensors": layers[i],
            }
        )
    return routes


def default_operators() -> List[Dict[str, Any]]:
    return [
        {
            "name": "stop-subparameter",
            "enabled": True,
            "scope": "hot",
            "tics": {"normal": 2, "anomalous": 20},
            "condition": {"type": "memory_threshold", "value_bytes": None},
            "note": "No borra .subs: deja de desplegar y permite offload en caliente.",
        },
        {
            "name": "continue parameter",
            "enabled": True,
            "definition": 46,
            "condition": {"type": "route_match", "value": None},
            "note": "Reparte parámetros irregulares en parámetros sin subparámetros.",
        },
    ]


def density_table(
    code: str, subtrees: Optional[List[Dict[str, Any]]] = None
) -> Dict[str, Any]:
    table: Dict[str, Any] = {
        "default": code,
        "unit": "subparámetros por parámetro",
        "allowed": ALLOWED_DENSITIES,
        "aliases": {"p_p": "p1_p"},
        "declarations": [{"scope": "model", "code": code}],
    }
    if subtrees:
        table["subtrees"] = subtrees
    return table


# --- Densidad por subárbol (F5.2) -----------------------------------------
#
# Un subárbol es un conjunto de roles arquitectónicos. El conversor elige la
# densidad p_p por selector (rol exacto o grupo) y la cabecera declara el
# resultado con sus recuentos reales; el runtime lo valida contra los
# subparámetros de cada tensor.

DENSITY_ROLES = [
    "expert",
    "attention",
    "router",
    "shared",
    "embedding",
    "output",
    "norm",
    "other",
]

DENSITY_ROLE_SELECTORS: Dict[str, List[str]] = {
    "expert": ["expert"],
    "experts": ["expert"],
    "attention": ["attention"],
    "router": ["router"],
    "shared": ["shared"],
    "embedding": ["embedding"],
    "output": ["output"],
    "norm": ["norm"],
    "other": ["other"],
    "dense": ["attention", "router", "shared", "embedding", "output", "norm", "other"],
}


def tensor_role(name: str) -> str:
    """Rol arquitectónico de un tensor, sin el sufijo de continue parameter."""
    base = name
    if ".c" in name:
        head, tail = name.rsplit(".c", 1)
        if tail.isdigit():
            base = head
    if base.endswith("_exps.weight"):
        return "expert"
    if base.endswith("ffn_gate_inp.weight"):
        return "router"
    if base.endswith("_shexp.weight"):
        return "shared"
    if base.endswith(
        (".attn_q.weight", ".attn_k.weight", ".attn_v.weight", ".attn_output.weight")
    ):
        return "attention"
    if base == "token_embd.weight":
        return "embedding"
    if base == "output.weight":
        return "output"
    if base.endswith("_norm.weight"):
        return "norm"
    return "other"


# Afinidad de routing que consume cada rol. Es la única correspondencia
# válida: espejo de `subs_affinity` en Rust (`format.rs`).
AFFINITY_BY_ROLE = {
    "expert": "experts",
    "router": "router",
    "shared": "shared",
    "attention": "attention",
    "embedding": "embedding",
    "output": "output",
    "norm": "norm",
    "other": "dense",
}


def parse_density_map(spec: Optional[str]) -> Dict[str, str]:
    """`experts=p8_p,dense=p1_p` → {selector: código canónico}."""
    if not spec:
        return {}
    if spec.strip().startswith("{"):
        raise UkjError(
            "density-map espera 'selector=pX_p,...', no un objeto JSON"
        )
    out: Dict[str, str] = {}
    for part in spec.split(","):
        item = part.strip()
        if not item:
            continue
        if "=" not in item:
            raise UkjError(
                f"density-map: '{item}' no es 'selector=pX_p'"
            )
        selector, raw = (x.strip() for x in item.split("=", 1))
        selector = selector.lower()
        if selector not in DENSITY_ROLE_SELECTORS:
            raise UkjError(
                f"density-map: selector desconocido '{selector}'; usa "
                + ", ".join(sorted(DENSITY_ROLE_SELECTORS))
            )
        try:
            p = parse_density(raw)
        except ValueError as exc:
            raise UkjError(str(exc)) from exc
        if selector in out and out[selector] != density_code(p):
            raise UkjError(f"density-map: selector '{selector}' repetido")
        out[selector] = density_code(p)
    if not out:
        raise UkjError("density-map: no declara ningún selector")
    return out


def resolve_density_map(density_map: Dict[str, str]) -> Dict[str, str]:
    """rol → selector que manda, con prioridad para lo específico.

    `experts` y `dense` son grupos; un selector de rol exacto (p. ej.
    `attention=p2_p`) gana sobre `dense`. Así `attention=p2_p,dense=p1_p`
    significa "atención p2, el resto de densos p1".
    """
    groups: Dict[str, str] = {}
    exact: Dict[str, str] = {}
    for selector in density_map:
        target = groups if selector in ("dense", "experts") else exact
        for role in DENSITY_ROLE_SELECTORS[selector]:
            target[role] = selector
    resolved = dict(groups)
    resolved.update(exact)
    return resolved


def density_for_role(
    role: str, density_map: Dict[str, str], default: str
) -> str:
    selector = resolve_density_map(density_map).get(role)
    return density_map.get(selector, default) if selector else default


def strip_density_subtrees(header: Dict[str, Any]) -> None:
    """Retira densidades por subárbol y su mapa de roles.

    Se usa cuando la densidad deja de ser la del archivo original (reesplit
    uniforme) o cuando la cabecera describe solo una parte de los tensores
    (sharding): los recuentos y el índice medido ya no representan el archivo.
    Las densidades por tensor siguen siendo válidas por sí solas.
    """
    densities = header.get("densities")
    if isinstance(densities, dict):
        densities.pop("subtrees", None)
    architecture = header.get("architecture")
    if isinstance(architecture, dict):
        architecture.pop("density_by_role", None)


def validate_subtrees(header: Dict[str, Any]) -> None:
    """Densidad por subárbol (F5.2): misma regla que el runtime Rust.

    Cada rol cubierto debe tener tensores con la densidad declarada y los
    recuentos del subárbol deben coincidir con los reales.
    """
    densities = header.get("densities") or {}
    subtrees = densities.get("subtrees") or []
    if not isinstance(subtrees, list):
        raise UkjError("densities.subtrees debe ser una lista")
    owner: Dict[str, tuple[str, str]] = {}
    candidates: Dict[str, List[tuple[int, str, str]]] = {}
    ids = set()
    for st in subtrees:
        if not isinstance(st, dict):
            raise UkjError("subárbol de densidad inválido")
        sid = st.get("id")
        if not sid or not isinstance(sid, str) or sid in ids:
            raise UkjError(f"subárbol de densidad inválido o duplicado: {sid!r}")
        ids.add(sid)
        code = st.get("code")
        if not isinstance(code, str):
            raise UkjError(f"subárbol '{sid}': falta 'code'")
        try:
            parse_density(code)
        except ValueError as exc:
            raise UkjError(f"subárbol '{sid}': {exc}") from exc
        roles = st.get("roles")
        if not isinstance(roles, list) or not roles:
            raise UkjError(f"subárbol '{sid}': no declara ningún rol")
        for selector in roles:
            covered = DENSITY_ROLE_SELECTORS.get(str(selector))
            if covered is None:
                raise UkjError(
                    f"subárbol '{sid}': selector desconocido '{selector}'; usa "
                    + ", ".join(sorted(DENSITY_ROLE_SELECTORS))
                )
            specificity = 0 if selector in ("dense", "experts") else 1
            for role in covered:
                candidates.setdefault(role, []).append((specificity, sid, code))
    for role, cands in candidates.items():
        cands.sort(key=lambda c: -c[0])
        if len(cands) > 1 and cands[0][0] == cands[1][0]:
            raise UkjError(
                f"el rol '{role}' está cubierto por los subárboles "
                f"'{cands[0][1]}' y '{cands[1][1]}'"
            )
        owner[role] = (cands[0][1], cands[0][2])

    counts: Dict[str, tuple[int, int, int]] = {}
    for t in header.get("tensors") or []:
        if not isinstance(t, dict):
            continue
        name = str(t.get("name"))
        hit = owner.get(tensor_role(name))
        if not hit:
            continue
        sid, code = hit
        actual = t.get("density")
        if actual is None:
            raise UkjError(
                f"tensor '{name}' del subárbol '{sid}': falta 'density' "
                f"(el subárbol declara {code})"
            )
        if str(actual) != code:
            raise UkjError(
                f"tensor '{name}' del subárbol '{sid}': densidad {actual} "
                f"no coincide con la declarada {code} "
                f"({len(t.get('subs') or [])} subparámetros)"
            )
        n, s, idx = counts.get(sid, (0, 0, 0))
        counts[sid] = (
            n + 1,
            s + len(t.get("subs") or []),
            idx + len(json_bytes(t)),
        )
    for st in subtrees:
        sid = st["id"]
        n, s, idx = counts.get(sid, (0, 0, 0))
        if n == 0:
            raise UkjError(
                f"subárbol '{sid}': no cubre ningún tensor "
                f"(roles: {', '.join(str(r) for r in st['roles'])})"
            )
        declared_t = st.get("tensors") or 0
        declared_s = st.get("subs") or 0
        declared_idx = st.get("index_bytes") or 0
        if declared_t and declared_t != n:
            raise UkjError(
                f"subárbol '{sid}': declara {declared_t} tensores y tiene {n}"
            )
        if declared_s and declared_s != s:
            raise UkjError(
                f"subárbol '{sid}': declara {declared_s} subparámetros y tiene {s}"
            )
        if declared_idx != idx:
            raise UkjError(
                f"subárbol '{sid}': declara {declared_idx} bytes de índice y "
                f"mide {idx}"
            )

    arch = header.get("architecture") or {}
    for role, code in (arch.get("density_by_role") or {}).items():
        if role not in DENSITY_ROLES:
            raise UkjError(
                f"el manifiesto declara densidad para un rol desconocido: '{role}'"
            )
        if role in owner:
            sid, covered_code = owner[role]
            if covered_code != code:
                raise UkjError(
                    f"el manifiesto declara {role}={code} y el subárbol "
                    f"'{sid}' usa {covered_code}"
                )
        elif any(tensor_role(str(t.get("name"))) == role for t in header.get("tensors") or []):
            raise UkjError(
                f"el manifiesto declara {role}={code} y la cabecera no tiene "
                "ningún subárbol que cubra ese rol"
            )


def validate_header(header: Dict[str, Any], payload_len: int | None = None) -> None:
    """Validación estructural de una cabecera ya parseada."""
    if not isinstance(header, dict):
        raise UkjError("la cabecera no es un objeto JSON")
    if header.get("format") != "UKJ":
        raise UkjError("la cabecera no declara format=UKJ")
    if int(header.get("version", 0)) != VERSION:
        raise UkjError(
            f"versión de esquema {header.get('version')} no soportada (se espera {VERSION})"
        )

    tensors = header.get("tensors")
    if not isinstance(tensors, list) or not tensors:
        raise UkjError("la cabecera no contiene tensores")

    names = set()
    intervals: List[tuple[int, int, str]] = []
    for t in tensors:
        if not isinstance(t, dict):
            raise UkjError("tensor con entrada no válida")
        name = t.get("name")
        if not name or not isinstance(name, str) or name in names:
            raise UkjError(f"tensor inválido o duplicado: {name!r}")
        names.add(name)
        nbytes = t.get("nbytes")
        if not isinstance(nbytes, int) or nbytes <= 0:
            raise UkjError(f"tensor '{name}': nbytes inválido")
        offset = t.get("offset")
        if not isinstance(offset, int) or offset < 0:
            raise UkjError(f"tensor '{name}': offset inválido")
        intervals.append((offset, offset + nbytes, name))

        subs = t.get("subs")
        if not isinstance(subs, list) or not subs:
            raise UkjError(f"tensor '{name}': sin subparámetros")
        cursor = 0
        for i, s in enumerate(subs):
            if not isinstance(s, dict):
                raise UkjError(f"tensor '{name}': subparámetro inválido")
            if s.get("index") != i:
                raise UkjError(f"tensor '{name}': índices de subparámetro no consecutivos")
            if s.get("byte_offset") != cursor:
                raise UkjError(f"tensor '{name}': subparámetros no contiguos")
            nb = s.get("nbytes")
            if not isinstance(nb, int) or nb <= 0:
                raise UkjError(f"tensor '{name}': subparámetro con tamaño inválido")
            cursor += nb
        if cursor != nbytes:
            raise UkjError(
                f"tensor '{name}': los subparámetros suman {cursor} y el tensor {nbytes}"
            )
        dens = t.get("density")
        if dens is not None:
            try:
                if parse_density(str(dens)) != len(subs):
                    raise UkjError(
                        f"tensor '{name}': densidad {dens} no coincide con {len(subs)} subparámetros"
                    )
            except ValueError as exc:
                raise UkjError(f"tensor '{name}': {exc}") from exc

    intervals.sort()
    prev_end = 0
    prev_name = ""
    for start, end, name in intervals:
        if start < prev_end:
            raise UkjError(f"tensores solapados: '{prev_name}' y '{name}'")
        prev_end = end
        prev_name = name

    if payload_len is not None:
        if not isinstance(payload_len, int) or payload_len <= 0:
            raise UkjError("payload_len inválido")
        for start, end, name in intervals:
            if end > payload_len:
                raise UkjError(
                    f"tensor '{name}' fuera del payload ({end} > {payload_len})"
                )

    routes = header.get("routes")
    if not isinstance(routes, list) or not routes:
        raise UkjError("la cabecera no contiene rutas")
    route_ids = set()
    referenced: set[str] = set()
    for r in routes:
        rid = r.get("id")
        if not rid or rid in route_ids:
            raise UkjError(f"ruta inválida o duplicada: {rid!r}")
        route_ids.add(rid)
        rt = r.get("tensors")
        if not isinstance(rt, list):
            raise UkjError(f"ruta '{rid}': lista de tensores inválida")
        for name in rt:
            if name not in names:
                raise UkjError(f"ruta '{rid}' referencia un tensor inexistente: {name!r}")
            if name in referenced:
                raise UkjError(f"tensor '{name}' asignado a más de una ruta")
            referenced.add(name)
    missing = names - referenced
    if missing:
        sample = ", ".join(sorted(missing)[:5])
        raise UkjError(f"{len(missing)} tensores sin ruta (p. ej. {sample})")

    ops = header.get("operators")
    if not isinstance(ops, list) or not ops:
        raise UkjError("la cabecera no contiene operadores")
    for op in ops:
        if not isinstance(op, dict) or not op.get("name"):
            raise UkjError("operador sin nombre")

    densities = header.get("densities")
    if not isinstance(densities, dict) or not densities.get("default"):
        raise UkjError("la cabecera no declara densidades")
    try:
        parse_density(str(densities["default"]))
    except ValueError as exc:
        raise UkjError(str(exc)) from exc
    validate_subtrees(header)
    # Validación del campo "partes" para sharding v2
    partes = header.get("partes")
    parte = header.get("parte")
    if partes is not None:
        if not isinstance(partes, int) or partes < 1:
            raise UkjError("el campo 'partes' debe ser un entero >= 1")
        if partes > 12:
            raise UkjError("el campo 'partes' excede el límite práctico de 12")
        if partes > 1:
            if not isinstance(parte, int) or parte < 1 or parte > partes:
                raise UkjError(
                    f"el campo 'parte' debe ser un entero entre 1 y {partes}"
                )
        elif parte is not None and parte != 1:
            raise UkjError("el campo 'parte' debe ser 1 cuando 'partes' es 1")
    elif parte is not None:
        raise UkjError("la cabecera declara 'parte' pero no 'partes'")


def read_exact(f, n: int) -> bytes:
    b = f.read(n)
    if len(b) != n:
        raise UkjError("archivo truncado")
    return b

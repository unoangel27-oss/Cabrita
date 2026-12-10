"""Materialización, verificación y reparación de .subs."""

from __future__ import annotations

import hashlib
import os
from typing import Any, Callable, Dict, Optional

from .container import (
    iter_range,
    open_subs,
    open_ukj,
    plan_subs_execution,
)
from .format import (
    AFFINITY_BY_ROLE,
    ALIGN,
    PREAMBLE,
    SUBS_MAGIC,
    SUBS_VERSION,
    UkjError,
    json_bytes,
    tensor_role,
    utc_now,
)

CHUNK = 16 * 1024 * 1024


def default_subs_root() -> str:
    home = os.environ.get("CABRITA_HOME") or os.path.join(
        os.path.expanduser("~"), ".cabrita"
    )
    return os.path.join(home, "models")


def subs_path_for(model_id: str, subs_root: Optional[str] = None) -> str:
    if not model_id or "/" in model_id or "\\" in model_id or model_id in (".", ".."):
        raise UkjError(f"model_id inválido para la ruta .subs: {model_id!r}")
    root = subs_root or default_subs_root()
    return os.path.join(root, model_id, "subs.subs")


def _entry_map(header: Dict[str, Any]) -> Dict[tuple[str, int], Dict[str, int]]:
    out = {}
    for t in header["tensors"]:
        for s in t["subs"]:
            out[(t["name"], int(s["index"]))] = {
                "byte_offset": int(t["offset"]) + int(s["byte_offset"]),
                "nbytes": int(s["nbytes"]),
            }
    return out


def extract_subs(
    ukj_path: str,
    subs_path: Optional[str] = None,
    subs_dir: Optional[str] = None,
    force: bool = True,
    log: Optional[Callable[[str], None]] = None,
) -> str:
    """Genera el .subs desde el .ukj (sin necesitar el GGUF original)."""
    log = log or (lambda msg: None)
    ukj = open_ukj(ukj_path, verify_payload=False, verify_trailer=True)
    model_id = str(ukj.header["model"]["id"])
    target = subs_path or subs_path_for(model_id, subs_dir)
    if os.path.exists(target) and not force:
        raise UkjError(f"el .subs ya existe: {target} (usa --force)")
    os.makedirs(os.path.dirname(target) or ".", exist_ok=True)

    entries, payload_len, execution = plan_subs_execution(ukj.header)
    log(
        f".subs v{SUBS_VERSION}: {len(entries)} subparámetros, "
        f"{payload_len / 1e9:.2f} GB, mapa de ejecución "
        f"{execution['affinities']}…"
    )

    # Pasada 1: checksum de cada subparámetro leído del .ukj.
    with open(ukj.path, "rb") as src:
        for e in entries:
            h = hashlib.sha256()
            abs_off = ukj.payload_offset + e["byte_offset"]
            for b in iter_range(src, abs_off, e["nbytes"]):
                h.update(b)
            e["sha256"] = h.hexdigest()

    header = {
        "format": "SUBS",
        "version": SUBS_VERSION,
        "created_at": utc_now(),
        "model_id": model_id,
        "source": {
            "file": os.path.basename(ukj.path),
            "size": ukj.file_size,
            "header_sha256": ukj.header_sha256,
            "payload_sha256": ukj.payload_sha256,
            "payload_len": ukj.payload_len,
        },
        "execution": execution,
        # Cabecera original completa: permite abrir el modelo solo con el
        # .subs (tokenizer, arquitectura, rutas y estructura de tensores).
        "ukj_header": ukj.header,
        "entries": entries,
    }
    header_bytes = json_bytes(header)
    header_sha = hashlib.sha256(header_bytes).hexdigest()

    tmp = f"{target}.tmp-{os.getpid()}"
    try:
        # Pasada 2: escribir payload y calcular su checksum real.
        h_payload = hashlib.sha256()
        h_file = hashlib.sha256()
        with open(ukj.path, "rb") as src, open(tmp, "wb") as out:
            preamble = PREAMBLE.pack(
                SUBS_MAGIC,
                SUBS_VERSION,
                len(header_bytes),
                bytes.fromhex(header_sha),
                payload_len,
                b"\0" * 32,  # se reescribe tras conocer el hash
            )
            out.write(preamble)
            h_file.update(preamble)
            out.write(header_bytes)
            h_file.update(header_bytes)
            cursor = 0
            for e in entries:
                # v2 es denso: los subparámetros van seguidos, sin relleno.
                if e["offset"] != cursor:
                    raise UkjError(
                        f"mapa de ejecución no contiguo en {e['tensor']} "
                        f"sub {e['index']}: {e['offset']} != {cursor}"
                    )
                abs_off = ukj.payload_offset + e["byte_offset"]
                for b in iter_range(src, abs_off, e["nbytes"]):
                    out.write(b)
                    h_payload.update(b)
                    h_file.update(b)
                cursor = e["offset"] + e["nbytes"]
            if cursor != payload_len:
                raise UkjError(
                    f"el payload .subs mide {cursor} y se esperaban {payload_len}"
                )
            out.write(h_file.digest())
            out.flush()
            os.fsync(out.fileno())
        # Reescribir el preámbulo con el checksum del payload definitivo.
        with open(tmp, "r+b") as out:
            out.seek(0)
            out.write(
                PREAMBLE.pack(
                    SUBS_MAGIC,
                    SUBS_VERSION,
                    len(header_bytes),
                    bytes.fromhex(header_sha),
                    payload_len,
                    h_payload.digest(),
                )
            )
            out.flush()
            os.fsync(out.fileno())
        # El trailer cubre el preámbulo definitivo: recalcularlo.
        with open(tmp, "rb") as f:
            h = hashlib.sha256()
            remaining = PREAMBLE.size + len(header_bytes) + payload_len
            while remaining > 0:
                b = f.read(min(CHUNK, remaining))
                if not b:
                    raise UkjError("archivo .subs temporal truncado")
                h.update(b)
                remaining -= len(b)
        with open(tmp, "r+b") as f:
            f.seek(PREAMBLE.size + len(header_bytes) + payload_len)
            f.write(h.digest())
            f.truncate()
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, target)
    except Exception:
        try:
            os.unlink(tmp)
        except OSError:
            pass
        raise

    check = verify_subs(ukj.path, target)
    if not check["ok"]:
        raise UkjError(f"el .subs recién creado no valida: {check['message']}")
    log(f".subs escrito: {target} ({os.path.getsize(target) / 1e9:.2f} GB)")
    return target


def _validate_execution(h: Dict[str, Any], ukj_header: Dict[str, Any]) -> Optional[str]:
    """Comprueba el mapa de ejecución v2 contra la cabecera embebida."""
    embedded = h.get("ukj_header")
    if not isinstance(embedded, dict):
        return "el .subs v2 no embebe la cabecera del .ukj"
    if (embedded.get("model") or {}).get("id") != (ukj_header.get("model") or {}).get("id"):
        return "la cabecera embebida pertenece a otro modelo"
    by_tensor = {t["name"]: t for t in embedded.get("tensors") or []}
    if set(by_tensor) != {t["name"] for t in ukj_header["tensors"]}:
        return "el índice embebido no coincide con los tensores del .ukj"
    execution = h.get("execution") or {}
    if int(execution.get("version", 0)) != 1:
        return "mapa de ejecución desconocido (se espera version=1)"
    entries = h.get("entries") or []
    if int(execution.get("entries", -1)) != len(entries):
        return "el mapa de ejecución no declara todas las entradas"
    roles: Dict[str, int] = {}
    affinities: Dict[str, int] = {}
    seen_order = set()
    for e in entries:
        tensor = by_tensor.get(e.get("tensor"))
        if tensor is None:
            return f"entrada de un tensor ausente en el índice: {e.get('tensor')}"
        role = e.get("role")
        if role != tensor_role(tensor["name"]):
            return (
                f"rol incoherente en {e.get('tensor')} sub {e.get('index')}: "
                f"{role!r}"
            )
        affinity = e.get("affinity")
        if affinity not in (
            "embedding", "norm", "attention", "router", "shared",
            "dense", "experts", "output",
        ):
            return f"afinidad desconocida en {e.get('tensor')}: {affinity!r}"
        # La afinidad se deriva del rol: el par debe casar. Sin esta
        # comprobación un mapa podía mover una copia de caja de routing
        # manteniendo los recuentos y pasaba como válido.
        esperada = AFFINITY_BY_ROLE.get(role)
        if affinity != esperada:
            return (
                f"afinidad incoherente en {e.get('tensor')} sub {e.get('index')}: "
                f"{affinity!r} (el rol {role!r} usa {esperada!r})"
            )
        order = int(e.get("load_order", -1))
        if order < 0 or order >= len(entries) or order in seen_order:
            return f"orden de carga inválido en {e.get('tensor')} sub {e.get('index')}"
        seen_order.add(order)
        roles[role] = roles.get(role, 0) + 1
        affinities[e["affinity"]] = affinities.get(e["affinity"], 0) + 1
        if int(e.get("row_start", -1)) < 0 or int(e.get("row_count", -1)) < 0:
            return f"filas inválidas en {e.get('tensor')} sub {e.get('index')}"
    if int(execution.get("entries", 0)) != len(seen_order):
        return "load_order no forma una permutación completa"
    if (execution.get("roles") or {}) != roles:
        return "los recuentos de rol del mapa no coinciden"
    if (execution.get("affinities") or {}) != affinities:
        return "los recuentos de afinidad del mapa no coinciden"
    return None


def verify_subs(
    ukj_path: str,
    subs_path: Optional[str] = None,
    subs_dir: Optional[str] = None,
) -> Dict[str, Any]:
    """Comprueba que el .subs corresponde al .ukj y que sus bytes son íntegros."""
    ukj = open_ukj(ukj_path, verify_payload=False, verify_trailer=True)
    target = subs_path or subs_path_for(str(ukj.header["model"]["id"]), subs_dir)
    if not os.path.isfile(target):
        return {
            "ok": False,
            "status": "missing",
            "path": target,
            "message": f"no existe el .subs: {target}",
        }
    try:
        subs = open_subs(target, verify_payload=True)
    except UkjError as exc:
        return {"ok": False, "status": "invalid", "path": target, "message": str(exc)}

    h = subs.header
    if h.get("model_id") != ukj.header["model"]["id"]:
        return {
            "ok": False,
            "status": "mismatch",
            "path": target,
            "message": "el .subs pertenece a otro modelo",
        }
    src = h.get("source") or {}
    if (
        src.get("header_sha256") != ukj.header_sha256
        or src.get("payload_sha256") != ukj.payload_sha256
        or int(src.get("payload_len", -1)) != ukj.payload_len
    ):
        return {
            "ok": False,
            "status": "desync",
            "path": target,
            "message": "el .subs está desincronizado con el .ukj actual",
        }

    version = int(h.get("version", 1))
    if version >= 2:
        problem = _validate_execution(h, ukj.header)
        if problem:
            return {
                "ok": False,
                "status": "invalid",
                "path": target,
                "message": problem,
            }

    expected = _entry_map(ukj.header)
    seen = set()
    cursor = 0
    with open(target, "rb") as f:
        for pos, e in enumerate(h.get("entries") or []):
            key = (e.get("tensor"), int(e.get("index", -1)))
            if key in seen:
                return {
                    "ok": False,
                    "status": "invalid",
                    "path": target,
                    "message": f"entrada duplicada en .subs: {key}",
                }
            seen.add(key)
            exp = expected.get(key)
            if exp is None:
                return {
                    "ok": False,
                    "status": "invalid",
                    "path": target,
                    "message": f"el .subs tiene un subparámetro que el .ukj no declara: {key}",
                }
            if int(e.get("nbytes", -1)) != exp["nbytes"]:
                return {
                    "ok": False,
                    "status": "invalid",
                    "path": target,
                    "message": f"tamaño distinto para {key}",
                }
            off = int(e.get("offset", -1))
            if version >= 2:
                if off != cursor:
                    return {
                        "ok": False,
                        "status": "invalid",
                        "path": target,
                        "message": (
                            f"payload v2 no contiguo en {key}: offset {off}, "
                            f"se esperaba {cursor}"
                        ),
                    }
                if not 0 <= int(e.get("load_order", -1)) < len(h.get("entries") or []):
                    return {
                        "ok": False,
                        "status": "invalid",
                        "path": target,
                        "message": f"load_order fuera de rango en {key}",
                    }
            elif off < cursor or off % ALIGN != 0:
                return {
                    "ok": False,
                    "status": "invalid",
                    "path": target,
                    "message": f"offset inválido en .subs para {key}",
                }
            got = hashlib.sha256()
            for b in iter_range(f, subs.payload_offset + off, exp["nbytes"]):
                got.update(b)
            if got.hexdigest() != e.get("sha256"):
                return {
                    "ok": False,
                    "status": "corrupt",
                    "path": target,
                    "message": f"bytes corruptos en {key[0]} sub {key[1]}",
                }
            cursor = off + exp["nbytes"]
    missing = set(expected) - seen
    if missing:
        return {
            "ok": False,
            "status": "incomplete",
            "path": target,
            "message": f"faltan {len(missing)} subparámetros en el .subs",
        }
    return {
        "ok": True,
        "status": "ok",
        "path": target,
        "model_id": ukj.header["model"]["id"],
        "entries": len(seen),
        "bytes": cursor,
        "message": "el .subs coincide con el .ukj",
    }


def ensure_subs(
    ukj_path: str,
    subs_path: Optional[str] = None,
    subs_dir: Optional[str] = None,
    log: Optional[Callable[[str], None]] = None,
) -> Dict[str, Any]:
    """Repara el .subs si falta o no coincide; no toca nada si ya está bien."""
    log = log or (lambda msg: None)
    check = verify_subs(ukj_path, subs_path, subs_dir)
    if check["ok"]:
        log(f".subs OK: {check['path']}")
        return check
    log(f".subs {check['status']}: {check['message']}; regenerando…")
    existed = os.path.exists(check["path"])
    target = extract_subs(
        ukj_path,
        subs_path=check["path"],
        subs_dir=subs_dir,
        force=True,
        log=log,
    )
    result = verify_subs(ukj_path, target)
    result["repaired"] = True
    result["action"] = "reparado" if existed else "creado"
    return result

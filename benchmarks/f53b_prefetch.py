#!/usr/bin/env python3
"""Medición ISS-43 / F5.3.b: ruta real chat con hash, desglose de apertura y
prefetch por slab/capa con presupuesto.

Protocolo de caché fría sin root:
  1. `mmap(2)` de solo lectura sobre el fichero objetivo.
  2. `madvise(addr, size, MADV_DONTNEED)` y, si existe, `posix_fadvise(fd, 0,
     0, POSIX_FADV_DONTNEED)`.
  3. `mincore(2)` comprueba que las páginas mapeadas quedan con bit de
     residencia 0 (el script aborta si queda alguna residente).
  4. Se lanza el binario; en `chat --drop-page-cache` además se vacía la
     página cache interna justo antes del prefill.

La ruta real es `cabrita chat <file> --prompt hi --max-tokens 1 --ctx 64
--no-memory --json --no-stream --temperature 0` (verificación SHA-256 de
payload y trailer activa por defecto). Cada repetición usa un fichero frío y
las variantes se ejecutan en orden barajado con semilla fija por repetición.

Por defecto `--subs` se deriva de `--ukj` (mismo nombre con extensión `.subs`)
y, si aún no existe, el script lo regenera con el binario actual:
`cabrita subs extract <ukj> --out <subs> --force`. El binario previo a F5.3.b
para la suite `bench_no_hash` es opcional: se pasa con `--baseline-bin <ruta>`
y, si no se indica, esa comparación se omite con un aviso.
"""

import argparse
import ctypes
import json
import math
import os
import platform
import random
import statistics
import struct
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
UKJ = ROOT / "out" / "olmoe-q2_k-p8_p.ukj"
DEFAULT_BIN = ROOT / "rust" / "target" / "release" / "cabrita"
DEFAULT_OUT = ROOT / "benchmarks" / "results" / "f53b_subs_prefetch.json"

PAGE = 4096
PROT_READ = 1
MAP_SHARED = 1
MADV_DONTNEED = 4
POSIX_FADV_DONTNEED = 4

_libc = ctypes.CDLL("libc.so.6", use_errno=True)
_libc.mmap.restype = ctypes.c_void_p
_libc.mmap.argtypes = [
    ctypes.c_void_p,
    ctypes.c_size_t,
    ctypes.c_int,
    ctypes.c_int,
    ctypes.c_int,
    ctypes.c_long,
]
_libc.munmap.argtypes = [ctypes.c_void_p, ctypes.c_size_t]
_libc.munmap.restype = ctypes.c_int
_libc.madvise.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int]
_libc.madvise.restype = ctypes.c_int
_libc.posix_fadvise.argtypes = [
    ctypes.c_int,
    ctypes.c_long,
    ctypes.c_long,
    ctypes.c_int,
]
_libc.posix_fadvise.restype = ctypes.c_int
_libc.mincore.argtypes = [
    ctypes.c_void_p,
    ctypes.c_size_t,
    ctypes.POINTER(ctypes.c_ubyte),
]
_libc.mincore.restype = ctypes.c_int


def _errno() -> str:
    return os.strerror(ctypes.get_errno())


def evict_file(path: Path) -> dict:
    """Expulsa de page cache todas las páginas de `path` y lo verifica."""
    fd = os.open(path, os.O_RDONLY)
    try:
        size = os.fstat(fd).st_size
        addr = _libc.mmap(None, size, PROT_READ, MAP_SHARED, fd, 0)
        if addr in (None, ctypes.c_void_p(-1).value):
            raise OSError(ctypes.get_errno(), f"mmap {path}: {_errno()}")
        try:
            if _libc.madvise(ctypes.c_void_p(addr), size, MADV_DONTNEED) != 0:
                raise OSError(ctypes.get_errno(), f"madvise {path}: {_errno()}")
            rc = _libc.posix_fadvise(fd, 0, 0, POSIX_FADV_DONTNEED)
            if rc != 0:
                raise OSError(rc, f"posix_fadvise {path}: {os.strerror(rc)}")
            pages = (size + PAGE - 1) // PAGE
            vec = (ctypes.c_ubyte * pages)()
            if _libc.mincore(ctypes.c_void_p(addr), size, vec) != 0:
                raise OSError(ctypes.get_errno(), f"mincore {path}: {_errno()}")
            resident = sum(1 for v in vec if v & 1)
            if resident != 0:
                raise RuntimeError(
                    f"{path}: {resident}/{pages} páginas siguen residentes tras evacuar"
                )
            return {"pages": pages, "resident_after": resident}
        finally:
            _libc.munmap(ctypes.c_void_p(addr), size)
    finally:
        os.close(fd)


def parse_profile(stderr: str):
    for line in stderr.splitlines():
        if line.startswith("CABRITA_OPEN_PROFILE "):
            try:
                return json.loads(line.split(" ", 1)[1])
            except json.JSONDecodeError:
                return None
    return None


def run_variant(
    variant: str,
    rep: int,
    binary: Path,
    target: Path,
    args: list[str],
    env_extra: dict[str, str],
    seed: int,
) -> dict:
    evict = evict_file(target)
    env = os.environ.copy()
    env["CABRITA_OPEN_PROFILE"] = "1"
    env.update(env_extra)
    cmd = [str(binary)] + args + [str(target)]
    started = time.monotonic()
    proc = subprocess.run(cmd, capture_output=True, text=True, env=env, timeout=600)
    wall_ms = (time.monotonic() - started) * 1000.0
    if proc.returncode != 0:
        raise RuntimeError(
            f"{variant} rep {rep}: exit {proc.returncode}\n"
            f"cmd: {' '.join(cmd)}\nstderr:\n{proc.stderr[-2000:]}"
        )
    data = json.loads(proc.stdout)
    metrics = data.get("metrics", {})
    profile = parse_profile(proc.stderr)
    load_ms = data.get("load_ms")
    derived = {}
    if profile:
        derived["profile_parse_total_ms"] = (
            profile["parse_ms"] + profile["validate_ms"] + profile["embedded_ms"]
        )
        if isinstance(load_ms, (int, float)):
            derived["post_open_ms"] = load_ms - profile["total_ms"]
    sample = {
        "variant": variant,
        "rep": rep,
        "order_seed": seed,
        "binary": str(binary),
        "target": str(target),
        "cmd": cmd,
        "env": env_extra,
        "wall_ms": round(wall_ms, 3),
        "evict": evict,
        "load_ms": load_ms,
        "prefill_ms": metrics.get("prefill_ms"),
        "decode_ms": metrics.get("decode_ms"),
        "latency_ms": metrics.get("latency_ms"),
        "ttft_ms": metrics.get("ttft_ms"),
        "prompt_tokens": metrics.get("prompt_tokens"),
        "generated_tokens": metrics.get("generated_tokens"),
        "prefetch_advised_bytes": data.get("prefetch_advised_bytes"),
        "prefetch": data.get("prefetch"),
        "profile": profile,
        "derived": derived,
    }
    return sample


def run_suite(
    name: str,
    suite_variants: list[dict],
    n: int,
    seed: int,
) -> dict:
    samples: list[dict] = []
    rng = random.Random(seed)
    for rep in range(n):
        order = list(range(len(suite_variants)))
        rng.shuffle(order)
        for idx in order:
            v = suite_variants[idx]
            sample = run_variant(
                variant=v["name"],
                rep=rep,
                binary=v["binary"],
                target=v["target"],
                args=v["args"],
                env_extra=v["env"],
                seed=seed,
            )
            samples.append(sample)
            print(
                f"[{name}] rep {rep + 1}/{n} {v['name']}: "
                f"load={sample['load_ms']:.2f} ms "
                f"prefill={sample['prefill_ms']:.1f} ms "
                f"profile={(sample['profile'] or {}).get('total_ms')}",
                flush=True,
            )
    variants = {}
    for v in suite_variants:
        rows = [s for s in samples if s["variant"] == v["name"]]
        metrics = {}
        for field in (
            "load_ms",
            "prefill_ms",
            "decode_ms",
            "latency_ms",
            "wall_ms",
            "prefetch_advised_bytes",
        ):
            vals = [s[field] for s in rows if isinstance(s.get(field), (int, float))]
            if vals:
                metrics[field] = summarize(vals)
        for phase in (
            "io_ms",
            "hash_ms",
            "parse_ms",
            "validate_ms",
            "embedded_ms",
            "rest_ms",
            "total_ms",
        ):
            vals = [
                s["profile"][phase]
                for s in rows
                if s.get("profile") and isinstance(s["profile"].get(phase), (int, float))
            ]
            if vals:
                metrics[f"profile_{phase}"] = summarize(vals)
        for key in ("profile_parse_total_ms", "post_open_ms"):
            vals = [
                s["derived"][key]
                for s in rows
                if isinstance(s.get("derived", {}).get(key), (int, float))
            ]
            if vals:
                metrics[f"derived_{key}"] = summarize(vals)
        variants[v["name"]] = {
            "cmd": rows[0]["cmd"],
            "env": rows[0]["env"],
            "target": rows[0]["target"],
            "binary": rows[0]["binary"],
            "metrics": metrics,
        }
    comparisons = {}
    names = [v["name"] for v in suite_variants]
    if name == "chat_real":
        pairs = [
            ("subs_prefetch_on", "ukj"),
            ("subs_prefetch_off", "ukj"),
            ("subs_prefetch_on", "subs_prefetch_off"),
        ]
    elif name == "chat_cold_prefill":
        pairs = [("subs_prefetch_on", "subs_prefetch_off")]
    else:
        pairs = [("subs_new", "subs_baseline_old"), ("subs_new", "ukj")]
        if "subs_baseline_old" in names:
            pairs.append(("subs_baseline_old", "ukj"))
    for a, b in pairs:
        if a not in names or b not in names:
            continue
        rows_a = [s for s in samples if s["variant"] == a]
        rows_b = [s for s in samples if s["variant"] == b]
        comp = {}
        specs = [
            ("load_ms", lambda s: s.get("load_ms")),
            ("prefill_ms", lambda s: s.get("prefill_ms")),
            ("decode_ms", lambda s: s.get("decode_ms")),
            ("latency_ms", lambda s: s.get("latency_ms")),
            ("profile_io_ms", lambda s: (s.get("profile") or {}).get("io_ms")),
            ("profile_hash_ms", lambda s: (s.get("profile") or {}).get("hash_ms")),
            ("profile_parse_ms", lambda s: (s.get("profile") or {}).get("parse_ms")),
            (
                "profile_validate_ms",
                lambda s: (s.get("profile") or {}).get("validate_ms"),
            ),
            (
                "profile_embedded_ms",
                lambda s: (s.get("profile") or {}).get("embedded_ms"),
            ),
            ("profile_rest_ms", lambda s: (s.get("profile") or {}).get("rest_ms")),
            ("profile_total_ms", lambda s: (s.get("profile") or {}).get("total_ms")),
            (
                "derived_parse_total_ms",
                lambda s: (s.get("derived") or {}).get("profile_parse_total_ms"),
            ),
            (
                "derived_post_open_ms",
                lambda s: (s.get("derived") or {}).get("post_open_ms"),
            ),
        ]
        for label, getter in specs:
            va = [v for s in rows_a if isinstance((v := getter(s)), (int, float))]
            vb = [v for s in rows_b if isinstance((v := getter(s)), (int, float))]
            if va and vb:
                comp[label] = welch_compare(va, vb)
        comparisons[f"{a}_vs_{b}"] = comp
    return {
        "command": (
            "cabrita bench <target> --prompt hi --tokens 1 --ctx 64 --json --drop-page-cache"
            if name == "bench_no_hash"
            else "cabrita chat <target> --prompt hi --max-tokens 1 --ctx 64 --no-memory --json --no-stream --temperature 0"
        ),
        "extra_args": [v["args"] for v in suite_variants],
        "n_per_variant": n,
        "variants": variants,
        "comparisons": comparisons,
        "samples": samples,
    }


def summarize(values: list[float]) -> dict:
    return {
        "n": len(values),
        "median": round(statistics.median(values), 3),
        "mean": round(statistics.fmean(values), 3),
        "min": round(min(values), 3),
        "max": round(max(values), 3),
        "stdev": round(statistics.stdev(values), 3) if len(values) > 1 else 0.0,
    }


def _t_pdf(x: float, df: float) -> float:
    coef = math.exp(
        math.lgamma((df + 1.0) / 2.0)
        - math.lgamma(df / 2.0)
        - 0.5 * math.log(df * math.pi)
    )
    return coef * (1.0 + x * x / df) ** (-(df + 1.0) / 2.0)


def _t_two_sided_p(t: float, df: float) -> float:
    """P(|T_df| >= |t|) por integración numérica (Simpson, sin dependencias)."""
    t = abs(t)
    if t == 0.0:
        return 1.0
    n = 8000
    if n % 2:
        n += 1
    h = t / n
    total = _t_pdf(0.0, df) + _t_pdf(t, df)
    for i in range(1, n):
        total += (4.0 if i % 2 else 2.0) * _t_pdf(i * h, df)
    integral = total * h / 3.0
    return max(0.0, min(1.0, 1.0 - 2.0 * integral))


def welch_compare(a: list[float], b: list[float]) -> dict:
    """Diferencia (a - b) con t de Welch aproximada (dos colas)."""
    ma, mb = statistics.fmean(a), statistics.fmean(b)
    va = statistics.variance(a) if len(a) > 1 else 0.0
    vb = statistics.variance(b) if len(b) > 1 else 0.0
    se2 = va / len(a) + vb / len(b)
    diff = ma - mb
    if se2 <= 0.0:
        return {
            "mean_diff": round(diff, 3),
            "t": None,
            "df": None,
            "p_two_sided_approx": None,
        }
    se = math.sqrt(se2)
    t = diff / se
    denom = (va / len(a)) ** 2 / max(len(a) - 1, 1) + (
        vb / len(b)
    ) ** 2 / max(len(b) - 1, 1)
    df = se2 * se2 / denom if denom > 0 else float(len(a) + len(b) - 2)
    p = _t_two_sided_p(t, df)
    return {
        "mean_diff": round(diff, 3),
        "t": round(t, 3),
        "df": round(df, 2),
        "p_two_sided_approx": round(p, 4),
        "median_diff": round(statistics.median(a) - statistics.median(b), 3),
    }


def file_info(path: Path) -> dict:
    with open(path, "rb") as f:
        pre = f.read(16)
    magic = pre[:4].decode("ascii", errors="replace")
    version = struct.unpack("<I", pre[4:8])[0]
    header_len = struct.unpack("<Q", pre[8:16])[0]
    return {
        "path": str(path),
        "magic": magic,
        "version": version,
        "bytes": path.stat().st_size,
        "header_bytes": header_len,
    }


def hardware_info() -> dict:
    cpu = "desconocido"
    try:
        for line in Path("/proc/cpuinfo").read_text().splitlines():
            if line.startswith("model name"):
                cpu = line.split(":", 1)[1].strip()
                break
    except OSError:
        pass
    ram_bytes = None
    try:
        for line in Path("/proc/meminfo").read_text().splitlines():
            if line.startswith("MemTotal:"):
                ram_bytes = int(line.split()[1]) * 1024
                break
    except OSError:
        pass
    return {
        "cpu": cpu,
        "logical_cpus": os.cpu_count(),
        "ram_bytes": ram_bytes,
        "ram_gb_decimal": (
            round(ram_bytes / 1_000_000_000, 2) if ram_bytes else None
        ),
        "kernel": platform.release(),
        "machine": platform.machine(),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--n", type=int, default=9)
    parser.add_argument("--bin", type=Path, default=DEFAULT_BIN)
    parser.add_argument(
        "--baseline-bin",
        type=Path,
        default=None,
        help=(
            "binario previo a F5.3.b para la suite bench_no_hash; si se omite, "
            "esa comparación no se ejecuta"
        ),
    )
    parser.add_argument("--ukj", type=Path, default=UKJ)
    parser.add_argument(
        "--subs",
        type=Path,
        default=None,
        help="mapa .subs; por defecto <ukj>.subs y se regenera si no existe",
    )
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--seed", type=int, default=20261217)
    parser.add_argument(
        "--skip-bench-baseline",
        action="store_true",
        help="omite la comparación con el binario previo a la optimización",
    )
    args = parser.parse_args()
    if not args.bin.is_file():
        print(f"no existe el binario {args.bin}", file=sys.stderr)
        return 2
    if not args.ukj.is_file():
        print(
            f"no existe el modelo {args.ukj}; colócalo ahí o pasa --ukj <ruta>",
            file=sys.stderr,
        )
        return 2
    if args.subs is None:
        args.subs = args.ukj.with_suffix(".subs")
    subs_generated = False
    subs_extract_command = None
    if not args.subs.is_file():
        args.subs.parent.mkdir(parents=True, exist_ok=True)
        subs_extract_command = [
            str(args.bin),
            "subs",
            "extract",
            str(args.ukj),
            "--out",
            str(args.subs),
            "--force",
        ]
        print(
            f"generando {args.subs}: {' '.join(subs_extract_command)}",
            file=sys.stderr,
        )
        proc = subprocess.run(subs_extract_command, capture_output=True, text=True)
        if proc.returncode != 0 or not args.subs.is_file():
            print(
                f"no se pudo generar el modelo {args.subs} "
                f"(exit {proc.returncode}): {proc.stderr.strip() or proc.stdout.strip()}",
                file=sys.stderr,
            )
            return 2
        subs_generated = True

    n = args.n

    chat_args = [
        "chat",
        "--prompt",
        "hi",
        "--max-tokens",
        "1",
        "--ctx",
        "64",
        "--no-memory",
        "--json",
        "--no-stream",
        "--temperature",
        "0",
    ]
    variants_real = [
        {
            "name": "ukj",
            "binary": args.bin,
            "target": args.ukj,
            "args": chat_args,
            "env": {},
        },
        {
            "name": "subs_prefetch_on",
            "binary": args.bin,
            "target": args.subs,
            "args": chat_args,
            "env": {"CABRITA_SUBS_PREFETCH": "1", "CABRITA_PREFETCH_MB": "64"},
        },
        {
            "name": "subs_prefetch_off",
            "binary": args.bin,
            "target": args.subs,
            "args": chat_args,
            "env": {"CABRITA_SUBS_PREFETCH": "0"},
        },
    ]
    variants_cold = [
        {
            "name": "subs_prefetch_on",
            "binary": args.bin,
            "target": args.subs,
            "args": chat_args + ["--drop-page-cache"],
            "env": {"CABRITA_SUBS_PREFETCH": "1", "CABRITA_PREFETCH_MB": "64"},
        },
        {
            "name": "subs_prefetch_off",
            "binary": args.bin,
            "target": args.subs,
            "args": chat_args + ["--drop-page-cache"],
            "env": {"CABRITA_SUBS_PREFETCH": "0"},
        },
    ]
    bench_args = [
        "bench",
        "--prompt",
        "hi",
        "--tokens",
        "1",
        "--ctx",
        "64",
        "--json",
        "--drop-page-cache",
    ]
    variants_bench = [
        {
            "name": "ukj",
            "binary": args.bin,
            "target": args.ukj,
            "args": bench_args,
            "env": {},
        },
        {
            "name": "subs_new",
            "binary": args.bin,
            "target": args.subs,
            "args": bench_args,
            "env": {"CABRITA_SUBS_PREFETCH": "0"},
        },
    ]
    baseline_omitted = False
    if not args.skip_bench_baseline:
        if args.baseline_bin is None:
            baseline_omitted = True
        elif not args.baseline_bin.is_file():
            print(f"no existe el binario baseline {args.baseline_bin}", file=sys.stderr)
            return 2
        else:
            variants_bench.append(
                {
                    "name": "subs_baseline_old",
                    "binary": args.baseline_bin,
                    "target": args.subs,
                    "args": bench_args,
                    "env": {},
                }
            )

    started = time.strftime("%Y-%m-%dT%H:%M:%S%z")
    result = {
        "issue": "ISS-43 · F5.3.b · prefetch por slab/capa y desglose de carga del .subs",
        "date": time.strftime("%Y-%m-%d"),
        "started": started,
        "hardware": hardware_info(),
        "python": platform.python_version(),
        "binaries": {
            "current": str(args.bin),
            "baseline_pre_optimization": (
                str(args.baseline_bin)
                if args.baseline_bin is not None
                and not args.skip_bench_baseline
                and args.baseline_bin.is_file()
                else None
            ),
        },
        "files": {
            "ukj": file_info(args.ukj),
            "subs": file_info(args.subs),
        },
        "subs_generated_by_script": subs_generated,
        "subs_extract_command": subs_extract_command,
        "protocol": {
            "cold_cache": (
                "por repetición y antes de lanzar el proceso: mmap(2) de solo "
                "lectura, madvise(MADV_DONTNEED), posix_fadvise(POSIX_FADV_DONTNEED), "
                "mincore(2) con 0 páginas residentes verificadas; aborta si queda "
                "alguna. Sin root (no se escribe /proc/sys/vm/drop_caches)."
            ),
            "real_route": (
                "chat con verificación SHA-256 por defecto (payload y trailer); "
                "hash lee el fichero completo y deja el payload en page cache, "
                "igual que en el uso real."
            ),
            "cold_prefill": (
                "chat con --drop-page-cache: tras abrir y hashear, vacía la "
                "page cache interna del modelo antes del prefill para medir el "
                "prefetch con pesos fríos."
            ),
            "order": (
                "variantes en orden barajado con random.Random(seed + rep); "
                "se guarda la semilla y cada muestra cruda."
            ),
            "t_test": (
                "diferencia de medias con t de Welch aproximada (dos colas), "
                "sin recortar atípicos; el p-valor se integra numéricamente."
            ),
        },
        "matrix": {
            "chat_real": [
                {
                    "name": "ukj",
                    "target": "ukj",
                    "env": {},
                    "args": chat_args,
                },
                {
                    "name": "subs_prefetch_on",
                    "target": "subs",
                    "env": {"CABRITA_SUBS_PREFETCH": "1", "CABRITA_PREFETCH_MB": "64"},
                    "args": chat_args,
                },
                {
                    "name": "subs_prefetch_off",
                    "target": "subs",
                    "env": {"CABRITA_SUBS_PREFETCH": "0"},
                    "args": chat_args,
                },
            ],
            "chat_cold_prefill": [
                {
                    "name": "subs_prefetch_on",
                    "target": "subs",
                    "env": {"CABRITA_SUBS_PREFETCH": "1", "CABRITA_PREFETCH_MB": "64"},
                    "args": chat_args + ["--drop-page-cache"],
                },
                {
                    "name": "subs_prefetch_off",
                    "target": "subs",
                    "env": {"CABRITA_SUBS_PREFETCH": "0"},
                    "args": chat_args + ["--drop-page-cache"],
                },
            ],
            "bench_no_hash": [
                {
                    "name": "ukj",
                    "target": "ukj",
                    "env": {},
                    "args": bench_args,
                },
                {
                    "name": "subs_new",
                    "target": "subs",
                    "env": {"CABRITA_SUBS_PREFETCH": "0"},
                    "args": bench_args,
                },
            ]
            + (
                [
                    {
                        "name": "subs_baseline_old",
                        "target": "subs",
                        "env": {},
                        "args": bench_args,
                        "binary": "baseline_pre_optimization",
                    }
                ]
                if args.baseline_bin is not None and not args.skip_bench_baseline
                else []
            ),
        },
        "n_per_variant": n,
    }
    warnings = []
    if baseline_omitted:
        warnings.append(
            "sin --baseline-bin: se omite bench no-hash baseline "
            "(usa --baseline-bin <binario pre-F5.3.b> para incluirlo)"
        )
    if warnings:
        result["warnings"] = warnings

    result["suites"] = {}
    result["suites"]["chat_real"] = run_suite(
        "chat_real", variants_real, n, args.seed + 1
    )
    result["suites"]["chat_cold_prefill"] = run_suite(
        "chat_cold_prefill", variants_cold, n, args.seed + 2
    )
    result["suites"]["bench_no_hash"] = run_suite(
        "bench_no_hash", variants_bench, n, args.seed + 3
    )
    result["finished"] = time.strftime("%Y-%m-%dT%H:%M:%S%z")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, ensure_ascii=False, indent=1) + "\n")
    print(f"resultados en {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

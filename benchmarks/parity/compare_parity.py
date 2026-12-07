#!/usr/bin/env python3
"""Compara la distribución por posición de Cabrita con la de llama.cpp.

Para cada posición del texto (maestro-alumno por prefijos) se pide a
`llama-server` la distribución nativa (`/completion` con `n_probs`) y se
contrasta con la de `cabrita parity --positions N`. Se comprueban cuatro
cosas:

1. el tokenizador produce los mismos ids,
2. el top-1 coincide,
3. el top-5 se solapa,
4. la diferencia de logprob del argmax de llama.cpp es pequeña.

Salida con código 1 si algún umbral se incumple, para poder usarlo como test
de regresión de la paridad.

Uso:
    benchmarks/parity/compare_parity.py --text benchmarks/parity-corpus.txt \
        --probes 16
"""

from __future__ import annotations

import argparse
import json
import os
import signal
import subprocess
import sys
import time
import urllib.error
import urllib.request

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
DEFAULT_GGUF = os.path.join(ROOT, "model", "gpt-oss-20b-Q4_K_S.gguf")
DEFAULT_UKJ = os.path.join(ROOT, "out", "gpt-oss-20b-p8_p.ukj")
DEFAULT_CABRITA = os.path.join(ROOT, "rust", "target", "release", "cabrita")
DEFAULT_SERVER = os.path.join(ROOT, "tools", "llama-b12900", "llama-server")


def post(port: int, path: str, payload: dict, timeout: float = 600.0) -> dict:
    data = json.dumps(payload).encode()
    req = urllib.request.Request(
        f"http://127.0.0.1:{port}{path}",
        data=data,
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read())


def wait_health(port: int, proc: subprocess.Popen, deadline: float = 180.0) -> None:
    start = time.time()
    while time.time() - start < deadline:
        if proc.poll() is not None:
            raise RuntimeError("llama-server terminó antes de estar listo")
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=2):
                return
        except (urllib.error.URLError, ConnectionError):
            time.sleep(1.0)
    raise RuntimeError("llama-server no respondió en el tiempo previsto")


def llama_top(port: int, prefix, top_k: int) -> list[dict]:
    out = post(
        port,
        "/completion",
        {
            "prompt": prefix,
            "n_predict": 1,
            "temperature": 0.0,
            "top_k": 0,
            "top_p": 1.0,
            "n_probs": top_k,
            "cache_prompt": False,
        },
    )
    probs = out.get("completion_probabilities") or []
    if not probs:
        raise RuntimeError(f"respuesta sin logprobs: {str(out)[:200]}")
    return probs[0]["top_logprobs"]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--text", default=os.path.join(ROOT, "benchmarks", "parity-corpus.txt"))
    ap.add_argument("--gguf", default=DEFAULT_GGUF)
    ap.add_argument("--ukj", default=DEFAULT_UKJ)
    ap.add_argument("--cabrita", default=DEFAULT_CABRITA)
    ap.add_argument("--server", default=DEFAULT_SERVER)
    ap.add_argument("--port", type=int, default=18090)
    ap.add_argument("--ctx", type=int, default=2048)
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--probes", type=int, default=16, help="posiciones finales a comparar")
    ap.add_argument("--top-k", type=int, default=5)
    ap.add_argument("--json", action="store_true")
    ap.add_argument("--log", default="/tmp/opencode/parity-llama-server.log")
    ap.add_argument(
        "--ids-file",
        help="JSON con los ids exactos (misma secuencia en ambos motores, sin detokenizar)",
    )
    ap.add_argument(
        "--cabrita-json",
        help="reutiliza una salida JSON ya calculada de `cabrita parity --json`",
    )
    args = ap.parse_args()

    seq_ids = None
    if args.ids_file:
        seq_ids = json.load(open(args.ids_file))
        if len(seq_ids) < 2:
            print("error: secuencia de ids demasiado corta", file=sys.stderr)
            return 2
        text = ""
    else:
        text = open(args.text, encoding="utf-8").read()
        # Primer párrafo: suficiente para los sondeos y barato de prefillar.
        text = text.strip().split("\n\n")[0].strip()
        if not text:
            print("error: texto vacío", file=sys.stderr)
            return 2

    t0 = time.time()
    if args.cabrita_json:
        mine = json.load(open(args.cabrita_json))
        cabrita_s = 0.0
        print(f"cabrita: {args.cabrita_json} (reutilizado)")
    else:
      prompt_args = ["--ids", args.ids_file] if seq_ids is not None else ["--text", text]
      run = subprocess.run(
        [
            args.cabrita,
            "parity",
            args.ukj,
            *prompt_args,
            "--ctx",
            str(args.ctx),
            "--top-k",
            str(args.top_k),
            "--positions",
            str(args.probes),
            "--no-verify-payload",
            "--json",
        ],
        capture_output=True,
        text=True,
    )
      if run.returncode != 0:
        print(f"error de cabrita: {run.stderr.strip()[:600]}", file=sys.stderr)
        return 2
      mine = json.loads(run.stdout)
      cabrita_s = time.time() - t0
    print(
        f"cabrita: {len(mine['prompt_tokens'])} tokens de prompt · "
        f"{len(mine['positions'])} posiciones · {cabrita_s:.1f} s"
    )

    log = open(args.log, "w")
    server = subprocess.Popen(
        [
            args.server,
            "-m",
            args.gguf,
            "--port",
            str(args.port),
            "-c",
            str(args.ctx),
            "-t",
            str(args.threads),
            "-ngl",
            "0",
            "--no-webui",
            "--log-disable",
        ],
        stdout=log,
        stderr=subprocess.STDOUT,
    )
    results = []
    try:
        wait_health(args.port, server)
        print("llama-server listo")
        if seq_ids is not None:
            ids = list(seq_ids)
            tokenizer_ok = ids == mine["prompt_tokens"]
            print(f"tokenizador: secuencia de ids exacta ({len(ids)} ids)")
        else:
            tok = post(args.port, "/tokenize", {"content": text})
            ids = tok.get("tokens") or []
            tokenizer_ok = ids == mine["prompt_tokens"]
        print(
            f"tokenizador: {len(ids)} ids de llama.cpp vs {len(mine['prompt_tokens'])} de Cabrita"
            f" → {'idénticos' if tokenizer_ok else 'DIFIEREN'}"
        )
        if not tokenizer_ok:
            n = min(len(ids), len(mine["prompt_tokens"]))
            for i in range(n):
                if ids[i] != mine["prompt_tokens"][i]:
                    print(f"  primera diferencia en {i}: {ids[i]} vs {mine['prompt_tokens'][i]}")
                    break

        for pos in mine["positions"]:
            p = pos["position"]
            target = pos.get("target")
            if seq_ids is not None:
                prefix = ids[: p + 1] if target is not None else ids
            elif target is None:
                # La última posición del prompt no tiene maestro: se compara
                # el argmax de llama.cpp con el de Cabrita de todos modos.
                prefix = text
            else:
                prefix = post(args.port, "/detokenize", {"tokens": ids[: p + 1]})["content"]
            ref = llama_top(args.port, prefix, args.top_k)
            ref_ids = [t["id"] for t in ref]
            ref_lp = {t["id"]: t["logprob"] for t in ref}
            got_ids = [t["id"] for t in pos["top"]]
            got_lp = {t["id"]: t["logprob"] for t in pos["top"]}
            top1 = bool(got_ids) and got_ids[0] == ref_ids[0]
            overlap = len(set(got_ids) & set(ref_ids))
            delta = abs(got_lp.get(ref_ids[0], -99.0) - ref_lp[ref_ids[0]])
            rank_ok = None
            if target is not None:
                rank_ok = (ref_ids.index(target) if target in ref_ids else -1) == (
                    got_ids.index(target) if target in got_ids else -1
                )
            results.append(
                {
                    "position": p,
                    "target": target,
                    "llama_top1": ref_ids[0],
                    "cabrita_top1": got_ids[0] if got_ids else None,
                    "llama_token": ref[0]["token"],
                    "top1_match": top1,
                    "top5_overlap": overlap,
                    "delta_logprob": delta,
                    "same_rank_target": rank_ok,
                }
            )
            mark = "ok" if top1 else "DIF"
            print(
                f"pos {p:>4} {mark}: llama {ref_ids[0]:>6} {ref[0]['token']!r:>14} "
                f"cabrita {got_ids[0]:>6} {pos['top'][0]['token']!r:>14} "
                f"top5 {overlap}/{args.top_k} Δlp {delta:.4f}"
            )
    finally:
        server.send_signal(signal.SIGTERM)
        try:
            server.wait(timeout=30)
        except subprocess.TimeoutExpired:
            server.kill()
        log.close()

    if not results:
        print("error: sin resultados", file=sys.stderr)
        return 2
    top1_rate = sum(r["top1_match"] for r in results) / len(results)
    mean_overlap = sum(r["top5_overlap"] for r in results) / len(results)
    deltas = sorted(r["delta_logprob"] for r in results)
    mean_delta = sum(deltas) / len(deltas)
    p95 = deltas[min(len(deltas) - 1, int(0.95 * len(deltas)))]
    ranks = [r for r in results if r["same_rank_target"] is not None]
    rank_rate = sum(r["same_rank_target"] for r in ranks) / len(ranks) if ranks else 1.0

    summary = {
        "positions": len(results),
        "top1_rate": top1_rate,
        "top5_overlap_mean": mean_overlap,
        "delta_logprob_mean": mean_delta,
        "delta_logprob_p95": p95,
        "target_rank_rate": rank_rate,
        "tokenizer_identical": tokenizer_ok,
    }
    print()
    print(
        f"resumen: top-1 {top1_rate * 100:.1f}% · top-{args.top_k} {mean_overlap:.2f} · "
        f"Δlogprob medio {mean_delta:.4f} (p95 {p95:.4f}) · "
        f"rango del target {rank_rate * 100:.1f}%"
    )
    if args.json:
        print(json.dumps(summary, indent=2))

    ok = (
        tokenizer_ok
        and top1_rate >= 0.90
        and mean_delta <= 0.25
        and p95 <= 0.75
        and rank_rate >= 0.85
    )
    print("paridad:", "OK" if ok else "FUERA DE UMBRAL")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())

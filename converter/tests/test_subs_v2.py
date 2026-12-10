"""`.subs` v2: mapa de ejecución y compatibilidad con v1."""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import struct
import subprocess
import tempfile
import unittest

from ukj_convert.container import (
    iter_range,
    open_subs,
    open_ukj,
    plan_subs_execution,
    plan_subs_payload,
)
from ukj_convert.convert import convert_gguf
from ukj_convert.format import PREAMBLE, SUBS_MAGIC, json_bytes
from ukj_convert.subs import extract_subs, subs_path_for, verify_subs

from .fixture import write_tiny_gguf


def rewrite_subs(path: str, header: dict) -> None:
    """Reescribe cabecera y trailer dejando el payload intacto (para tests)."""
    with open(path, "rb") as f:
        raw = f.read()
    _, version, _, _, payload_len, payload_sha = PREAMBLE.unpack(raw[: PREAMBLE.size])
    old_header_len = struct.unpack("<Q", raw[8:16])[0]
    payload_start = PREAMBLE.size + old_header_len
    payload = raw[payload_start : payload_start + payload_len]
    header_bytes = json_bytes(header)
    preamble = PREAMBLE.pack(
        SUBS_MAGIC,
        int(header["version"]),
        len(header_bytes),
        hashlib.sha256(header_bytes).digest(),
        payload_len,
        payload_sha,
    )
    body = preamble + header_bytes + payload
    with open(path, "wb") as f:
        f.write(body + hashlib.sha256(body).digest())


class SubsV2Base(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.mkdtemp(prefix="ukj-subs-v2-")
        self.gguf = write_tiny_gguf(os.path.join(self.tmp, "tiny.gguf"))
        self.subs_dir = os.path.join(self.tmp, "cabrita")
        self.ukj_path = os.path.join(self.tmp, "tiny-p3_p.ukj")
        result = convert_gguf(
            self.gguf,
            self.ukj_path,
            density="p3_p",
            subs_dir=self.subs_dir,
            force=True,
        )
        self.subs_path = result["subs"]
        self.model_id = open_ukj(self.ukj_path).header["model"]["id"]

    def tearDown(self) -> None:
        shutil.rmtree(self.tmp, ignore_errors=True)


class TestSubsV2Format(SubsV2Base):
    def test_header_is_execution_map(self) -> None:
        subs = open_subs(self.subs_path, verify_payload=True)
        h = subs.header
        self.assertEqual(h["version"], 2)
        self.assertEqual(h["execution"]["version"], 1)
        self.assertEqual(h["execution"]["payload"], "denso")
        self.assertIn("ukj_header", h)
        self.assertEqual(len(h["ukj_header"]["tensors"]), 3)
        entries = h["entries"]
        self.assertEqual(h["execution"]["entries"], len(entries))
        for field in ("role", "affinity", "load_order", "row_start", "row_count"):
            self.assertIn(field, entries[0])
        orders = sorted(int(e["load_order"]) for e in entries)
        self.assertEqual(orders, list(range(len(entries))))
        cursor = 0
        for e in entries:
            self.assertEqual(e["offset"], cursor)
            cursor += e["nbytes"]
        self.assertEqual(cursor, subs.payload_len)

    def test_v2_verifies(self) -> None:
        check = verify_subs(self.ukj_path, subs_dir=self.subs_dir)
        self.assertTrue(check["ok"], check)
        self.assertEqual(check["entries"], 8)

    def test_bad_load_order_is_rejected(self) -> None:
        subs = open_subs(self.subs_path, verify_payload=False)
        h = json.loads(json.dumps(subs.header))
        h["entries"][1]["load_order"] = h["entries"][0]["load_order"]
        rewrite_subs(self.subs_path, h)
        check = verify_subs(self.ukj_path, subs_dir=self.subs_dir)
        self.assertFalse(check["ok"])
        self.assertIn("orden de carga", check["message"])

    def test_bad_role_is_rejected(self) -> None:
        subs = open_subs(self.subs_path, verify_payload=False)
        h = json.loads(json.dumps(subs.header))
        h["entries"][0]["role"] = "output"
        rewrite_subs(self.subs_path, h)
        check = verify_subs(self.ukj_path, subs_dir=self.subs_dir)
        self.assertFalse(check["ok"])
        self.assertIn("rol incoherente", check["message"])

    def test_legacy_v1_is_still_readable(self) -> None:
        """Un .subs v1 con offsets alineados sigue abriéndose y validando."""
        ukj = open_ukj(self.ukj_path, verify_payload=True)
        entries, payload_len = plan_subs_payload(ukj.header)
        with open(ukj.path, "rb") as src:
            for e in entries:
                h = hashlib.sha256()
                for b in iter_range(src, ukj.payload_offset + e["byte_offset"], e["nbytes"]):
                    h.update(b)
                e["sha256"] = h.hexdigest()
        header = {
            "format": "SUBS",
            "version": 1,
            "created_at": "2026-01-01T00:00:00+00:00",
            "model_id": self.model_id,
            "source": {
                "file": os.path.basename(ukj.path),
                "size": ukj.file_size,
                "header_sha256": ukj.header_sha256,
                "payload_sha256": ukj.payload_sha256,
                "payload_len": ukj.payload_len,
            },
            "entries": [
                {k: e[k] for k in ("tensor", "index", "offset", "nbytes", "sha256")}
                for e in entries
            ],
        }
        header_bytes = json_bytes(header)
        tmp = self.subs_path + ".v1"
        with open(ukj.path, "rb") as src, open(tmp, "wb") as out:
            out.write(
                PREAMBLE.pack(
                    SUBS_MAGIC,
                    1,
                    len(header_bytes),
                    hashlib.sha256(header_bytes).digest(),
                    payload_len,
                    b"\0" * 32,
                )
            )
            out.write(header_bytes)
            cursor = 0
            h_payload = hashlib.sha256()
            for e in entries:
                pad = e["offset"] - cursor
                if pad:
                    out.write(b"\0" * pad)
                    h_payload.update(b"\0" * pad)
                for b in iter_range(src, ukj.payload_offset + e["byte_offset"], e["nbytes"]):
                    out.write(b)
                    h_payload.update(b)
                cursor = e["offset"] + e["nbytes"]
        body_hash = hashlib.sha256()
        with open(tmp, "r+b") as f:
            f.flush()
            f.seek(0)
            body_hash.update(f.read(PREAMBLE.size + len(header_bytes) + payload_len))
            f.seek(PREAMBLE.size + len(header_bytes) + payload_len)
            f.write(body_hash.digest())
        # Rehacer el preámbulo con el checksum real del payload v1.
        with open(tmp, "r+b") as f:
            f.seek(0)
            f.write(
                PREAMBLE.pack(
                    SUBS_MAGIC,
                    1,
                    len(header_bytes),
                    hashlib.sha256(header_bytes).digest(),
                    payload_len,
                    h_payload.digest(),
                )
            )
        body_hash = hashlib.sha256()
        with open(tmp, "r+b") as f:
            f.seek(0)
            body_hash.update(f.read(PREAMBLE.size + len(header_bytes) + payload_len))
            f.seek(PREAMBLE.size + len(header_bytes) + payload_len)
            f.write(body_hash.digest())
            f.truncate()
        shutil.move(tmp, self.subs_path)
        legacy = open_subs(self.subs_path, verify_payload=True)
        self.assertEqual(legacy.header["version"], 1)
        check = verify_subs(self.ukj_path, subs_dir=self.subs_dir)
        self.assertTrue(check["ok"], check)

    def test_subs_path_is_stable(self) -> None:
        self.assertEqual(
            self.subs_path,
            subs_path_for(self.model_id, self.subs_dir),
        )


class TestSubsV2MapParity(unittest.TestCase):
    """El mapa de ejecución se valida y se genera igual en Rust y Python."""

    repo = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
    fixture = os.path.join(repo, "rust", "tests", "fixtures", "tiny-olmoe-continue.ukj")
    golden = os.path.join(repo, "rust", "tests", "fixtures", "tiny-execution-map.json")

    def setUp(self) -> None:
        self.tmp = tempfile.mkdtemp(prefix="ukj-subs-parity-")
        self.ukj = self.fixture
        self.subs = os.path.join(self.tmp, "subs.subs")
        extract_subs(self.ukj, self.subs, force=True)

    def tearDown(self) -> None:
        shutil.rmtree(self.tmp, ignore_errors=True)

    def _mutate(self, fn) -> str:
        subs = open_subs(self.subs, verify_payload=True)
        header = subs.header
        fn(header)
        rewrite_subs(self.subs, header)
        return verify_subs(self.ukj, self.subs)["message"]

    def test_afinidad_tiene_que_casar_con_el_rol(self) -> None:
        # Hallazgo 1 de la auditoría: mover la afinidad de una copia y cuadrar
        # los recuentos del resumen pasaba como válido.
        def mover(h: dict) -> None:
            for e in h["entries"]:
                if e["role"] == "embedding":
                    e["affinity"] = "dense"
                    break
            counts = h["execution"]["affinities"]
            counts["embedding"] -= 1
            counts["dense"] = counts.get("dense", 0) + 1

        message = self._mutate(mover)
        self.assertIn("afinidad incoherente", message)
        self.assertFalse(verify_subs(self.ukj, self.subs)["ok"])

    def test_rol_tiene_que_coincidir_con_el_tensor(self) -> None:
        # Hallazgo 2 de la auditoría: Rust lo aceptaba, Python ya lo rechazaba.
        def cambiar(h: dict) -> None:
            for e in h["entries"]:
                if e["tensor"] == "token_embd.weight":
                    e["role"] = "output"
                    e["affinity"] = "output"
                    break
            roles = h["execution"]["roles"]
            roles["embedding"] -= 1
            roles["output"] = roles.get("output", 0) + 1
            affs = h["execution"]["affinities"]
            affs["embedding"] -= 1
            affs["output"] = affs.get("output", 0) + 1

        message = self._mutate(cambiar)
        self.assertIn("rol incoherente", message)

    def test_load_order_coincide_con_la_referencia_y_con_rust(self) -> None:
        # Hallazgo 3 de la auditoría: ambos lados generaban órdenes distintos.
        plan_entries, _, _ = plan_subs_execution(open_ukj(self.ukj).header)
        with open(self.golden, encoding="utf-8") as f:
            reference = json.load(f)
        self.assertEqual(reference["model"], "tiny-olmoe-p8_p")
        expected = {
            (e["tensor"], e["index"]): e["load_order"] for e in reference["entries"]
        }
        got = {(e["tensor"], e["index"]): e["load_order"] for e in plan_entries}
        self.assertEqual(got, expected, "load_order de Python distinto de la referencia")

        binary = next(
            (
                p
                for p in (
                    os.path.join(self.repo, "rust", "target", "debug", "cabrita"),
                    os.path.join(self.repo, "rust", "target", "release", "cabrita"),
                )
                if os.path.isfile(p)
            ),
            None,
        )
        if binary is None:
            self.skipTest("no hay binario de cabrita para comparar con Rust")
        out = os.path.join(self.tmp, "rust-subs")
        subprocess.run(
            [binary, "subs", "extract", self.ukj, "--subs-dir", out, "--force"],
            check=True,
            capture_output=True,
        )
        model_id = open_ukj(self.ukj).header["model"]["id"]
        rust_subs = open_subs(subs_path_for(model_id, out), verify_payload=True)
        rust_entries = rust_subs.header["entries"]
        self.assertEqual(len(rust_entries), len(plan_entries))
        by_key = {(e["tensor"], e["index"]): e for e in plan_entries}
        for e in rust_entries:
            py = by_key[(e["tensor"], e["index"])]
            self.assertEqual(e["role"], py["role"])
            self.assertEqual(e["affinity"], py["affinity"])
            self.assertEqual(e["offset"], py["offset"])
            self.assertEqual(e["nbytes"], py["nbytes"])
            self.assertEqual(
                e["load_order"],
                py["load_order"],
                f"load_order distinto en {e['tensor']} sub {e['index']}",
            )

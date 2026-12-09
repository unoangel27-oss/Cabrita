"""Densidad p_p por subárbol (F5.2)."""

from __future__ import annotations

import json
import os
import shutil
import sys
import tempfile
import unittest

from ukj_convert.container import open_ukj
from ukj_convert.convert import convert_gguf, split_ukj
from ukj_convert.format import (
    UkjError,
    parse_density_map,
    resolve_density_map,
    tensor_role,
    validate_header,
)

from .fixture import write_tiny_gguf

TOOLS = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if TOOLS not in sys.path:
    sys.path.insert(0, TOOLS)

from tools.resplit_density import resplit  # noqa: E402


class TestSubtreeDensity(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.mkdtemp(prefix="ukj-subtree-")
        self.gguf = write_tiny_gguf(
            os.path.join(self.tmp, "tiny.gguf"), with_arch=True
        )

    def tearDown(self) -> None:
        shutil.rmtree(self.tmp, ignore_errors=True)

    def convert(self, name: str, density_map: str | None = None):
        out = os.path.join(self.tmp, name)
        result = convert_gguf(
            self.gguf,
            out,
            density="p1_p",
            write_subs=False,
            density_map=density_map,
            force=True,
        )
        return result, open_ukj(out)

    def test_roles(self) -> None:
        self.assertEqual(tensor_role("blk.0.ffn_gate_exps.weight"), "expert")
        self.assertEqual(tensor_role("blk.0.ffn_gate_exps.weight.c3"), "expert")
        self.assertEqual(tensor_role("blk.0.attn_q.weight"), "attention")
        self.assertEqual(tensor_role("token_embd.weight"), "embedding")
        self.assertEqual(tensor_role("blk.0.attn_norm.weight"), "norm")

    def test_map_parsing_and_precedence(self) -> None:
        parsed = parse_density_map("experts=p8_p,dense=p1_p")
        self.assertEqual(parsed, {"experts": "p8_p", "dense": "p1_p"})
        # Un rol exacto gana sobre el grupo `dense`.
        resolved = resolve_density_map(parse_density_map("attention=p2_p,dense=p1_p"))
        self.assertEqual(resolved["attention"], "attention")
        self.assertEqual(resolved["embedding"], "dense")
        with self.assertRaises(UkjError):
            parse_density_map("experto=p8_p")
        with self.assertRaises(UkjError):
            parse_density_map("attention=p0_p")

    def test_map_changes_index_only(self) -> None:
        plain, ukj_plain = self.convert("plain.ukj")
        mapped, ukj_map = self.convert(
            "mapped.ukj", density_map="attention=p2_p,dense=p1_p"
        )
        # Mismo payload byte a byte: p_p no toca los pesos.
        self.assertEqual(
            ukj_plain.header["payload"]["sha256"],
            ukj_map.header["payload"]["sha256"],
        )
        self.assertEqual(
            ukj_plain.header["payload"]["length"],
            ukj_map.header["payload"]["length"],
        )
        self.assertNotIn("subtrees", ukj_plain.header["densities"])
        self.assertNotIn(
            "density_by_role", ukj_plain.header.get("architecture") or {}
        )

        densities = ukj_map.header["densities"]
        trees = {st["id"]: st for st in densities["subtrees"]}
        self.assertEqual(trees["attention"]["code"], "p2_p")
        self.assertEqual(trees["dense"]["code"], "p1_p")
        self.assertGreater(trees["dense"]["index_bytes"], 0)
        self.assertEqual(trees["attention"]["tensors"], 1)
        self.assertEqual(trees["attention"]["subs"], 2)

        attn = next(
            t for t in ukj_map.header["tensors"] if t["name"] == "blk.0.attn_q.weight"
        )
        self.assertEqual(attn["density"], "p2_p")
        self.assertEqual(len(attn["subs"]), 2)
        emb = next(
            t for t in ukj_map.header["tensors"] if t["name"] == "token_embd.weight"
        )
        self.assertEqual(emb["density"], "p1_p")

        roles = ukj_map.header["architecture"]["density_by_role"]
        self.assertEqual(roles["attention"], "p2_p")
        self.assertEqual(roles["embedding"], "p1_p")
        self.assertEqual(roles["norm"], "p1_p")

        # La cabecera crece solo por el índice, no por el payload.
        self.assertGreater(len(ukj_map.header_bytes), len(ukj_plain.header_bytes))

    def test_incoherent_subtree_is_rejected(self) -> None:
        _, ukj = self.convert("mapped.ukj", density_map="attention=p2_p,dense=p1_p")
        header = json.loads(json.dumps(ukj.header))
        header["densities"]["subtrees"][0]["code"] = "p1_p"
        with self.assertRaises(UkjError) as ctx:
            validate_header(header)
        self.assertIn("no coincide con la declarada", str(ctx.exception))

    def test_manifest_and_subtree_must_agree(self) -> None:
        _, ukj = self.convert("mapped.ukj", density_map="attention=p2_p,dense=p1_p")
        header = json.loads(json.dumps(ukj.header))
        header["architecture"]["density_by_role"]["attention"] = "p1_p"
        with self.assertRaises(UkjError) as ctx:
            validate_header(header)
        self.assertIn("el manifiesto declara attention=p1_p", str(ctx.exception))

    def test_subtree_without_coverage_is_rejected(self) -> None:
        _, ukj = self.convert("mapped.ukj", density_map="attention=p2_p,dense=p1_p")
        header = json.loads(json.dumps(ukj.header))
        header["densities"]["subtrees"].append(
            {"id": "sin-expertos", "code": "p1_p", "roles": ["expert"],
             "tensors": 0, "subs": 0, "index_bytes": 0}
        )
        with self.assertRaises(UkjError) as ctx:
            validate_header(header)
        self.assertIn("no cubre ningún tensor", str(ctx.exception))

    def test_index_bytes_must_match_measured(self) -> None:
        _, ukj = self.convert("mapped.ukj", density_map="attention=p2_p,dense=p1_p")
        header = json.loads(json.dumps(ukj.header))
        header["densities"]["subtrees"][0]["index_bytes"] += 1
        with self.assertRaises(UkjError) as ctx:
            validate_header(header)
        self.assertIn("bytes de índice", str(ctx.exception))

    def test_resplit_drops_subtree_declarations(self) -> None:
        result, ukj = self.convert(
            "mapped.ukj", density_map="attention=p2_p,dense=p1_p"
        )
        out = os.path.join(self.tmp, "resplit-p3.ukj")
        report = resplit(result["output"], "p3_p", out)
        self.assertEqual(report["payload_sha256"], ukj.payload_sha256)
        rewritten = open_ukj(out, verify_payload=True, verify_trailer=True)
        self.assertNotIn("subtrees", rewritten.header["densities"])
        self.assertNotIn(
            "density_by_role", rewritten.header.get("architecture") or {}
        )
        self.assertEqual(rewritten.header["densities"]["default"], "p3_p")

    def test_split_parts_drop_subtree_declarations(self) -> None:
        result, _ = self.convert(
            "mapped.ukj", density_map="attention=p2_p,dense=p1_p"
        )
        parts = split_ukj(
            result["output"], 2, os.path.join(self.tmp, "partes")
        )
        self.assertEqual(len(parts), 2)
        for part in parts:
            header = open_ukj(part, verify_payload=True).header
            self.assertNotIn("subtrees", header["densities"])
            self.assertNotIn(
                "density_by_role", header.get("architecture") or {}
            )


if __name__ == "__main__":
    unittest.main()

"""Manifiesto de arquitectura embebido (F5.1)."""

from __future__ import annotations

import unittest
from types import SimpleNamespace

from ukj_convert.convert import build_architecture_manifest


def _reader(metadata):
    return SimpleNamespace(metadata=metadata)


def _tensors():
    def t(name, dims, ty):
        return {"name": name, "dims": dims, "type": ty, "nbytes": 0}

    return [
        t("blk.0.attn_q.weight", (8, 8), "Q8_0"),
        t("blk.0.attn_k.weight", (8, 4), "Q8_0"),
        t("blk.0.attn_v.weight", (8, 4), "Q8_0"),
        t("blk.0.attn_output.weight", (8, 8), "Q8_0"),
        t("token_embd.weight", (8, 16), "Q8_0"),
        t("output.weight", (8, 16), "Q8_0"),
    ]


class TestArchitectureManifest(unittest.TestCase):
    def test_skips_when_metadata_is_missing(self):
        self.assertIsNone(build_architecture_manifest(_reader({}), _tensors()))
        partial = {"general.architecture": "tiny", "tiny.block_count": 1}
        self.assertIsNone(build_architecture_manifest(_reader(partial), _tensors()))

    def test_computes_active_bytes_and_roles(self):
        md = {
            "general.architecture": "toi",
            "toi.block_count": 1,
            "toi.embedding_length": 8,
            "toi.attention.head_count": 2,
            "toi.attention.head_count_kv": 1,
            "toi.attention.key_length": 4,
            "toi.context_length": 128,
            "toi.feed_forward_length": 8,
        }
        m = build_architecture_manifest(_reader(md), _tensors())
        assert m is not None
        self.assertEqual(m["kind"], "dense")
        self.assertEqual(m["layers"], 1)
        self.assertEqual(m["hidden"], 8)
        self.assertEqual(m["vocab"], 16)
        self.assertEqual(m["quant_by_role"], {"output": "Q8_0", "embedding": "Q8_0"})
        layer = m["layer"][0]
        self.assertEqual(layer["attention"], "full")
        self.assertEqual(layer["quant"]["attn_q"], "Q8_0")
        # q(64)+k(32)+v(32)+o(64) elementos Q8_0 = 68+34+34+68
        # router 8 f32 = 32; normas 2*8*4 = 64; output 128 = 136; embedding 8 = 34
        self.assertEqual(m["active_bytes_per_token"], 204 + 32 + 64 + 136 + 34)

    def test_gpt_oss_alternates_sliding_window(self):
        md = {
            "general.architecture": "gpt-oss",
            "gpt-oss.block_count": 2,
            "gpt-oss.embedding_length": 8,
            "gpt-oss.attention.head_count": 2,
            "gpt-oss.attention.head_count_kv": 1,
            "gpt-oss.attention.key_length": 4,
            "gpt-oss.attention.sliding_window": 4,
            "gpt-oss.feed_forward_length": 8,
            "gpt-oss.expert_count": 2,
            "gpt-oss.expert_used_count": 1,
            "gpt-oss.expert_feed_forward_length": 8,
        }
        tensors = _tensors() + [
            {"name": "blk.0.ffn_gate_exps.weight", "dims": (8, 8, 2), "type": "MXFP4"},
            {"name": "blk.0.ffn_gate_inp.weight", "dims": (8, 2), "type": "F32"},
            {"name": "blk.1.ffn_gate_exps.weight", "dims": (8, 8, 2), "type": "MXFP4"},
            {"name": "blk.1.ffn_gate_inp.weight", "dims": (8, 2), "type": "F32"},
        ]
        m = build_architecture_manifest(_reader(md), tensors)
        assert m is not None
        self.assertEqual(m["kind"], "moe")
        self.assertEqual(m["layer"][0]["attention"], "sliding")
        self.assertEqual(m["layer"][0]["window"], 4)
        self.assertEqual(m["layer"][1]["attention"], "full")
        self.assertGreater(m["active_bytes_per_token"], 0)


if __name__ == "__main__":
    unittest.main()

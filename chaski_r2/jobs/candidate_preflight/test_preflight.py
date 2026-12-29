"""Synthetic CPU-only tests. Run remotely; no model or real candidate is needed."""
import hashlib
import json
import os
from pathlib import Path
import struct
import tempfile
import unittest
from unittest.mock import patch

import preflight as p

GUARD_PATH = os.environ.get("FORGE_GUARD", str(Path(__file__).resolve().parents[3] / "chaski" / "adapter_guard.py"))


def encode_header(header, payload):
    body = json.dumps(header, separators=(",", ":")).encode()
    return struct.pack("<Q", len(body)) + body + payload


def fixture():
    header = {}
    offset = 0
    for layer in range(24):
        for module in ("q_proj", "k_proj", "v_proj", "o_proj"):
            stem = f"base_model.model.model.language_model.layers.{layer}.self_attn.{module}"
            for part, shape in (("A", [2, 3]), ("B", [4, 2])):
                size = shape[0] * shape[1] * 4
                header[f"{stem}.lora_{part}.weight"] = {
                    "dtype": "F32", "shape": shape, "data_offsets": [offset, offset + size]}
                offset += size
    adapter = {"base_model_name_or_path": p.BASE_MODEL, "peft_type": "LORA",
               "task_type": "CAUSAL_LM", "r": 2}
    base = {"architectures": ["Qwen3_5ForConditionalGeneration"], "model_type": "qwen3_5",
            "text_config": {"model_type": "qwen3_5_text", "num_hidden_layers": 24},
            "vision_config": {}}
    return header, b"\0" * offset, adapter, base


class StaticPreflightTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        root = Path(self.tmp.name)
        self.weights = root / "w"
        self.config = root / "a.json"
        self.base = root / "b.json"
        self.header, self.payload, self.adapter, self.base_config = fixture()
        self.write_files()

    def write_files(self):
        self.weights.write_bytes(encode_header(self.header, self.payload))
        self.config.write_text(json.dumps(self.adapter), encoding="utf-8")
        self.base.write_text(json.dumps(self.base_config), encoding="utf-8")

    def execute(self):
        wh = hashlib.sha256(self.weights.read_bytes()).hexdigest()
        ch = hashlib.sha256(self.config.read_bytes()).hexdigest()
        with patch.object(p, "WEIGHTS_SHA256", wh), patch.object(p, "CONFIG_SHA256", ch):
            return p.run(str(self.weights), str(self.config), str(self.base), GUARD_PATH, p.LOADER)

    def test_valid_synthetic_candidate_is_static_only(self):
        r = self.execute()
        self.assertEqual((r["checkpoint_tensors"], r["complete_ab_pairs"]), (192, 96))
        self.assertEqual(r["base_target_compatibility"], "NOT_CHECKED")
        self.assertEqual(r["dynamic_attachment"], "NOT_CHECKED")
        self.assertFalse(r["production_ready"])
        self.assertFalse(r["original_bake_recovered"])

    def test_base_target_shapes_and_pinned_checkpoint(self):
        base_header = {}
        offset = 0
        for name in self.header:
            if name.endswith(".lora_A.weight"):
                target = name[len("base_model.model."):-len(".lora_A.weight")] + ".weight"
                base_header[target] = {"dtype": "F32", "shape": [4, 3],
                                       "data_offsets": [offset, offset + 48]}
                offset += 48
        self.assertEqual(p.validate_base_targets(self.header, list(self.header), base_header), 96)
        target = next(iter(base_header))
        base_header[target]["shape"] = [3, 4]
        with self.assertRaises(p.Reject):
            p.validate_base_targets(self.header, list(self.header), base_header)
        base_header[target]["shape"] = [4, 3]
        missing = base_header.pop(target)
        with self.assertRaises(p.Reject):
            p.validate_base_targets(self.header, list(self.header), base_header)
        base_header[target] = missing
        base_weights = Path(self.tmp.name) / "base.safetensors"
        base_weights.write_bytes(encode_header(base_header, b"\0" * offset))
        wh = hashlib.sha256(self.weights.read_bytes()).hexdigest()
        ch = hashlib.sha256(self.config.read_bytes()).hexdigest()
        bh = hashlib.sha256(base_weights.read_bytes()).hexdigest()
        with patch.object(p, "WEIGHTS_SHA256", wh), patch.object(p, "CONFIG_SHA256", ch):
            with self.assertRaises(p.Reject):
                p.run(str(self.weights), str(self.config), str(self.base), GUARD_PATH, p.LOADER, str(base_weights))
            with patch.object(p, "BASE_WEIGHTS_SHA256", bh):
                result = p.run(str(self.weights), str(self.config), str(self.base), GUARD_PATH, p.LOADER, str(base_weights))
                self.assertEqual(result["base_target_compatibility"], "MATCH_96_PAIRS")
                self.assertEqual(result["dynamic_attachment"], "NOT_CHECKED")

    def test_real_pins_reject_synthetic_files(self):
        with self.assertRaises(p.Reject):
            p.run(str(self.weights), str(self.config), str(self.base), GUARD_PATH, p.LOADER)

    def test_each_candidate_hash_is_required(self):
        wh = hashlib.sha256(self.weights.read_bytes()).hexdigest()
        ch = hashlib.sha256(self.config.read_bytes()).hexdigest()
        for weights_sha, config_sha in (("0" * 64, ch), (wh, "0" * 64)):
            with self.subTest(weights_sha=weights_sha, config_sha=config_sha):
                with patch.object(p, "WEIGHTS_SHA256", weights_sha), patch.object(p, "CONFIG_SHA256", config_sha):
                    with self.assertRaises(p.Reject):
                        p.run(str(self.weights), str(self.config), str(self.base), GUARD_PATH, p.LOADER)

    def test_config_and_loader_mismatch_fail(self):
        for action in (lambda: self.base_config.update(model_type="qwen3_5_text"),
                       lambda: self.base_config.update(architectures=["Qwen3_5ForCausalLM"]),
                       lambda: self.base_config.pop("vision_config"),
                       lambda: self.adapter.update(base_model_name_or_path="other/base"),
                       lambda: self.adapter.update(r=True)):
            with self.subTest(action=action):
                self.header, self.payload, self.adapter, self.base_config = fixture()
                action()
                self.write_files()
                with self.assertRaises(p.Reject):
                    self.execute()
        self.header, self.payload, self.adapter, self.base_config = fixture()
        self.write_files()
        with patch.object(p, "CONFIG_SHA256", hashlib.sha256(self.config.read_bytes()).hexdigest()):
            with self.assertRaises(p.Reject):
                p.run(str(self.weights), str(self.config), str(self.base), GUARD_PATH, "AutoModelForCausalLM")

    def test_missing_or_bad_pairs_fail(self):
        cases = ("missing", "wrong_rank", "wrong_layout", "wrong_dtype")
        for case in cases:
            with self.subTest(case=case):
                self.header, self.payload, self.adapter, self.base_config = fixture()
                key = next(iter(self.header))
                if case == "missing":
                    del self.header[key]
                elif case == "wrong_rank":
                    self.header[key]["shape"] = [3, 2]  # same bytes, wrong rank
                elif case == "wrong_layout":
                    self.header[key.replace(".language_model", "")] = self.header.pop(key)
                else:
                    self.header[key]["dtype"] = "I32"
                self.write_files()
                with self.assertRaises(p.Reject):
                    self.execute()

    def test_malformed_headers_and_payload_fail(self):
        for data in (b"", b"abc", struct.pack("<Q", 2**64-1),
                     struct.pack("<Q", 10) + b"{}", b"\x02\0\0\0\0\0\0\0{}x",
                     struct.pack("<Q", 13) + b'{"x":1,"x":2}'):
            with self.subTest(data=data):
                self.weights.write_bytes(data)
                with self.assertRaises(p.Reject):
                    self.execute()
        self.write_files()
        self.weights.write_bytes(self.weights.read_bytes()[:-1])
        with self.assertRaises(p.Reject):
            self.execute()

    def test_file_and_ancestor_symlinks_fail(self):
        link = Path(self.tmp.name) / "link"
        link.symlink_to(self.weights)
        with self.assertRaises(OSError):
            p.open_nofollow(str(link))
        directory = Path(self.tmp.name) / "directory-link"
        directory.symlink_to(self.tmp.name, target_is_directory=True)
        with self.assertRaises(OSError):
            p.open_nofollow(str(directory / "w"))

    def test_path_replacement_is_rejected(self):
        alternate = Path(self.tmp.name) / "alternate"
        alternate.write_bytes(self.weights.read_bytes())
        with self.assertRaises(p.Reject):
            with p.checked_file(str(self.weights)):
                os.replace(alternate, self.weights)

    def test_in_place_mutation_is_rejected(self):
        with self.assertRaises(p.Reject):
            with p.checked_file(str(self.weights)):
                with self.weights.open("ab") as f:
                    f.write(b"x")

    def test_same_size_mutation_is_rejected(self):
        original = self.weights.read_bytes()
        changed = bytes([original[0] ^ 1]) + original[1:]
        with self.assertRaises(p.Reject):
            with p.checked_file(str(self.weights)):
                self.weights.write_bytes(changed)

    def test_guard_digest_mismatch_rejected(self):
        bad = Path(self.tmp.name) / "guard.py"
        bad.write_text("raise RuntimeError('should never execute')", encoding="utf-8")
        with p.checked_file(str(bad)) as f, self.assertRaises(p.Reject):
            p.load_guard(f)

    def test_duplicate_config_key_fails(self):
        self.config.write_text('{"r":2,"r":2}', encoding="utf-8")
        with self.assertRaises(p.Reject):
            self.execute()

    def test_fifo_rejected_without_blocking(self):
        fifo = Path(self.tmp.name) / "fifo"
        os.mkfifo(fifo)
        with self.assertRaises(p.Reject):
            p.open_nofollow(str(fifo))


if __name__ == "__main__":
    unittest.main(verbosity=2)


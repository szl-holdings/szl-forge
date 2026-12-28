import contextlib
import importlib.util
import io
import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

TOOL_PATH = Path(__file__).resolve().parents[1] / "tools" / "verify_a11oy_mini_r2_gguf_pair.py"
SPEC = importlib.util.spec_from_file_location("verify_a11oy_mini_r2_gguf_pair", TOOL_PATH)
TOOL = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(TOOL)
U_MODEL, U_PROJ = TOOL.UNSLOTH
C_MODEL, C_PROJ = TOOL.CANONICAL


class VerifyPairTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.model = self.root / "chaski_r2" / "a11oy_mini_r2"
        self.model.mkdir(parents=True)
        self.gguf = Path(str(self.model) + "_gguf")
        self.gguf.mkdir()

    def tearDown(self):
        self.temp.cleanup()

    def put(self, name, data=b"tiny fake GGUF contents"):
        path = self.gguf / name
        path.write_bytes(data)
        return path

    def symlink(self, source, target, target_is_directory=False):
        if not hasattr(os, "symlink"):
            self.skipTest("symlinks unavailable")
        try:
            source.symlink_to(target, target_is_directory=target_is_directory)
        except (OSError, NotImplementedError):
            self.skipTest("symlinks unavailable")

    def assert_hold(self, result, reason=None):
        self.assertEqual(result["state"], "HOLD")
        if reason:
            self.assertEqual(result["reason"], reason)
        if "observed_filenames" in result:
            self.assertEqual(result["observed_filenames"], sorted(result["observed_filenames"]))
            self.assertLessEqual(len(result["observed_filenames"]), TOOL.MAX_ENTRIES)
        self.assertFalse(result["production_approved"])
        self.assertFalse(result["publication_eligible"])
        self.assertEqual(result["external_effect"], "NONE")

    def assert_success(self, result, kind):
        self.assertEqual(result["state"], "STRUCTURAL_ONLY")
        self.assertEqual(result["pair_kind"], kind)
        self.assertEqual(result["filenames"], sorted(result["filenames"]))
        self.assertEqual(result["observed_filenames"], sorted(result["observed_filenames"]))
        self.assertLessEqual(len(result["observed_filenames"]), TOOL.MAX_ENTRIES)
        self.assertFalse(result["production_approved"])
        self.assertFalse(result["publication_eligible"])
        self.assertEqual(result["semantic_evaluation"], "UNAVAILABLE")
        self.assertEqual(result["external_effect"], "NONE")

    def test_valid_unsloth_and_metadata_allowed(self):
        self.put(U_MODEL)
        self.put(U_PROJ)
        self.put("README.txt", b"unrelated metadata")
        result = TOOL.verify(self.model, self.gguf)
        self.assert_success(result, "UNSLOTH")
        self.assertEqual([f["size"] for f in result["files"]], [23, 23])

    def test_valid_canonical(self):
        self.put(C_MODEL)
        self.put(C_PROJ)
        self.assert_success(TOOL.verify(self.model, self.gguf), "CANONICAL")

    def test_sibling_dir_inference(self):
        self.put(U_MODEL)
        self.put(U_PROJ)
        result = TOOL.verify(str(self.model))
        self.assert_success(result, "UNSLOTH")
        self.assertTrue(all(str(self.gguf) in f["path"] for f in result["files"]))

    def test_missing_projector(self):
        self.put(U_MODEL)
        self.assert_hold(TOOL.verify(self.model, self.gguf), "MISSING_PROJECTOR")

    def test_mixed_families(self):
        self.put(U_MODEL)
        self.put(C_PROJ)
        self.assert_hold(TOOL.verify(self.model, self.gguf), "AMBIGUOUS_BOTH_FAMILIES")

    def test_projector_only(self):
        self.put(U_PROJ)
        self.assert_hold(TOOL.verify(self.model, self.gguf), "PROJECTOR_ONLY")

    def test_empty_file(self):
        self.put(U_MODEL)
        self.put(U_PROJ, b"")
        self.assert_hold(TOOL.verify(self.model, self.gguf), "EMPTY_FILE")

    def test_symlink_rejected(self):
        target = self.put(U_MODEL)
        self.symlink(self.gguf / U_PROJ, target)
        self.assert_hold(TOOL.verify(self.model, self.gguf), "SYMLINK_ENTRY")

    def test_ambiguous_both_families(self):
        for name in TOOL.UNSLOTH + TOOL.CANONICAL:
            self.put(name)
        self.assert_hold(TOOL.verify(self.model, self.gguf), "AMBIGUOUS_BOTH_FAMILIES")

    def test_unknown_extra_gguf_rejected(self):
        self.put(U_MODEL)
        self.put(U_PROJ)
        self.put("extra.gguf")
        self.assert_hold(TOOL.verify(self.model, self.gguf), "UNKNOWN_GGUF")

    def test_invalid_directory(self):
        self.assert_hold(TOOL.verify(self.model, self.root / "absent"), "INVALID_DIRECTORY")

    def test_no_write_and_nonpromotion_flags(self):
        paths = [self.put(U_MODEL), self.put(U_PROJ)]
        before = {p: (p.read_bytes(), p.stat().st_mtime_ns) for p in paths}
        result = TOOL.verify(self.model, self.gguf)
        self.assert_success(result, "UNSLOTH")
        self.assertEqual(before, {p: (p.read_bytes(), p.stat().st_mtime_ns) for p in paths})
        self.assertEqual({p.name for p in self.gguf.iterdir()}, {U_MODEL, U_PROJ})

    def test_cli_output_and_exit_status(self):
        self.put(C_MODEL)
        self.put(C_PROJ)
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            status = TOOL.main(["--model-dir", str(self.model), "--gguf-dir", str(self.gguf)])
        self.assertEqual(status, 0)
        self.assertEqual(json.loads(out.getvalue())["state"], "STRUCTURAL_ONLY")
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            status = TOOL.main(["--model-dir", str(self.model), "--gguf-dir", str(self.root / "bad")])
        self.assertEqual(status, 2)
        self.assertEqual(json.loads(out.getvalue())["state"], "HOLD")

    def test_missing_model_directory(self):
        missing = self.root / "missing_model"
        self.assert_hold(TOOL.verify(missing, self.gguf), "INVALID_MODEL_DIRECTORY")

    def test_symlink_model_directory_rejected(self):
        linked = self.root / "linked_model"
        self.symlink(linked, self.model, target_is_directory=True)
        self.assert_hold(TOOL.verify(linked, self.gguf), "INVALID_MODEL_DIRECTORY")

    def test_symlink_gguf_directory_rejected(self):
        target = self.root / "actual_gguf"
        target.mkdir()
        linked = self.root / "linked_gguf"
        self.symlink(linked, target, target_is_directory=True)
        self.assert_hold(TOOL.verify(self.model, linked), "INVALID_DIRECTORY")

    def test_metadata_symlink_rejected(self):
        self.put(U_MODEL)
        self.put(U_PROJ)
        target = self.put("metadata-target.txt", b"metadata")
        self.symlink(self.gguf / "README.txt", target)
        result = TOOL.verify(self.model, self.gguf)
        self.assert_hold(result, "SYMLINK_ENTRY")
        self.assertIn("README.txt", result["observed_filenames"])

    def test_unknown_uppercase_gguf_rejected(self):
        self.put(U_MODEL)
        self.put(U_PROJ)
        self.put("extra.GGUF")
        result = TOOL.verify(self.model, self.gguf)
        self.assert_hold(result, "UNKNOWN_GGUF")
        self.assertIn("extra.GGUF", result["observed_filenames"])

    def test_accepted_filenames_remain_exact_case(self):
        self.put(U_MODEL.replace('.gguf', '.GGUF'))
        self.put(U_PROJ)
        out = TOOL.verify(self.model, self.gguf)
        self.assert_hold(out, "UNKNOWN_GGUF")
        self.assertFalse(out["production_approved"])
        self.assertTrue(self.model.is_dir())
        self.assertTrue(self.gguf.is_dir())

    def test_unrelated_complete_pair_dir_is_out_of_scope(self):
        stray = self.root / "stray_gguf"
        stray.mkdir()
        for name in ("a11oy-mini-r2-Q4_K_M.gguf", "a11oy-mini-r2-BF16-mmproj.gguf"):
            (stray / name).write_bytes(b'tiny fake GGUF contents')
        result = TOOL.verify(self.model, str(stray))
        self.assert_hold(result, "OUTPUT_DIR_OUT_OF_SCOPE")

    @unittest.skipUnless(hasattr(os, "mkfifo") and os.name == "posix", "POSIX mkfifo required")
    def test_fifo_gguf_entry_is_not_regular(self):
        os.mkfifo(str(self.gguf / "a11oy-mini-r2-Q4_K_M.gguf"))
        self.put("a11oy-mini-r2-BF16-mmproj.gguf")
        result = TOOL.verify(self.model)
        self.assert_hold(result, "NOT_REGULAR_FILE")

    def test_explicit_exact_sibling_is_accepted(self):
        self.put("a11oy-mini-r2-Q4_K_M.gguf")
        self.put("a11oy-mini-r2-BF16-mmproj.gguf")
        result = TOOL.verify(self.model, str(self.gguf))
        self.assert_success(result, "CANONICAL")

    def test_committed_gguf_receipt_names_match_canonical_contract(self):
        # Historical receipt is an identity/source record, not model qualification.
        receipt_path = Path(__file__).resolve().parents[1] / (
            "chaski_r2/a11oy_mini_r2_gguf/gguf_receipt.json"
        )
        receipt = json.loads(receipt_path.read_text(encoding="utf-8-sig"))
        self.assertEqual(receipt["schema"], "szl.a11oy-mini-gguf/v2")
        gguf_names = {
            row["file"]
            for row in receipt["gguf_files"]
            if row["file"].lower().endswith(".gguf")
            and row["file"] != TOOL.AUXILIARY_MODEFILE
        }
        self.assertEqual(gguf_names, set(TOOL.CANONICAL))
        auxiliaries = [
            row for row in receipt["gguf_files"]
            if row["file"] == TOOL.AUXILIARY_MODEFILE
        ]
        self.assertEqual(len(auxiliaries), 1)
        self.assertEqual(auxiliaries[0]["bytes"], 142)
        self.assertIn("publication_eligible=false", receipt["claim_boundary"])

    def test_canonical_pair_with_auxiliary_modelfile_succeeds_separately(self):
        self.put(TOOL.CANONICAL[0], b"model")
        self.put(TOOL.CANONICAL[1], b"projector")
        self.put(TOOL.AUXILIARY_MODEFILE, b"FROM ./model\n")
        result = TOOL.verify(self.model, self.gguf)
        self.assert_success(result, "CANONICAL")
        self.assertEqual([entry["filename"] for entry in result["files"]], sorted(TOOL.CANONICAL))
        self.assertEqual(result["auxiliary_files"], [{"filename": TOOL.AUXILIARY_MODEFILE, "size": 13}])
        self.assertNotIn(TOOL.AUXILIARY_MODEFILE, result["filenames"])

    def test_raw_pair_with_auxiliary_modelfile_holds(self):
        self.put(TOOL.UNSLOTH[0], b"model")
        self.put(TOOL.UNSLOTH[1], b"projector")
        self.put(TOOL.AUXILIARY_MODEFILE, b"auxiliary")
        self.assert_hold(TOOL.verify(self.model, self.gguf), "AUXILIARY_NOT_CANONICAL")

    def test_empty_or_oversized_auxiliary_modelfile_holds(self):
        for data in (b"", b"x" * 4097):
            with self.subTest(size=len(data)):
                self.put(TOOL.CANONICAL[0], b"model")
                self.put(TOOL.CANONICAL[1], b"projector")
                self.put(TOOL.AUXILIARY_MODEFILE, data)
                self.assert_hold(TOOL.verify(self.model, self.gguf), "AUXILIARY_SIZE_UNSUPPORTED")

    def test_partial_enumeration_does_not_qualify_complete_pair(self):
        self.put(U_MODEL)
        self.put(U_PROJ)
        self.put("unexpected.gguf")
        before = {p.name: (p.read_bytes(), p.stat().st_mtime_ns)
                  for p in self.gguf.iterdir()}
        calls = []

        def interrupted(directory):
            calls.append(directory)
            yield directory / U_MODEL
            yield directory / U_PROJ
            raise PermissionError("synthetic incomplete listing")

        with patch.object(Path, "iterdir", interrupted):
            result = TOOL.verify(self.model, self.gguf)
        self.assertEqual(calls, [self.gguf])
        self.assert_hold(result, "INVALID_DIRECTORY")
        after = {p.name: (p.read_bytes(), p.stat().st_mtime_ns)
                 for p in self.gguf.iterdir()}
        self.assertEqual(after, before)

    def test_more_than_256_entries_rejected(self):
        for index in range(TOOL.MAX_ENTRIES + 1):
            self.put(f"entry-{index:03d}.txt", b"x")
        result = TOOL.verify(self.model, self.gguf)
        self.assert_hold(result, "TOO_MANY_ENTRIES")
        self.assertEqual(len(result["observed_filenames"]), TOOL.MAX_ENTRIES)


if __name__ == "__main__":
    unittest.main()

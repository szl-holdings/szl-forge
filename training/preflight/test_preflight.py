"""Preflight unit tests using fake Hub clients - no network, no GPU, no writes."""
import hashlib
import io
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

sys.path.insert(0, os.path.dirname(__file__))
import preflight
from preflight import PreflightError, run_preflight

STUDENT = "a" * 40
DATASET = "c" * 40
TEACHER = "d" * 40
HEAD = "f" * 40
MISSING = "e" * 40


def _rows(count: int, prefix: str) -> str:
    lines = []
    for index in range(count):
        lines.append(json.dumps({
            "messages": [
                {"role": "system", "content": "sys"},
                {"role": "user", "content": f"{prefix}-{index}"},
                {"role": "assistant", "content": f"answer-{prefix}-{index}"},
            ]
        }))
    return "\n".join(lines) + "\n"


class FakeFile:
    def __init__(self, rfilename):
        self.rfilename = rfilename


def _tiny_adapter():
    header = {
        "b": {"shape": [1, 2], "dtype": "BF16", "data_offsets": [4, 8]},
        "a": {"shape": [1], "dtype": "F32", "data_offsets": [0, 4]},
    }
    raw = json.dumps(header).encode()
    raw += b" " * (-len(raw) % 8)
    return len(raw).to_bytes(8, "little") + raw + bytes(8)


def _weight(name, payload):
    file = FakeFile(name)
    if name == "adapter_model.safetensors":
        file.size = len(payload)
        file.lfs = SimpleNamespace(size=len(payload), sha256=hashlib.sha256(payload).hexdigest())
    return file


class FakeApi:
    """HEAD and a pinned commit are different objects.

    A read that omits ``revision`` returns the moved default branch. A read of
    an unknown commit raises. ``resolved_override`` makes a requested commit
    resolve to a different sha.
    """

    def __init__(self, files, resolved_id=None, shas=None, *, models=None, datasets=None):
        self.payload = _tiny_adapter()
        self.calls = []
        self._files = files
        self.weights = ["config.json", "model.safetensors"]
        self._resolved_id = resolved_id
        self.head = HEAD
        self.models = models or {"ExampleOrg/student": {STUDENT: STUDENT}}
        self.datasets = datasets or {
            "ExampleOrg/data": {DATASET: {"sha": DATASET, "files": ["data.jsonl"]}},
        }
        self._shas = shas or {}
        self.writes = []

    def list_repo_files(self, repo, repo_type="model", revision=None):
        self.calls.append(("list_repo_files", repo, revision))
        if "UNREADABLE" in repo:
            raise RuntimeError("404")
        return list(self._files)

    def repo_info(self, repo, repo_type="model", revision=None):
        self.calls.append(("repo_info", repo, revision))
        if "UNREADABLE" in repo:
            raise RuntimeError("404")
        return type("I", (), {"id": self._resolved_id or repo, "sha": self.head})()

    def model_info(self, mid, revision=None, **kwargs):
        self.requested_metadata = kwargs.get("files_metadata")
        self.calls.append(("model_info", mid, revision))
        if "UNREADABLE" in mid:
            raise RuntimeError("404")
        if revision is None:
            return type("I", (), {"sha": self.head, "id": mid})()
        if mid in self._shas:
            return type("I", (), {"sha": self._shas[mid], "id": mid})()
        found = self.models.get(mid, {})
        if revision not in found:
            raise RuntimeError(f"404 {mid}@{revision}")
        return type("I", (), {
            "sha": found[revision], "id": mid,
            "siblings": [_weight(name, self.payload) for name in self.weights] if self.weights else None,
        })()

    def dataset_info(self, did, revision=None, files_metadata=False, **kwargs):
        self.calls.append(("dataset_info", did, revision))
        if "UNREADABLE" in did:
            raise RuntimeError("404")
        if revision is None:
            return type("I", (), {"sha": self.head, "id": did, "siblings": []})()
        found = self.datasets.get(did, {})
        if revision not in found:
            raise RuntimeError(f"404 {did}@{revision}")
        payload = found[revision]
        return type("I", (), {
            "sha": payload["sha"],
            "id": did,
            "siblings": [FakeFile(name) for name in payload["files"]],
        })()

    def upload_file(self, *args, **kwargs):
        self.writes.append(("upload_file", args, kwargs))
        raise AssertionError("hub write")

    def create_repo(self, *args, **kwargs):
        self.writes.append(("create_repo", args, kwargs))
        raise AssertionError("hub write")


def write_ready(directory: Path, **overrides) -> str:
    train = directory / "train.jsonl"
    holdout = directory / "holdout.jsonl"
    train.write_text(_rows(32, "train"), encoding="utf-8")
    holdout.write_text(_rows(2, "hold"), encoding="utf-8")
    admission = {
        "schema": "szl.forge.training-admission/v1",
        "dataset_id": "ExampleOrg/data",
        "revision": DATASET,
        "split": "train",
        "license": "operator-supplied-license",
        "rights": "ADMITTED_FOR_TRAINING",
        "commercial_use": "ADMITTED",
        "basis": "OPERATOR_ADMISSION_RECEIPT",
        "corpus_sha256": hashlib.sha256(train.read_bytes()).hexdigest(),
        "holdout_sha256": hashlib.sha256(holdout.read_bytes()).hexdigest(),
    }
    (directory / "admission.json").write_text(json.dumps(admission), encoding="utf-8")
    config = {
        "schema": "szl.forge.wave-config/v1",
        "kind": "sft",
        "student": {"id": "ExampleOrg/student", "revision": STUDENT},
        "dataset": {"id": "ExampleOrg/data", "revision": DATASET, "split": "train"},
        "train_jsonl": "train.jsonl",
        "holdout_jsonl": "holdout.jsonl",
        "admission": "admission.json",
        "method": "qlora",
        "target_repo": "SZLHOLDINGS/ok-target",
        "out": "out",
    }
    config.update(overrides)
    path = directory / "wave.json"
    path.write_text(json.dumps(config), encoding="utf-8")
    return str(path)


class TestPreflight(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.directory = Path(self._tmp.name)
        os.environ["HF_TOKEN"] = "test"

    def tearDown(self):
        self._tmp.cleanup()

    def test_pass(self):
        api = FakeApi(["README.md", "config.json"])
        with mock.patch.object(preflight, "hf_api", return_value=api):
            report = run_preflight(write_ready(self.directory))
        self.assertEqual(report["verdict"], "PASS")
        self.assertEqual(report["base_model_pin"]["sha"], STUDENT)
        self.assertFalse(report["training_started"])
        self.assertFalse(report["hub_write"])
        self.assertFalse(report["model_loaded"])
        self.assertEqual(report["accepted_examples"], 32)
        self.assertEqual(report["base_model_pin"]["revision"], STUDENT)
        self.assertNotEqual(report["base_model_pin"]["sha"], HEAD)
        self.assertIn(("model_info", "ExampleOrg/student", STUDENT), api.calls)
        self.assertIn(("dataset_info", "ExampleOrg/data", DATASET), api.calls)
        self.assertFalse(any(
            call[0] in ("model_info", "dataset_info") and call[2] is None
            for call in api.calls
        ))
        self.assertEqual(api.writes, [])

    def test_identity_mismatch_rejected(self):
        api = FakeApi(
            ["README.md", "config.json"],
            resolved_id="SZLHOLDINGS/someone-elses-target",
        )
        with mock.patch.object(preflight, "hf_api", return_value=api):
            with self.assertRaises(PreflightError) as caught:
                run_preflight(write_ready(self.directory))
        self.assertEqual(caught.exception.code, "PREFLIGHT_TARGET_MISMATCH")

    def test_npz_target_rejected(self):
        api = FakeApi(["README.md", "tiny_khipu.npz"])
        with mock.patch.object(preflight, "hf_api", return_value=api):
            with self.assertRaises(PreflightError) as caught:
                run_preflight(write_ready(
                    self.directory, target_repo="SZLHOLDINGS/npz-target"
                ))
        self.assertEqual(caught.exception.code, "PREFLIGHT_NON_LM_TARGET")

    def test_unreadable_target_rejected(self):
        api = FakeApi([])
        with mock.patch.object(preflight, "hf_api", return_value=api):
            with self.assertRaises(PreflightError) as caught:
                run_preflight(write_ready(
                    self.directory, target_repo="SZLHOLDINGS/UNREADABLE"
                ))
        self.assertEqual(caught.exception.code, "PREFLIGHT_TARGET_UNREADABLE")

    def test_unreadable_model_rejected(self):
        api = FakeApi(["README.md"])
        with mock.patch.object(preflight, "hf_api", return_value=api):
            with self.assertRaises(PreflightError) as caught:
                run_preflight(write_ready(
                    self.directory,
                    student={"id": "ExampleOrg/UNREADABLE", "revision": STUDENT},
                ))
        self.assertEqual(caught.exception.code, "PREFLIGHT_MODEL_UNREADABLE")

    def test_contract_rejection_does_not_call_hub(self):
        os.environ.pop("HF_TOKEN", None)
        blocked = Path(__file__).resolve().parents[1] / "w30" / "distill-r2.blocked.json"
        with mock.patch.object(preflight, "hf_api", side_effect=AssertionError("hub")):
            with self.assertRaises(PreflightError) as caught:
                run_preflight(str(blocked))
        self.assertEqual(caught.exception.code, "LAUNCH_CONTRACT_REJECTED")
        self.assertIn("LAUNCH_PIN_NOT_IMMUTABLE", str(caught.exception))

    def test_special_method_rejected_before_hub(self):
        with mock.patch.object(preflight, "hf_api", side_effect=AssertionError("hub")):
            with self.assertRaises(PreflightError) as caught:
                run_preflight(write_ready(self.directory, method="special-trainer"))
        self.assertEqual(caught.exception.code, "LAUNCH_CONTRACT_REJECTED")
        self.assertIn("LAUNCH_METHOD_NOT_TRAINABLE", str(caught.exception))

    def test_pin_mismatch_rejected(self):
        api = FakeApi(["README.md", "config.json"], shas={"ExampleOrg/student": "b" * 40})
        with mock.patch.object(preflight, "hf_api", return_value=api):
            with self.assertRaises(PreflightError) as caught:
                run_preflight(write_ready(self.directory))
        self.assertEqual(caught.exception.code, "PREFLIGHT_MODEL_PIN_MISMATCH")
        self.assertIn(("model_info", "ExampleOrg/student", STUDENT), api.calls)
        self.assertEqual(api.writes, [])

    def test_moved_head_still_validates_the_configured_commit(self):
        api = FakeApi(["README.md", "config.json"])
        with mock.patch.object(preflight, "hf_api", return_value=api):
            report = run_preflight(write_ready(self.directory))
        self.assertEqual(report["verdict"], "PASS")
        self.assertEqual(report["dataset_pins"][0]["sha"], DATASET)
        self.assertEqual(report["dataset_pins"][0]["revision"], DATASET)
        self.assertGreater(report["dataset_pins"][0]["files"], 0)
        self.assertNotEqual(api.head, STUDENT)

    def test_missing_student_revision_is_not_replaced_by_head(self):
        api = FakeApi(["README.md", "config.json"])
        with mock.patch.object(preflight, "hf_api", return_value=api):
            with self.assertRaises(PreflightError) as caught:
                run_preflight(write_ready(
                    self.directory,
                    student={"id": "ExampleOrg/student", "revision": MISSING},
                ))
        self.assertEqual(caught.exception.code, "PREFLIGHT_MODEL_UNREADABLE")
        self.assertIn(("model_info", "ExampleOrg/student", MISSING), api.calls)
        self.assertNotIn(("model_info", "ExampleOrg/student", None), api.calls)
        self.assertEqual(api.writes, [])

    def test_missing_dataset_revision_is_not_replaced_by_head(self):
        api = FakeApi(["README.md", "config.json"])
        path = write_ready(self.directory)
        config = json.loads(Path(path).read_text(encoding="utf-8"))
        config["dataset"]["revision"] = MISSING
        Path(path).write_text(json.dumps(config), encoding="utf-8")
        admission = Path(self.directory / "admission.json")
        receipt = json.loads(admission.read_text(encoding="utf-8"))
        receipt["revision"] = MISSING
        admission.write_text(json.dumps(receipt), encoding="utf-8")
        with mock.patch.object(preflight, "hf_api", return_value=api):
            with self.assertRaises(PreflightError) as caught:
                run_preflight(path)
        self.assertEqual(caught.exception.code, "PREFLIGHT_DATASET_UNREADABLE")
        self.assertIn(("dataset_info", "ExampleOrg/data", MISSING), api.calls)
        self.assertEqual(api.writes, [])

    def test_missing_teacher_revision_is_not_replaced_by_head(self):
        api = FakeApi(
            ["README.md", "config.json"],
            models={
                "ExampleOrg/student": {STUDENT: STUDENT},
                "ExampleOrg/teacher": {TEACHER: TEACHER},
            },
        )
        path = write_ready(
            self.directory,
            kind="distill",
            teacher={"id": "ExampleOrg/teacher", "revision": MISSING},
        )
        with mock.patch.object(preflight, "hf_api", return_value=api):
            with self.assertRaises(PreflightError) as caught:
                run_preflight(path)
        self.assertEqual(caught.exception.code, "PREFLIGHT_TEACHER_UNREADABLE")
        self.assertIn(("model_info", "ExampleOrg/teacher", MISSING), api.calls)
        self.assertEqual(api.writes, [])


class TestProviderEvidence(unittest.TestCase):
    def _run(self, api, **options):
        with tempfile.TemporaryDirectory() as temp:
            config = write_ready(Path(temp), **options)
            with mock.patch.object(preflight, "hf_api", return_value=api):
                return run_preflight(config)

    def _reject(self, api, code, **options):
        with self.assertRaises(PreflightError) as caught:
            self._run(api, **options)
        self.assertEqual(caught.exception.code, code)
        self.assertEqual(api.writes, [])

    def test_non_model_inventory(self):
        for files in (["app.py"], ["config.json", "evidence.NPZ"]):
            with self.subTest(files=files):
                self._reject(FakeApi(files), "PREFLIGHT_NON_LM_TARGET")

    def test_missing_teacher_weights(self):
        api = FakeApi(["config.json"])
        original = api.model_info

        def model(mid, revision, **kwargs):
            if mid == "ExampleOrg/teacher":
                return mock.Mock(id=mid, sha=TEACHER, siblings=[FakeFile("config.json")])
            return original(mid, revision=revision)

        api.model_info = model
        self._reject(api, "PREFLIGHT_TEACHER_NO_WEIGHTS", kind="distill",
                     teacher={"id": "ExampleOrg/teacher", "revision": TEACHER})

    def test_no_inferred_destination_id(self):
        for value in (None, "", "  "):
            with self.subTest(value=value):
                api = FakeApi(["config.json"])
                api.repo_info = mock.Mock(return_value=mock.Mock(id=value, sha=HEAD))
                self._reject(api, "PREFLIGHT_TARGET_MISMATCH")
                self.assertEqual(api.calls, [])

    def test_target_must_supply_a_commit(self):
        api = FakeApi(["config.json"])
        api.head = "main"
        self._reject(api, "PREFLIGHT_TARGET_PIN_MISMATCH")

    def test_family_inventory_uses_observed_target_commit(self):
        api = FakeApi(["config.json"])
        report = self._run(api)
        self.assertIn(("list_repo_files", "SZLHOLDINGS/ok-target", HEAD), api.calls)
        self.assertEqual(report["target"]["revision"], HEAD)

    def test_unidentified_student_is_not_a_pin(self):
        api = FakeApi(["config.json"])
        api.model_info = mock.Mock(return_value=mock.Mock(sha=STUDENT, id=None))
        self._reject(api, "PREFLIGHT_MODEL_PIN_MISMATCH")

    def test_teacher_with_matching_sha_and_different_name(self):
        api = FakeApi(["config.json"])
        original = api.model_info

        def model(mid, revision, **kwargs):
            if mid == "ExampleOrg/teacher":
                return mock.Mock(id="ExampleOrg/alias", sha=TEACHER)
            return original(mid, revision=revision)

        api.model_info = model
        self._reject(api, "PREFLIGHT_TEACHER_PIN_MISMATCH", kind="distill",
                     teacher={"id": "ExampleOrg/teacher", "revision": TEACHER})

    def test_dataset_alias_does_not_prove_identity(self):
        api = FakeApi(["config.json"])
        api.dataset_info = mock.Mock(return_value=mock.Mock(
            sha=DATASET, id="ExampleOrg/alias", siblings=[FakeFile("train.jsonl")]))
        self._reject(api, "PREFLIGHT_DATASET_PIN_MISMATCH")

    def test_known_metadata_is_not_training_data(self):
        api = FakeApi(["config.json"])
        api.datasets["ExampleOrg/data"][DATASET]["files"] = [
            "README.md", "config.json", "data/dataset_infos.json", "tokenizer.json"]
        self._reject(api, "PREFLIGHT_DATASET_NO_DATA")

    def test_unavailable_or_incomplete_weight_listing(self):
        for names in (None, [], ["config.json"], ["adapter_model.safetensors"],
                      ["model.safetensors.index.json", "model-00001-of-00002.safetensors"],
                      ["model-00001-of-00001.safetensors"], ["model.gguf"]):
            with self.subTest(names=names):
                api = FakeApi(["config.json"])
                api.weights = names
                self._reject(api, "PREFLIGHT_MODEL_NO_WEIGHTS")

    def test_pinned_root_adapter_stream(self):
        api = FakeApi(["config.json"])
        api.weights = ["adapter_config.json", "adapter_model.safetensors"]
        stream = io.BytesIO(api.payload)
        with mock.patch.object(preflight, "_open_adapter", return_value=stream) as read:
            report = self._run(api)
        read.assert_called_once_with(api, "ExampleOrg/student", STUDENT, "adapter_model.safetensors")
        self.assertTrue(api.requested_metadata)
        self.assertTrue(stream.closed)
        self.assertEqual(report["base_model_pin"]["adapter"], {
            "path": "adapter_model.safetensors", "bytes": len(api.payload),
            "sha256": hashlib.sha256(api.payload).hexdigest(), "tensors": 2,
        })

    def test_bad_adapter_bytes_even_with_a_full_model(self):
        api = FakeApi(["config.json"])
        api.weights = ["adapter_config.json", "adapter_model.safetensors", "model.safetensors"]
        payload = api.payload
        for body in (b"", payload[:-1], payload + b"x", payload[:-1] + b"x"):
            with self.subTest(size=len(body)), mock.patch.object(
                preflight, "_open_adapter", return_value=io.BytesIO(body)
            ):
                self._reject(api, "PREFLIGHT_MODEL_ADAPTER_INTEGRITY")

    def test_short_response_with_matching_digest(self):
        api = FakeApi(["config.json"])
        api.weights = ["adapter_config.json", "adapter_model.safetensors"]
        short = api.payload[:-1]
        original = api.model_info

        def altered(*args, **kwargs):
            info = original(*args, **kwargs)
            info.siblings[1].lfs.sha256 = hashlib.sha256(short).hexdigest()
            return info

        api.model_info = altered
        with mock.patch.object(preflight, "_open_adapter", return_value=io.BytesIO(short)):
            self._reject(api, "PREFLIGHT_MODEL_ADAPTER_INTEGRITY")

    def test_invalid_metadata_precedes_stream(self):
        for size, lfs in ((0, None), (True, True), (30, 31), (2**30 + 1, 2**30 + 1), (100, None)):
            api = FakeApi(["config.json"])
            weight = _weight("adapter_model.safetensors", api.payload)
            weight.size = size
            if lfs is None:
                weight.lfs = None
            else:
                weight.lfs.size = lfs
            api.model_info = mock.Mock(return_value=SimpleNamespace(
                id="ExampleOrg/student", sha=STUDENT,
                siblings=[FakeFile("adapter_config.json"), weight]))
            with self.subTest(size=size), mock.patch.object(preflight, "_open_adapter") as read:
                self._reject(api, "PREFLIGHT_MODEL_ADAPTER_INTEGRITY")
                read.assert_not_called()

    def test_duplicate_adapter_rejected(self):
        api = FakeApi(["config.json"])
        api.weights = ["adapter_config.json", "adapter_model.safetensors", "adapter_model.safetensors"]
        with mock.patch.object(preflight, "_open_adapter") as read:
            self._reject(api, "PREFLIGHT_MODEL_ADAPTER_INTEGRITY")
            read.assert_not_called()

    def test_teacher_adapter_is_checked_independently(self):
        api = FakeApi(["config.json"], models={
            "ExampleOrg/student": {STUDENT: STUDENT}, "ExampleOrg/teacher": {TEACHER: TEACHER},
        })
        api.weights = ["adapter_config.json", "adapter_model.safetensors"]
        with mock.patch.object(preflight, "_open_adapter", side_effect=[
            io.BytesIO(api.payload), OSError("reader unavailable"),
        ]) as read:
            self._reject(api, "PREFLIGHT_TEACHER_ADAPTER_INTEGRITY", kind="distill",
                         teacher={"id": "ExampleOrg/teacher", "revision": TEACHER})
            self.assertEqual(read.call_args.args[1:3], ("ExampleOrg/teacher", TEACHER))

    def test_reject_bad_headers_even_with_correct_hash_and_size(self):
        verify = preflight._adapter_verifier().verify_stream
        entry = {"shape": [2], "dtype": "F16", "data_offsets": [0, 4]}
        bad = [
            b"not JSON", b'{"x":1,"x":2}', b'{"__metadata__":{}}', b'{"x":NaN}',
            json.dumps({"a": entry, "b": entry}).encode(),
            json.dumps({"a": entry, "__metadata__": {"key": False}}).encode(),
            json.dumps({"a": entry}).encode() + b"\t",
        ]
        for field, value in (("shape", [True]), ("shape", [-2]), ("shape", [1, 1]),
                             ("dtype", []), ("dtype", "X"), ("data_offsets", [1, 5]),
                             ("data_offsets", [False, 4]), ("data_offsets", [0, 3])):
            bad.append(json.dumps({"a": {**entry, field: value}}).encode())
        for raw in bad:
            b = len(raw).to_bytes(8, "little") + raw + bytes(4)
            with self.subTest(raw=raw), self.assertRaises(ValueError):
                verify(io.BytesIO(b), len(b), hashlib.sha256(b).hexdigest())

    def test_untrusted_prefix_never_drives_a_large_read(self):
        b = (2**62).to_bytes(8, "little") + bytes(64)
        stream = io.BytesIO(b)
        with self.assertRaises(ValueError):
            preflight._adapter_verifier().verify_stream(stream, len(b), hashlib.sha256(b).hexdigest())
        self.assertEqual(stream.tell(), 8)

    def test_complete_adapter_and_shard_listings(self):
        for names in (["adapter_config.json", "adapter_model.safetensors"],
                      ["model.safetensors.index.json", "model-00001-of-00002.safetensors",
                       "model-00002-of-00002.safetensors"], ["pytorch_model.bin"]):
            with self.subTest(names=names):
                api = FakeApi(["config.json"])
                api.weights = names
                with mock.patch.object(preflight, "_open_adapter", return_value=io.BytesIO(api.payload)):
                    self.assertEqual(self._run(api)["verdict"], "PASS")


if __name__ == "__main__":
    unittest.main()

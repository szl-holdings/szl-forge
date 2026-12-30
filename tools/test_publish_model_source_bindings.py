from __future__ import annotations

import base64
import hashlib
import io
import json
import os
import subprocess
import tempfile
import unittest
import urllib.error
from email.message import Message
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import publish_model_source_bindings as bindings
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
from cryptography.hazmat.primitives.serialization import Encoding, PublicFormat
# Existing workflows execute this module directly. Export the Git regression
# case so unittest.main() includes it without adding a new workflow or job.
from test_publisher_git_source import PublisherGitSourceTests  # noqa: F401


def _publication_parent(artifact, *paths, revision="a" * 40):
    return SimpleNamespace(
        id=artifact["repo_id"],
        sha=revision,
        siblings=[SimpleNamespace(rfilename=name) for name in paths],
    )


class FakeApi:
    def model_info(
        self,
        repo_id: str,
        files_metadata: bool = False,
        token: str | None = None,
        revision: str | None = None,
    ):
        del repo_id, files_metadata, token
        if revision is not None:
            return SimpleNamespace(
                sha=revision,
                card_data=SimpleNamespace(license="apache-2.0"),
                tags=["license:apache-2.0"],
            )
        return SimpleNamespace(
            sha="a" * 40,
            siblings=[
                SimpleNamespace(
                    rfilename="model.safetensors",
                    size=7,
                    blob_id="blob-model",
                    lfs=SimpleNamespace(sha256="b" * 64),
                ),
                SimpleNamespace(
                    rfilename="training_receipt.signed.json",
                    size=5,
                    blob_id="blob-receipt",
                    lfs=None,
                ),
                SimpleNamespace(
                    rfilename="eval_receipt.signed.json",
                    size=5,
                    blob_id="blob-eval-receipt",
                    lfs=None,
                ),
                SimpleNamespace(
                    rfilename="owner_pubkey.json",
                    size=5,
                    blob_id="blob-public-key",
                    lfs=None,
                ),
            ],
        )


def _receipt_downloader(
    root: Path,
    *,
    training_payload: dict | None = None,
    chain_field: str = "trainingReceiptSha256",
    release_payload: dict | None = None,
):
    private_key = Ed25519PrivateKey.generate()
    public_der = private_key.public_key().public_bytes(
        Encoding.DER, PublicFormat.SubjectPublicKeyInfo
    )
    key_b64 = base64.b64encode(public_der).decode("ascii")
    key_id = hashlib.sha256(public_der).hexdigest()[:16]

    def signed(payload: dict) -> dict:
        canonical = json.dumps(payload, separators=(",", ":"), sort_keys=True)
        return {
            "payload": payload,
            "canonical": canonical,
            "signatureBase64": base64.b64encode(
                private_key.sign(canonical.encode("utf-8"))
            ).decode("ascii"),
            "publicKeySpkiBase64": key_b64,
            "keyId": key_id,
        }

    training = signed(
        training_payload or {"kind": "training", "baseModel": "Qwen/example"}
    )
    training_sha = hashlib.sha256(training["canonical"].encode("utf-8")).hexdigest()
    evaluation = signed(
        {
            "kind": "evaluation",
            chain_field: training_sha,
            "abstainTotal": 2,
            "abstainCorrect": 2,
        }
    )
    files = {
        "owner_pubkey.json": {
            "algo": "ed25519",
            "publicKeySpkiBase64": key_b64,
            "keyId": key_id,
        },
        "training_receipt.signed.json": training,
        "eval_receipt.signed.json": evaluation,
    }
    if release_payload is not None:
        files["release_receipt.signed.json"] = signed(release_payload)
    for name, payload in files.items():
        (root / name).write_text(json.dumps(payload), encoding="utf-8")

    def downloader(**kwargs):
        return str(root / kwargs["filename"])

    return downloader


class RuntimeThrottleTests(unittest.TestCase):
    URL = "https://runtime.example.invalid/api/v1/infer"

    def error(self, status=429, retry_after="45"):
        headers = Message()
        if retry_after is not None:
            headers["retry-after"] = retry_after
        return urllib.error.HTTPError(self.URL, status, "busy", headers, None)

    def test_busy_inference_waits_for_the_advertised_slot(self):
        response = mock.MagicMock()
        response.__enter__.return_value = response
        response.status = 200
        response.read.return_value = b'{"output":"verified"}'
        with (
            mock.patch.object(bindings.urllib.request, "urlopen", side_effect=[self.error(), response]) as send,
            mock.patch.object(bindings.time, "sleep") as sleep,
        ):
            output = bindings._json_request(self.URL, payload={"prompt": "test"})
        self.assertEqual(output, {"output": "verified"})
        sleep.assert_called_once_with(45.0)
        self.assertEqual(send.call_count, 2)
        first, second = [call.args[0] for call in send.call_args_list]
        self.assertEqual(first.get_method(), "POST")
        self.assertEqual(first.data, second.data)

    def test_busy_inference_remains_unavailable_after_three_attempts(self):
        with (
            mock.patch.object(bindings.urllib.request, "urlopen", side_effect=[self.error() for _ in range(3)]) as send,
            mock.patch.object(bindings.time, "sleep") as sleep,
            self.assertRaisesRegex(bindings.TransientBindingError, "429"),
        ):
            bindings._json_request(self.URL)
        self.assertEqual(send.call_count, 3)
        self.assertEqual(sleep.call_args_list, [mock.call(45.0), mock.call(45.0)])

    def test_never_retry_earlier_than_a_delay_over_budget(self):
        for value, expected in (("121", []), ("75", [mock.call(75.0)])):
            with (
                self.subTest(value=value),
                mock.patch.object(bindings.urllib.request, "urlopen", side_effect=self.error(retry_after=value)) as send,
                mock.patch.object(bindings.time, "sleep") as sleep,
                self.assertRaisesRegex(bindings.TransientBindingError, "retry budget"),
            ):
                bindings._json_request(self.URL)
            self.assertEqual(sleep.call_args_list, expected)
            self.assertEqual(send.call_count, len(expected) + 1)

    def test_no_valid_directive_preserves_existing_delays(self):
        for value in (None, "-1", "NaN", "inf", "0", "invalid"):
            with (
                self.subTest(value=value),
                mock.patch.object(bindings.urllib.request, "urlopen", side_effect=self.error(retry_after=value)),
                mock.patch.object(bindings.time, "sleep") as sleep,
                self.assertRaises(bindings.TransientBindingError),
            ):
                bindings._json_request(self.URL)
            self.assertEqual(sleep.call_args_list, [mock.call(0.8), mock.call(1.6)])

    def test_directed_http_date_and_connection_failure_share_one_budget(self):
        errors = [self.error(503, "Thu, 01 Jan 1970 00:01:59 GMT"), OSError("offline")]
        with (
            mock.patch.object(bindings.urllib.request, "urlopen", side_effect=errors) as send,
            mock.patch.object(bindings.time, "time", return_value=0.0),
            mock.patch.object(bindings.time, "sleep") as sleep,
            self.assertRaisesRegex(bindings.TransientBindingError, "retry budget"),
        ):
            bindings._json_request(self.URL)
        sleep.assert_called_once_with(119.0)
        self.assertEqual(send.call_count, 2)

    def test_auth_rejection_is_terminal_even_with_retry_after(self):
        for status in (401, 403):
            with (
                self.subTest(status=status),
                mock.patch.object(bindings.urllib.request, "urlopen", side_effect=self.error(status)) as send,
                mock.patch.object(bindings.time, "sleep") as sleep,
                self.assertRaisesRegex(bindings.BindingError, str(status)),
            ):
                bindings._json_request(self.URL)
            send.assert_called_once()
            sleep.assert_not_called()

    def test_obsolete_asctime_http_date_is_interpreted_as_utc(self):
        response = mock.MagicMock()
        response.__enter__.return_value = response
        response.status = 200
        response.read.return_value = b'{"output":"verified"}'
        with (
            mock.patch.object(bindings.urllib.request, "urlopen", side_effect=[
                self.error(retry_after="Thu Jan  1 00:00:45 1970"), response,
            ]) as send,
            mock.patch.object(bindings.time, "time", return_value=0.0),
            mock.patch.object(bindings.time, "sleep") as sleep,
        ):
            self.assertEqual(bindings._json_request(self.URL), {"output": "verified"})
        sleep.assert_called_once_with(45.0)
        self.assertEqual(send.call_count, 2)

    def test_non_http_naive_date_preserves_fallback(self):
        error = self.error(retry_after="Thu, 01 Jan 1970 00:00:45")
        with mock.patch.object(bindings.time, "time", return_value=0.0):
            self.assertEqual(bindings._runtime_retry_delay(error, 0.8), 0.8)


class PublishModelSourceBindingsTests(unittest.TestCase):
    def test_qwen_adapter_contract_pins_immutable_hub_and_actual_base(self) -> None:
        repository_root = Path(__file__).parents[1]
        contract_path = repository_root / "publishing/model-source-bindings.json"
        contract = bindings.load_contract(contract_path)
        artifacts = {
            artifact["repo_id"]: artifact for artifact in contract["artifacts"]
        }
        adapter = artifacts["SZLHOLDINGS/szl-receiptagent-qwen35-0.8b-v2"]

        self.assertEqual("fine_tuned_adapter", adapter["artifact_class"])
        self.assertEqual("VERIFY_IMMUTABLE_RELEASE", adapter["binding_mode"])
        self.assertEqual(
            "bd642c7ff18736248e84fd83dace7ab368fc2288",
            adapter["hub_revision"],
        )
        self.assertEqual(
            "885fc29fcb4cf55c280dc085fdb0a40f40d6b946fee400dd5e4ed3459fe6334f",
            adapter["adapter_binding"]["adapter_sha256"],
        )
        self.assertEqual(
            "unsloth/Qwen3.5-0.8B",
            adapter["adapter_binding"]["base_model_repo_id"],
        )
        self.assertEqual(
            "23c69c53358a07516b5827588b3fdb12ae78fd65",
            adapter["adapter_binding"]["base_model_revision"],
        )
        self.assertEqual(
            "7a0d9efdebe92ea3b5b26b97cc722c6b5afde621",
            adapter["adapter_binding"]["owner_attested_release_revision"],
        )

    def test_khipu_contract_pins_existing_immutable_hub_without_promotion(
        self,
    ) -> None:
        repository_root = Path(__file__).parents[1]
        contract_path = repository_root / "publishing/model-source-bindings.json"
        contract = bindings.load_contract(contract_path)
        artifacts = {
            artifact["repo_id"]: artifact for artifact in contract["artifacts"]
        }
        khipu = artifacts["SZLHOLDINGS/SZL-Khipu-1.5B"]

        self.assertEqual(
            {key for key, item in artifacts.items() if item.get("binding_mode") == "PUBLISH_VERSIONED_BINDING"},
            {"SZLHOLDINGS/SZL-Khipu-1.5B-GGUF", "SZLHOLDINGS/SZL-Forge-1.5B-ReceiptAgent"},
        )
        self.assertEqual("fine_tuned_model", khipu["artifact_class"])
        self.assertEqual("VERIFY_IMMUTABLE_RELEASE", khipu["binding_mode"])
        self.assertEqual(
            "db2c786d536e3dcb8afd1daf0f7e34f2cd6d1aaa",
            khipu["hub_revision"],
        )
        self.assertEqual("NOT_PROMOTED_RESEARCH_ONLY", khipu["promotion_state"])
        self.assertEqual("MEASURED_RESEARCH_ONLY", khipu["maturity"])
        self.assertEqual(
            {
                "adapter/adapter_model.safetensors": (
                    "0a71b3a28b9f77ca3651f38c8caa1e34121934f5584dae24454d4c6eea823a66"
                ),
                "model.safetensors": (
                    "6f9f5b9df2a877c999e33faf542dc6e62ce63f4a2bf6b358fc48a4b6b113c3c9"
                ),
            },
            khipu["expected_weight_sha256"],
        )
        self.assertIn(
            "The signed held-out abstention result is 2/6.",
            khipu["limitations"],
        )

    def test_immutable_adapter_contract_requires_exact_hub_revision(self) -> None:
        repository_root = Path(__file__).parents[1]
        payload = json.loads(
            (
                repository_root / "publishing/model-source-bindings.json"
            ).read_text(encoding="utf-8")
        )
        adapter = next(
            artifact
            for artifact in payload["artifacts"]
            if artifact["repo_id"]
            == "SZLHOLDINGS/szl-receiptagent-qwen35-0.8b-v2"
        )
        del adapter["hub_revision"]
        with tempfile.TemporaryDirectory() as temporary:
            contract = Path(temporary) / "contract.json"
            contract.write_text(json.dumps(payload), encoding="utf-8")
            with self.assertRaisesRegex(
                bindings.BindingError, "requires an exact hub_revision"
            ):
                bindings.load_contract(contract)

    def test_hub_evidence_resolves_pinned_adapter_revision(self) -> None:
        revision = "a" * 40
        api = mock.Mock()
        api.model_info.return_value = SimpleNamespace(
            sha=revision,
            siblings=[
                SimpleNamespace(
                    rfilename="adapter_model.safetensors",
                    size=7,
                    blob_id="blob-adapter",
                    lfs=SimpleNamespace(sha256="b" * 64),
                )
            ],
        )
        artifact = {
            "repo_id": "SZLHOLDINGS/example-adapter",
            "hub_revision": revision,
            "required_hub_files": ["adapter_model.safetensors"],
            "expected_weight_sha256": {
                "adapter_model.safetensors": "b" * 64
            },
        }

        observed, _evidence = bindings.hub_evidence(api, artifact)

        self.assertEqual(revision, observed)
        api.model_info.assert_called_once_with(
            artifact["repo_id"], files_metadata=True, revision=revision
        )
        api.model_info.return_value.sha = "c" * 40
        with self.assertRaisesRegex(bindings.BindingError, "revision drifted"):
            bindings.hub_evidence(api, artifact)

    def test_runtime_probe_matches_packaged_model_lab_release(self) -> None:
        repository_root = Path(__file__).parents[1]
        contract = json.loads(
            (repository_root / "publishing/model-source-bindings.json").read_text(
                encoding="utf-8"
            )
        )
        release = json.loads(
            (
                repository_root
                / "spaces/szl-model-inference-lab/release.json"
            ).read_text(encoding="utf-8")
        )
        runtime_artifacts = [
            artifact
            for artifact in contract["artifacts"]
            if artifact.get("runtime_probe") is not None
        ]
        self.assertEqual(len(runtime_artifacts), 1)
        self.assertEqual(
            runtime_artifacts[0]["runtime_probe"]["release_id"],
            release["release_id"],
        )

    def test_dry_run_verifies_source_and_weight_hash(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            source = root / "source.txt"
            source.write_text("source\n", encoding="utf-8")
            contract = root / "contract.json"
            contract.write_text(
                json.dumps(
                    {
                        "schema": "szl.model-source-bindings/v2",
                        "source_repository": "szl-holdings/szl-forge",
                        "policy": {
                            "artifact_equivalence": "NOT_CLAIMED",
                            "reproducible_build": "NOT_CLAIMED",
                            "statement": "bounded source claim",
                        },
                        "artifacts": [
                            {
                                "repo_id": "SZLHOLDINGS/example",
                                "artifact_class": "fine_tuned_model",
                                "promotion_state": "NOT_PROMOTED_LIMITED_EVIDENCE",
                                "source_path": ".",
                                "maturity": "MEASURED_LIMITED",
                                "role": "test",
                                "required_hub_files": [
                                    "model.safetensors",
                                    "training_receipt.signed.json",
                                    "eval_receipt.signed.json",
                                    "owner_pubkey.json",
                                ],
                                "expected_weight_sha256": {
                                    "model.safetensors": "b" * 64
                                },
                                "lineage": [
                                    {
                                        "relation": "finetune",
                                        "repo_id": "Qwen/example",
                                        "revision": "d" * 40,
                                        "license": "apache-2.0",
                                    }
                                ],
                                "signed_receipts": {
                                    "public_key": "owner_pubkey.json",
                                    "training": "training_receipt.signed.json",
                                    "evaluation": "eval_receipt.signed.json",
                                    "claim_scope": "REPOSITORY_DECLARED_KEY_CONTINUITY_ONLY",
                                },
                                "source_files": ["source.txt"],
                                "limitations": ["test only"],
                            }
                        ],
                    }
                ),
                encoding="utf-8",
            )
            report = root / "report.json"
            subprocess.run(["git", "-c", "init.templateDir=", "init", "-q", str(root)], check=True)
            subprocess.run(["git", "-C", str(root), "add", "source.txt", "contract.json"], check=True)
            subprocess.run([
                "git", "-C", str(root), "-c", "user.name=Synthetic fixture",
                "-c", "user.email=fixture@example.invalid", "-c", "commit.gpgsign=false",
                "commit", "-qm", "Synthetic source fixture",
            ], check=True)
            revision = subprocess.check_output(["git", "-C", str(root), "rev-parse", "HEAD"], text=True).strip()
            with mock.patch.object(bindings, "ROOT", root):
                payload = bindings.run(
                    contract_path=contract,
                    report_path=report,
                    source_revision=revision,
                    publish=False,
                    token=None,
                    api=FakeApi(),
                    downloader=_receipt_downloader(root),
                )
            self.assertEqual(payload["status"], "VERIFIED_DRY_RUN")
            self.assertEqual(
                payload["results"][0]["status"],
                "VERIFIED_DRY_RUN",
            )
            self.assertTrue(report.is_file())

    def test_weight_drift_fails_closed(self) -> None:
        artifact = {
            "repo_id": "SZLHOLDINGS/example",
            "artifact_class": "fine_tuned_model",
            "promotion_state": "NOT_PROMOTED_LIMITED_EVIDENCE",
            "required_hub_files": ["model.safetensors"],
            "expected_weight_sha256": {"model.safetensors": "f" * 64},
        }
        with self.assertRaisesRegex(bindings.BindingError, "drifted"):
            bindings.hub_evidence(FakeApi(), artifact)

    def test_adapter_config_and_signed_receipt_bind_same_base(self) -> None:
        base_revision = "d" * 40
        release_revision = "f" * 40
        adapter_sha256 = "b" * 64
        artifact = {
            "repo_id": "SZLHOLDINGS/example-adapter",
            "adapter_binding": {
                "adapter_file": "adapter_model.safetensors",
                "adapter_sha256": adapter_sha256,
                "config_file": "adapter_config.json",
                "base_model_repo_id": "unsloth/Qwen3.5-0.8B",
                "base_model_revision": base_revision,
                "owner_attested_release_revision": release_revision,
                "training_receipt_base_field": "trainingImplementation",
                "training_receipt_adapter_sha256_field": "adapterModelSha256",
            },
            "signed_receipts": {
                "public_key": "owner_pubkey.json",
                "training": "training_receipt.signed.json",
                "evaluation": "eval_receipt.signed.json",
                "release": "release_receipt.signed.json",
                "evaluation_training_receipt_sha256_field": (
                    "trainingReceiptCanonicalSha256"
                ),
                "claim_scope": "REPOSITORY_DECLARED_KEY_CONTINUITY_ONLY",
            },
        }
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            (root / "adapter_config.json").write_text(
                json.dumps(
                    {
                        "base_model_name_or_path": "unsloth/Qwen3.5-0.8B",
                        "revision": None,
                    }
                ),
                encoding="utf-8",
            )
            downloader = _receipt_downloader(
                root,
                training_payload={
                    "kind": "training",
                    "trainingImplementation": {
                        "repo_id": "unsloth/Qwen3.5-0.8B",
                        "revision": base_revision,
                    },
                    "adapterModelSha256": adapter_sha256,
                },
                chain_field="trainingReceiptCanonicalSha256",
                release_payload={
                    "repository": {
                        "repoId": "SZLHOLDINGS/example-adapter",
                        "releaseRevision": release_revision,
                    },
                    "evidence": {"adapterModelSha256": adapter_sha256},
                    "immutableGpuInference": {
                        "baseImplementationRevision": base_revision
                    },
                },
            )
            config = bindings.adapter_config_evidence(
                artifact, "a" * 40, None, downloader
            )
            receipts = bindings.signed_receipt_evidence(
                artifact, "a" * 40, None, downloader
            )

            self.assertEqual(
                "CONFIG_BASE_AND_IMMUTABLE_REVISION_BOUND", config["status"]
            )
            self.assertEqual(
                "OWNER_SIGNED_RELEASE_BASE_AND_ADAPTER_HASH_VERIFIED",
                receipts["adapter_binding"]["status"],
            )
            self.assertEqual(
                "EXISTING_OWNER_SIGNED_RELEASE_VERIFIED_AND_PRESERVED",
                receipts["release_receipt_status"],
            )

            artifact["adapter_binding"]["base_model_revision"] = "e" * 40
            with self.assertRaisesRegex(
                bindings.BindingError, "signed training base"
            ):
                bindings.signed_receipt_evidence(
                    artifact, "a" * 40, None, downloader
                )


    def test_publish_requires_token(self) -> None:
        artifact = {
            "repo_id": "SZLHOLDINGS/example",
            "source_path": ".",
            "maturity": "MEASURED_LIMITED",
            "role": "test",
            "required_hub_files": [
                "model.safetensors",
                "training_receipt.signed.json",
            ],
            "expected_weight_sha256": {"model.safetensors": "b" * 64},
            "lineage": [
                {
                    "relation": "finetune",
                    "repo_id": "Qwen/example",
                    "revision": "d" * 40,
                    "license": "apache-2.0",
                }
            ],
            "signed_receipts": {
                "public_key": "owner_pubkey.json",
                "training": "training_receipt.signed.json",
                "evaluation": "eval_receipt.signed.json",
                "claim_scope": "REPOSITORY_DECLARED_KEY_CONTINUITY_ONLY",
            },
            "source_files": ["README.md"],
            "limitations": ["test"],
        }
        contract = {
            "source_repository": "szl-holdings/szl-forge",
            "policy": {
                "artifact_equivalence": "NOT_CLAIMED",
                "reproducible_build": "NOT_CLAIMED",
                "statement": "bounded source claim",
            },
        }
        with self.assertRaisesRegex(bindings.BindingError, "HF_TOKEN"):
            bindings.publish_one(
                FakeApi(),
                contract,
                artifact,
                source_revision="c" * 40,
                publish=True,
                token=None,
            )

    def test_runtime_probe_requires_exact_identity_and_reproducible_output(self) -> None:
        artifact = {
            "repo_id": "SZLHOLDINGS/example",
            "runtime_probe": {
                "base_url": "https://example.invalid",
                "model_revision": "1" * 40,
                "model_file": "model.gguf",
                "model_sha256": "2" * 64,
                "release_id": "release-1",
                "prompt": "abstain",
                "max_new_tokens": 8,
                "repeat_count": 2,
                "required_output_substring": "abstain",
            },
        }

        def request(url: str, payload=None):
            if url.endswith("/health"):
                return {
                    "status": "READY",
                    "model_sha256_verified": True,
                    "source_integrity": True,
                    "receipt_status": "DECLARED_KEY_SIGNATURES_VALID",
                    "failure_code": None,
                }
            if url.endswith("/api/build-info"):
                return {
                    "build": {"revision": "3" * 40},
                    "runtime": {"state": "READY", "model_sha256_verified": True},
                }
            if url.endswith("/api/v1/identity"):
                return {
                    "space": {"release_id": "release-1", "source_integrity": True},
                    "hardware": {"memory_observed": "16G"},
                    "model": {
                        "repo": "SZLHOLDINGS/example",
                        "revision": "1" * 40,
                        "file": "model.gguf",
                        "sha256_loaded": "2" * 64,
                        "sha256_expected": "2" * 64,
                    },
                }
            self.assertEqual(payload["prompt"], "abstain")
            return {
                "output": "I abstain.",
                "elapsed_ms": 7,
                "model": {"revision": "1" * 40, "sha256": "2" * 64},
            }

        evidence = bindings.runtime_evidence(artifact, request)
        self.assertEqual(evidence["status"], "VERIFIED_OPERATIONAL_LIMITED")
        self.assertEqual(evidence["inference"]["runs"], 2)
        self.assertTrue(evidence["inference"]["deterministic_outputs_equal"])
        self.assertEqual(evidence["energy"]["state"], "UNAVAILABLE")

        matching = bindings.runtime_evidence(
            artifact,
            request,
            expected_source_revision="3" * 40,
        )
        self.assertEqual(matching["runtime_source_revision"], "3" * 40)
        with self.assertRaisesRegex(bindings.BindingError, "does not match expected"):
            bindings.runtime_evidence(
                artifact,
                request,
                expected_source_revision="4" * 40,
            )

    def test_transient_runtime_probe_is_explicitly_not_qualified_in_dry_run(
        self,
    ) -> None:
        artifact = {
            "repo_id": "SZLHOLDINGS/example",
            "runtime_probe": {"base_url": "https://example.invalid"},
        }
        requested: list[str] = []

        def unavailable(url: str, payload=None):
            del payload
            requested.append(url)
            raise bindings.TransientBindingError("runtime probe returned 503")

        evidence = bindings.runtime_evidence(artifact, unavailable)

        self.assertEqual(
            evidence,
            {
                "status": "NOT_QUALIFIED_NO_RUNTIME_PROBE",
                "failure_reason": "runtime probe returned 503",
                "failure_code": "RUNTIME_SERVICE_UNAVAILABLE",
            },
        )
        self.assertEqual(requested, ["https://example.invalid/health"])

    def test_missing_runtime_route_is_explicitly_not_qualified_in_dry_run(
        self,
    ) -> None:
        artifact = {
            "repo_id": "SZLHOLDINGS/example",
            "runtime_probe": {"base_url": "https://example.invalid"},
        }
        requested: list[str] = []

        def missing(url: str, payload=None):
            del payload
            requested.append(url)
            raise bindings.RuntimeUnavailableBindingError(
                "runtime probe returned 404"
            )

        evidence = bindings.runtime_evidence(artifact, missing)

        self.assertEqual(
            evidence,
            {
                "status": "NOT_QUALIFIED_NO_RUNTIME_PROBE",
                "failure_reason": "runtime probe returned 404",
                "failure_code": "RUNTIME_SERVICE_UNAVAILABLE",
            },
        )
        self.assertEqual(requested, ["https://example.invalid/health"])

    def test_required_runtime_rejects_missing_route(self) -> None:
        artifact = {
            "repo_id": "SZLHOLDINGS/example",
            "runtime_probe": {"base_url": "https://example.invalid"},
        }

        def missing(_url: str, payload=None):
            del payload
            raise bindings.RuntimeUnavailableBindingError(
                "runtime probe returned 404"
            )

        with self.assertRaisesRegex(
            bindings.BindingError,
            "exact runtime evidence is required but unavailable",
        ):
            bindings.runtime_evidence(
                artifact,
                missing,
                require_available=True,
            )

    def test_expected_source_rejects_transient_runtime_probe(self) -> None:
        artifact = {
            "repo_id": "SZLHOLDINGS/example",
            "runtime_probe": {"base_url": "https://example.invalid"},
        }

        def unavailable(_url: str, payload=None):
            del payload
            raise bindings.TransientBindingError("runtime probe returned 503")

        with self.assertRaisesRegex(
            bindings.BindingError,
            "exact runtime evidence is required but unavailable",
        ):
            bindings.runtime_evidence(
                artifact,
                unavailable,
                expected_source_revision="3" * 40,
            )

    def test_publish_paths_require_runtime_evidence(self) -> None:
        artifact = {"repo_id": "SZLHOLDINGS/example"}
        prepared = (
            {"repo_id": artifact["repo_id"], "hub_revision_before": "a" * 40},
            b"{}\n",
        )

        with (
            mock.patch.object(
                bindings, "prepare_one", return_value=prepared
            ) as prepare,
            mock.patch.object(
                bindings,
                "publish_prepared",
                return_value={"status": "PUBLISHED_AND_READBACK_VERIFIED"},
            ),
        ):
            bindings.publish_one(
                FakeApi(),
                {"source_repository": "szl-holdings/szl-forge"},
                artifact,
                source_revision="3" * 40,
                publish=True,
                token="test-token",
            )

        self.assertTrue(prepare.call_args.kwargs["require_runtime_evidence"])

    def test_publish_rejects_transient_runtime_probe_before_upload(self) -> None:
        artifact = {
            "repo_id": "SZLHOLDINGS/example",
            "artifact_class": "fine_tuned_model",
            "promotion_state": "NOT_PROMOTED_LIMITED_EVIDENCE",
            "source_path": ".",
            "maturity": "MEASURED_LIMITED",
            "role": "test",
            "limitations": ["test only"],
            "runtime_probe": {"base_url": "https://example.invalid"},
        }
        contract = {
            "source_repository": "szl-holdings/szl-forge",
            "policy": {
                "artifact_equivalence": "NOT_CLAIMED",
                "reproducible_build": "NOT_CLAIMED",
                "statement": "bounded source claim",
            },
        }
        api = mock.Mock()

        def unavailable(_url: str, payload=None):
            del payload
            raise bindings.TransientBindingError("runtime probe returned 503")

        receipts = {
            "status": "DECLARED_KEY_SIGNATURES_VALID",
            "held_out_evaluation": {},
        }
        with (
            mock.patch.object(bindings, "source_evidence", return_value=[]),
            mock.patch.object(bindings, "verify_source_contract"),
            mock.patch.object(
                bindings,
                "hub_evidence",
                return_value=("a" * 40, []),
            ),
            mock.patch.object(bindings, "lineage_evidence", return_value=[]),
            mock.patch.object(
                bindings,
                "signed_receipt_evidence",
                return_value=receipts,
            ),
            mock.patch.object(bindings, "publish_prepared") as publish_prepared,
        ):
            contract["artifacts"] = [artifact]
            with self.assertRaisesRegex(
                bindings.BindingError,
                "exact runtime evidence is required but unavailable",
            ):
                bindings.publish_one(
                    api,
                    contract,
                    artifact,
                    source_revision="3" * 40,
                    publish=True,
                    token="test-token",
                    requester=unavailable,
                )

        publish_prepared.assert_not_called()
        api.upload_file.assert_not_called()

    def test_run_wires_publish_mode_to_runtime_evidence_requirement(self) -> None:
        artifact = {"repo_id": "SZLHOLDINGS/example"}
        contract = {
            "source_repository": "szl-holdings/szl-forge",
            "artifacts": [artifact],
        }
        prepared = (
            {"repo_id": artifact["repo_id"], "hub_revision_before": "a" * 40},
            b"{}\n",
        )

        with tempfile.TemporaryDirectory() as temporary:
            report = Path(temporary) / "report.json"
            with (
                mock.patch.object(bindings, "load_contract", return_value=contract),
                mock.patch.object(bindings, "verify_source_contract"),
                mock.patch.object(bindings, "source_evidence", return_value=[]),
                mock.patch.object(
                    bindings, "prepare_one", return_value=prepared
                ) as prepare,
                mock.patch.object(
                    bindings,
                    "publish_prepared",
                    return_value={"status": "PUBLISHED_AND_READBACK_VERIFIED"},
                ),
            ):
                bindings.run(
                    contract_path=Path("contract.json"),
                    report_path=report,
                    source_revision="3" * 40,
                    publish=True,
                    token="test-token",
                    api=FakeApi(),
                )

        self.assertTrue(prepare.call_args.kwargs["require_runtime_evidence"])

    def test_publish_preflights_every_artifact_before_the_first_upload(self) -> None:
        contract = {
            "source_repository": "szl-holdings/szl-forge",
            "artifacts": [
                {"repo_id": "SZLHOLDINGS/first"},
                {"repo_id": "SZLHOLDINGS/runtime", "runtime_probe": {}},
            ],
        }

        def prepare(_api, _contract, artifact, **_kwargs):
            if artifact.get("runtime_probe") is not None:
                raise bindings.BindingError("live runtime source revision mismatch")
            return ({"repo_id": artifact["repo_id"]}, b"{}\n")

        with tempfile.TemporaryDirectory() as temporary:
            report = Path(temporary) / "report.json"
            with (
                mock.patch.object(bindings, "load_contract", return_value=contract),
                mock.patch.object(bindings, "verify_source_contract"),
                mock.patch.object(bindings, "source_evidence", return_value=[]),
                mock.patch.object(bindings, "prepare_one", side_effect=prepare),
                mock.patch.object(bindings, "publish_prepared") as publish_prepared,
            ):
                with self.assertRaisesRegex(bindings.BindingError, "revision mismatch"):
                    bindings.run(
                        contract_path=Path("contract.json"),
                        report_path=report,
                        source_revision="3" * 40,
                        expected_runtime_source_revision="3" * 40,
                        publish=True,
                        token="test-token",
                        api=FakeApi(),
                    )
                publish_prepared.assert_not_called()
                self.assertFalse(report.exists())

    def test_upload_is_bound_to_the_verified_hub_parent(self) -> None:
        artifact = {"repo_id": "SZLHOLDINGS/example"}
        source_revision = "3" * 40
        hub_revision = "a" * 40
        identity_payload = {"schema": "test"}
        release_id = bindings._release_id_for_identity(
            bindings._release_identity_bytes(identity_payload)
        )
        body = bindings.canonical_json(
            {**identity_payload, "release_id": release_id}
        ).encode("utf-8")

        with tempfile.TemporaryDirectory() as temporary:
            readback = Path(temporary) / "publication.json"
            readback.write_bytes(body)
            api = mock.Mock()
            api.model_info.return_value = _publication_parent(artifact, "model.safetensors")
            api.upload_file.return_value = SimpleNamespace(oid="d" * 40)
            result = {
                "status": "VERIFIED_DRY_RUN",
                "hub_revision_before": hub_revision,
                "release_id": release_id,
            }
            with mock.patch.object(
                bindings,
                "hf_hub_download",
                return_value=str(readback),
            ):
                published = bindings.publish_prepared(
                    api,
                    artifact,
                    result,
                    body,
                    source_revision=source_revision,
                    token="test-token",
                )

            upload = api.upload_file.call_args.kwargs
            self.assertEqual(upload["revision"], "main")
            self.assertEqual(upload["parent_commit"], hub_revision)
            self.assertIn(release_id[:12], upload["commit_message"])
            self.assertEqual(published["status"], "PUBLISHED_AND_READBACK_VERIFIED")

            conflicting_api = mock.Mock()
            conflicting_api.model_info.return_value = _publication_parent(artifact, "model.safetensors")
            conflicting_api.upload_file.side_effect = RuntimeError("parent conflict")
            with self.assertRaisesRegex(RuntimeError, "parent conflict"):
                bindings.publish_prepared(
                    conflicting_api,
                    artifact,
                    {
                        "status": "VERIFIED_DRY_RUN",
                        "hub_revision_before": hub_revision,
                        "release_id": release_id,
                    },
                    body,
                    source_revision=source_revision,
                    token="test-token",
                )

    def test_immutable_release_publish_mode_never_mutates_hub(self) -> None:
        revision = "a" * 40
        artifact = {
            "repo_id": "SZLHOLDINGS/example-adapter",
            "binding_mode": "VERIFY_IMMUTABLE_RELEASE",
            "hub_revision": revision,
        }
        api = mock.Mock()
        result = {
            "status": "VERIFIED_DRY_RUN",
            "hub_revision_before": revision,
        }

        observed = bindings.publish_prepared(
            api,
            artifact,
            result,
            b'{"schema":"test"}\n',
            source_revision="3" * 40,
            token="test-token",
        )

        self.assertEqual(
            "IMMUTABLE_RELEASE_VERIFIED_NO_MUTATION", observed["status"]
        )
        self.assertEqual(revision, observed["hub_revision_after"])
        api.upload_file.assert_not_called()


class PublicationHashSemanticsTests(unittest.TestCase):
    """Generated binding bytes must not impersonate a preserved release file."""

    def prepare(self, immutable=False):
        artifact = {
            "repo_id": "SZLHOLDINGS/synthetic-test",
            "artifact_class": "fine_tuned_adapter",
            "promotion_state": "NOT_PROMOTED_LIMITED_EVIDENCE",
            "source_path": ".",
            "role": "synthetic_test",
            "maturity": "SAMPLE",
            "limitations": ["synthetic fixture only"],
        }
        if immutable:
            artifact.update(binding_mode="VERIFY_IMMUTABLE_RELEASE", hub_revision="a" * 40)
        contract = {
            "source_repository": "szl-holdings/szl-forge",
            "artifacts": [artifact],
            "policy": {
                "artifact_equivalence": "NOT_CLAIMED",
                "reproducible_build": "NOT_CLAIMED",
                "statement": "synthetic fixture only",
            },
        }
        receipts = {
            "status": "DECLARED_KEY_SIGNATURES_VALID",
            "held_out_evaluation": {},
            "release_receipt_status": "SAMPLE",
        }
        with (
            mock.patch.object(bindings, "verify_source_contract"),
            mock.patch.object(bindings, "source_evidence", return_value=[]),
            mock.patch.object(bindings, "hub_evidence", return_value=("a" * 40, [])),
            mock.patch.object(bindings, "lineage_evidence", return_value=[]),
            mock.patch.object(bindings, "adapter_config_evidence", return_value=None),
            mock.patch.object(bindings, "signed_receipt_evidence", return_value=receipts),
            mock.patch.object(bindings, "runtime_evidence", return_value=None),
        ):
            result, body = bindings.prepare_one(
                mock.Mock(), contract, artifact, source_revision="c" * 40, token=None
            )
        return artifact, result, body

    def test_prepared_digest_names_generated_bytes_without_claiming_effects(self):
        _artifact, result, body = self.prepare()
        digest = hashlib.sha256(body).hexdigest()
        self.assertEqual(result["generated_binding_sha256"], digest)
        self.assertEqual(result["publication_sha256"], digest)
        self.assertEqual(result["publication_sha256_basis"], "GENERATED_CANONICAL_BINDING_JSON")
        self.assertEqual(result["generated_binding_schema"], json.loads(body)["schema"])
        self.assertFalse(result["generated_binding_uploaded"])
        self.assertFalse(result["generated_binding_exact_byte_readback_verified"])
        self.assertIsNone(result["generated_binding_hub_revision"])
        self.assertIsNone(result["preserved_publication"])

    def test_dry_run_never_claims_upload_or_immutable_preservation(self):
        artifact, result, body = self.prepare(immutable=True)
        with (
            mock.patch.object(bindings, "prepare_one", return_value=(result, body)),
            mock.patch.object(bindings, "publish_prepared") as publish,
        ):
            observed = bindings.publish_one(
                mock.Mock(), {}, artifact, source_revision="c" * 40,
                publish=False, token=None,
            )
        publish.assert_not_called()
        self.assertFalse(observed["generated_binding_uploaded"])
        self.assertFalse(observed["generated_binding_exact_byte_readback_verified"])
        self.assertIsNone(observed["preserved_publication"])

    def test_immutable_hash_is_not_the_preserved_publication_hash(self):
        artifact, result, body = self.prepare(immutable=True)
        preserved = b'{"schema":"synthetic.owner-publication/v1"}\n'
        result.update(generated_binding_uploaded=True,
                      generated_binding_exact_byte_readback_verified=True,
                      generated_binding_hub_revision="f" * 40)
        api = mock.Mock()
        with mock.patch.object(bindings, "hf_hub_download") as download:
            observed = bindings.publish_prepared(
                api, artifact, result, body, source_revision="c" * 40, token="synthetic"
            )
        api.upload_file.assert_not_called()
        download.assert_not_called()
        self.assertNotEqual(hashlib.sha256(preserved).hexdigest(), observed["publication_sha256"])
        self.assertEqual(observed["publication_sha256"], hashlib.sha256(body).hexdigest())
        self.assertEqual(observed["publication_sha256"], observed["generated_binding_sha256"])
        self.assertFalse(observed["generated_binding_uploaded"])
        self.assertFalse(observed["generated_binding_exact_byte_readback_verified"])
        self.assertIsNone(observed["generated_binding_hub_revision"])
        self.assertEqual(observed["hub_revision_after"], "a" * 40)
        self.assertEqual(observed["preserved_publication"], {
            "status": "UNCHANGED_BY_THIS_INVOCATION",
            "hub_revision": "a" * 40,
            "sha256": None,
            "sha256_status": "UNKNOWN_NOT_READ_BY_THIS_PRODUCER",
        })

    def test_immutable_revision_drift_still_rejects_without_effects(self):
        artifact, result, body = self.prepare(immutable=True)
        result["hub_revision_before"] = "b" * 40
        api = mock.Mock()
        with mock.patch.object(bindings, "hf_hub_download") as download:
            with self.assertRaisesRegex(bindings.BindingError, "changed after preparation"):
                bindings.publish_prepared(
                    api, artifact, result, body, source_revision="c" * 40, token="synthetic"
                )
        api.upload_file.assert_not_called()
        download.assert_not_called()
        self.assertFalse(result["generated_binding_uploaded"])

    def test_generated_upload_flags_follow_successful_exact_byte_readback(self):
        artifact, result, body = self.prepare()
        api = mock.Mock()
        api.model_info.return_value = _publication_parent(artifact, "model.safetensors")
        api.upload_file.return_value = SimpleNamespace(oid="d" * 40)
        with (
            mock.patch.object(bindings, "hf_hub_download", return_value="synthetic-unopened") as download,
            mock.patch.object(Path, "read_bytes", return_value=body),
        ):
            observed = bindings.publish_prepared(
                api, artifact, result, body, source_revision="c" * 40, token="synthetic"
            )
        self.assertTrue(observed["generated_binding_uploaded"])
        self.assertTrue(observed["generated_binding_exact_byte_readback_verified"])
        self.assertEqual(observed["generated_binding_hub_revision"], "d" * 40)
        self.assertEqual(download.call_args.kwargs["revision"], "d" * 40)
        self.assertEqual(api.upload_file.call_args.kwargs["path_or_fileobj"].getvalue(), body)
        self.assertIsNone(observed["preserved_publication"])

    def test_readback_mismatch_retains_upload_effect_without_verification(self):
        artifact, result, body = self.prepare()
        api = mock.Mock()
        api.model_info.return_value = _publication_parent(artifact, "model.safetensors")
        api.upload_file.return_value = SimpleNamespace(oid="d" * 40)
        with (
            mock.patch.object(bindings, "hf_hub_download", return_value="synthetic-unopened"),
            mock.patch.object(Path, "read_bytes", return_value=b"different synthetic bytes"),
        ):
            with self.assertRaisesRegex(bindings.BindingError, "publication readback mismatch"):
                bindings.publish_prepared(
                    api, artifact, result, body, source_revision="c" * 40, token="synthetic"
                )
        self.assertTrue(result["generated_binding_uploaded"])
        self.assertFalse(result["generated_binding_exact_byte_readback_verified"])
        self.assertEqual(result["generated_binding_hub_revision"], "d" * 40)

    def test_upload_exception_leaves_outcome_unknown_not_no_effect(self):
        artifact, result, body = self.prepare()
        api = mock.Mock()
        api.model_info.return_value = _publication_parent(artifact, "model.safetensors")
        api.upload_file.side_effect = RuntimeError("ambiguous synthetic transport failure")
        with mock.patch.object(bindings, "hf_hub_download") as download:
            with self.assertRaisesRegex(RuntimeError, "ambiguous synthetic"):
                bindings.publish_prepared(
                    api, artifact, result, body, source_revision="c" * 40, token="synthetic"
                )
        download.assert_not_called()
        self.assertIsNone(result["generated_binding_uploaded"])
        self.assertFalse(result["generated_binding_exact_byte_readback_verified"])
        self.assertIsNone(result["generated_binding_hub_revision"])

    def test_release_identity_is_deterministic_and_embedded(self):
        first_artifact, first_result, first_body = self.prepare()
        second_artifact, second_result, second_body = self.prepare()
        self.assertEqual(first_artifact, second_artifact)
        self.assertEqual(first_body, second_body)
        self.assertEqual(first_result["release_id"], second_result["release_id"])
        self.assertRegex(first_result["release_id"], r"^[0-9a-f]{64}$")
        self.assertEqual(
            json.loads(first_body)["release_id"], first_result["release_id"]
        )

    def test_incomplete_or_unrelated_parent_cannot_authorize_an_upload(self):
        artifact, result, body = self.prepare()
        artifact["required_hub_files"] = ["model.safetensors"]
        parent = _publication_parent(artifact, "model.safetensors")
        for label, fields in (
            ("wrong revision", {"sha": "b" * 40}),
            ("wrong repository", {"id": "SZLHOLDINGS/other"}),
            ("unknown inventory", {"siblings": None}),
            ("incomplete inventory", {"siblings": [SimpleNamespace(rfilename="README.md")]}),
            ("unnamed file", {"siblings": [*parent.siblings, SimpleNamespace()]}),
            ("duplicate file", {"siblings": parent.siblings * 2}),
        ):
            with self.subTest(label=label):
                api = mock.Mock()
                api.model_info.return_value = SimpleNamespace(**{**vars(parent), **fields})
                api.upload_file.side_effect = AssertionError("unverified parent was written")
                with mock.patch.object(bindings, "hf_hub_download") as download:
                    with self.assertRaisesRegex(bindings.BindingError, "publication parent"):
                        bindings.publish_prepared(
                            api, artifact, result.copy(), body,
                            source_revision="c" * 40, token="synthetic",
                        )
                api.upload_file.assert_not_called()
                download.assert_not_called()

    def test_identical_existing_publication_is_idempotent_no_write_retry(self):
        artifact, result, body = self.prepare()
        api = mock.Mock()
        api.model_info.return_value = _publication_parent(artifact, "publication.json")
        with (
            mock.patch.object(
                bindings, "hf_hub_download", return_value="existing-publication"
            ) as download,
            mock.patch.object(Path, "read_bytes", return_value=body),
        ):
            observed = bindings.publish_prepared(
                api, artifact, result, body,
                source_revision="c" * 40, token="synthetic",
            )
        api.upload_file.assert_not_called()
        self.assertFalse(observed["generated_binding_uploaded"])
        self.assertTrue(observed["generated_binding_exact_byte_readback_verified"])
        self.assertEqual(observed["hub_revision_after"], "a" * 40)
        self.assertEqual(download.call_args.kwargs["revision"], "a" * 40)

    def test_same_release_identity_with_stable_content_mismatch_fails_closed(self):
        artifact, result, body = self.prepare()
        observed = json.loads(body)
        observed["source"]["revision"] = "0" * 40
        existing = bindings.canonical_json(observed).encode("utf-8")
        api = mock.Mock()
        api.model_info.return_value = _publication_parent(artifact, "publication.json")
        with (
            mock.patch.object(
                bindings, "hf_hub_download", return_value="existing-publication"
            ),
            mock.patch.object(Path, "read_bytes", return_value=existing),
        ):
            with self.assertRaisesRegex(
                bindings.BindingError, "release identity .* content mismatch"
            ):
                bindings.publish_prepared(
                    api, artifact, result, body,
                    source_revision="c" * 40, token="synthetic",
                )
        api.upload_file.assert_not_called()

    def test_volatile_readback_differences_are_publication_lag(self):
        artifact, result, body = self.prepare()
        observed = json.loads(body)
        observed["observed_hub_revision_before_binding"] = "b" * 40
        existing = bindings.canonical_json(observed).encode("utf-8")
        api = mock.Mock()
        api.model_info.return_value = _publication_parent(artifact, "publication.json")
        with (
            mock.patch.object(
                bindings, "hf_hub_download", return_value="existing-publication"
            ),
            mock.patch.object(Path, "read_bytes", return_value=existing),
        ):
            lag = bindings.publish_prepared(
                api, artifact, result, body,
                source_revision="c" * 40, token="synthetic",
            )
        api.upload_file.assert_not_called()
        self.assertEqual(lag["status"], "PUBLICATION_LAG")
        self.assertFalse(lag["generated_binding_uploaded"])
        self.assertFalse(lag["generated_binding_exact_byte_readback_verified"])
        self.assertTrue(lag["release_identity_readback_verified"])
        self.assertEqual(
            lag["publication_differences"],
            [{
                "field": "observed_hub_revision_before_binding",
                "existing": "b" * 40,
                "intended": "a" * 40,
            }],
        )

    def test_different_release_identity_conflicts_without_overwrite(self):
        artifact, result, body = self.prepare()
        existing = json.dumps(
            {"schema": "szl.hf-model-source-binding/v2", "release_id": "f" * 64}
        ).encode("utf-8")
        api = mock.Mock()
        api.model_info.return_value = _publication_parent(artifact, "publication.json")
        with (
            mock.patch.object(
                bindings, "hf_hub_download", return_value="existing-publication"
            ),
            mock.patch.object(Path, "read_bytes", return_value=existing),
        ):
            with self.assertRaisesRegex(
                bindings.BindingError, "release identity conflict"
            ):
                bindings.publish_prepared(
                    api, artifact, result, body,
                    source_revision="c" * 40, token="synthetic",
                )
        api.upload_file.assert_not_called()

    def test_versioned_successor_preserves_legacy_and_retries_at_the_same_path(self):
        artifact, result, body = self.prepare()
        artifact["binding_mode"] = "PUBLISH_VERSIONED_BINDING"
        path = f"bindings/{result['release_id']}/publication.json"
        files = {"publication.json": b'{"release":"historical"}'}
        api = mock.Mock()
        api.model_info.side_effect = lambda *args, revision, **kw: _publication_parent(
            artifact, *files, revision=revision
        )

        def upload(**kwargs):
            self.assertEqual(kwargs["parent_commit"], "a" * 40)
            self.assertEqual(kwargs["path_in_repo"], path)
            files[path] = kwargs["path_or_fileobj"].getvalue()
            return SimpleNamespace(oid="d" * 40)

        def download(repo_id, filename, *, revision, **kwargs):
            self.assertEqual(filename, path)
            self.assertEqual(revision, "d" * 40)
            return local_path

        api.upload_file.side_effect = upload
        with tempfile.TemporaryDirectory() as temp:
            local_path = Path(temp) / "readback"
            local_path.write_bytes(body)
            with mock.patch.object(bindings, "hf_hub_download", side_effect=download):
                initial = bindings.publish_prepared(
                    api, artifact, result.copy(), body, source_revision="c" * 40, token="test"
                )
                retry = bindings.publish_prepared(
                    api, artifact, {**result, "hub_revision_before": "d" * 40}, body,
                    source_revision="c" * 40, token="test",
                )
        api.upload_file.assert_called_once()
        self.assertEqual(files, {"publication.json": b'{"release":"historical"}', path: body})
        self.assertEqual(initial["generated_binding_path"], path)
        self.assertTrue(initial["generated_binding_exact_byte_readback_verified"])
        self.assertFalse(retry["generated_binding_uploaded"])
        self.assertTrue(retry["release_identity_readback_verified"])

    def test_upload_requires_a_commit_pinned_readback(self):
        artifact, result, body = self.prepare()
        artifact["binding_mode"] = "PUBLISH_VERSIONED_BINDING"
        api = mock.Mock()
        api.model_info.return_value = _publication_parent(artifact, "publication.json")
        api.upload_file.return_value = SimpleNamespace(oid=None)
        with (
            mock.patch.object(bindings, "hf_hub_download") as download,
            self.assertRaisesRegex(bindings.BindingError, "upload returned no exact commit"),
        ):
            bindings.publish_prepared(api, artifact, result, body, source_revision="c" * 40, token="test")
        api.model_info.assert_called_once()
        download.assert_not_called()
        self.assertTrue(result["generated_binding_uploaded"])
        self.assertFalse(result["generated_binding_exact_byte_readback_verified"])

    def test_versioned_path_conflict_is_never_overwritten(self):
        artifact, result, body = self.prepare()
        artifact["binding_mode"] = "PUBLISH_VERSIONED_BINDING"
        path = f"bindings/{result['release_id']}/publication.json"
        api = mock.Mock()
        api.model_info.return_value = _publication_parent(artifact, path)
        with (
            mock.patch.object(bindings, "hf_hub_download", return_value="unused") as download,
            mock.patch.object(Path, "read_bytes", return_value=b'{"release_id":"other"}'),
            self.assertRaisesRegex(bindings.BindingError, "release identity conflict"),
        ):
            bindings.publish_prepared(api, artifact, result, body, source_revision="c" * 40, token="test")
        self.assertEqual(download.call_args.args[1], path)
        api.upload_file.assert_not_called()

    def test_generated_upload_requires_release_identity(self):
        artifact, result, body = self.prepare()
        result.pop("release_id")
        api = mock.Mock()
        with self.assertRaisesRegex(
            bindings.BindingError, "valid release identity"
        ):
            bindings.publish_prepared(
                api, artifact, result, body,
                source_revision="c" * 40, token="synthetic",
            )
        api.model_info.assert_not_called()
        api.upload_file.assert_not_called()

    def test_main_propagates_publication_status_and_exit_code(self):
        argv = [
            "--contract", "contract.json",
            "--report", "report.json",
            "--source-revision", "c" * 40,
            "--publish",
        ]
        for status, expected_exit in (
            ("PUBLICATION_LAG", 1),
            ("PUBLISHED_AND_IMMUTABLE_RELEASES_VERIFIED", 0),
        ):
            with (
                self.subTest(status=status),
                mock.patch.dict(os.environ, {"HF_TOKEN": "synthetic"}),
                mock.patch.object(bindings, "run", return_value={"status": status}) as run,
                mock.patch("sys.stdout", new_callable=io.StringIO) as stdout,
            ):
                self.assertEqual(bindings.main(argv), expected_exit)
                run.assert_called_once_with(
                    contract_path=Path("contract.json"),
                    report_path=Path("report.json"),
                    source_revision="c" * 40,
                    publish=True,
                    token="synthetic",
                    expected_runtime_source_revision=None,
                )
                self.assertEqual(json.loads(stdout.getvalue()), {"status": status})


if __name__ == "__main__":
    unittest.main()

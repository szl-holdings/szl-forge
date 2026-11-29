#!/usr/bin/env python3

from __future__ import annotations

import copy
from contextlib import redirect_stdout
import hashlib
import io
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import verify_model_portfolio as verifier


class PortfolioContractTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.document = json.loads(
            verifier.DEFAULT_PORTFOLIO.read_text(encoding="utf-8")
        )

    def test_curated_portfolio_names_each_declared_repository_once(self) -> None:
        repo_ids = verifier.validate_portfolio(self.document)
        self.assertEqual(16, len(repo_ids))
        self.assertEqual(16, len(set(repo_ids)))

    def test_canonical_kernel_sources_preserve_existing_maturity(self) -> None:
        expected = {
            "SZLHOLDINGS/szl-blocked": (
                "https://github.com/szl-holdings/szl-blocked", "SOURCE_UNBOUND"
            ),
            "SZLHOLDINGS/szl-govsign": (
                "https://github.com/szl-holdings/szl-govsign", "SOURCE_UNBOUND"
            ),
            "SZLHOLDINGS/szl-provctl": (
                "https://github.com/szl-holdings/szl-provctl", "SOURCE_UNBOUND"
            ),
            "SZLHOLDINGS/szl-invariants": (
                "https://github.com/szl-holdings/szl-invariants", "SOFTWARE_ARTIFACT"
            ),
            "SZLHOLDINGS/szl-kernels": (
                "https://github.com/szl-holdings/szl-kernels", "SOFTWARE_ARTIFACT"
            ),
            "SZLHOLDINGS/szl-ouroboros": (
                "https://github.com/szl-holdings/szl-ouroboros", "SOFTWARE_ARTIFACT"
            ),
        }
        artifacts = {item["repo_id"]: item for item in self.document["artifacts"]}
        for repo_id, (source, maturity) in expected.items():
            with self.subTest(repo_id=repo_id):
                item = artifacts[repo_id]
                self.assertEqual(source, item["github_source"])
                self.assertEqual(maturity, item["maturity"])
                self.assertEqual("software_kernel", item["kind"])
                self.assertIs(item["autonomy_eligible"], False)

    def test_forge_lab_renders_the_exact_canonical_portfolio(self) -> None:
        self.assertEqual(
            verifier.DEFAULT_PORTFOLIO.read_bytes(),
            (
                verifier.ROOT
                / "spaces"
                / "szl-forge-lab"
                / "model_portfolio.json"
            ).read_bytes(),
        )
        index = (
            verifier.ROOT / "spaces" / "szl-forge-lab" / "index.html"
        ).read_text(encoding="utf-8")
        self.assertIn("MODEL / KERNEL PORTFOLIO", index)
        self.assertIn("model_portfolio.json", index)

    def test_only_true_artifacts_are_typed_as_weighted(self) -> None:
        weighted = {
            item["repo_id"]
            for item in self.document["artifacts"]
            if item["kind"] != "software_kernel"
        }
        self.assertEqual(
            {
                "SZLHOLDINGS/SZL-Forge-1.5B-ReceiptAgent",
                "SZLHOLDINGS/szl-receiptagent-qwen35-0.8b-v2",
                "SZLHOLDINGS/SZL-Khipu-1.5B",
                "SZLHOLDINGS/SZL-Khipu-1.5B-GGUF",
                "SZLHOLDINGS/a11oy-v19-substrate",
            },
            weighted,
        )

    def test_adapter_candidate_requires_pins_and_cannot_promote(self) -> None:
        candidate = next(item for item in self.document["artifacts"] if item["kind"] == "adapter_candidate")
        self.assertEqual("SZLHOLDINGS/a11oy-v19-substrate", candidate["repo_id"])
        for invalid in (
            {"hub_revision": None}, {"expected_weight_sha256": {}}, {"publication_eligible": True},
            {"autonomy_eligible": True}, {"maturity": "MEASURED_LIMITED"}, {"required_files": []},
            {"expected_weight_sha256": {"model.safetensors": "a" * 64}},
        ):
            with self.subTest(invalid=invalid), self.assertRaises(verifier.PortfolioError):
                verifier.validate_portfolio({**self.document, "artifacts": [{**candidate, **invalid}]})

    def test_qwen35_release_pins_hub_revision_and_weight_digest(self) -> None:
        item = next(
            entry
            for entry in self.document["artifacts"]
            if entry["repo_id"]
            == "SZLHOLDINGS/szl-receiptagent-qwen35-0.8b-v2"
        )
        self.assertEqual(40, len(item["hub_revision"]))
        self.assertEqual(
            {
                "adapter_model.safetensors": (
                    "885fc29fcb4cf55c280dc085fdb0a40f40d6b946"
                    "fee400dd5e4ed3459fe6334f"
                )
            },
            item["expected_weight_sha256"],
        )

    def test_no_artifact_is_marked_autonomy_eligible(self) -> None:
        self.assertTrue(
            all(item["autonomy_eligible"] is False for item in self.document["artifacts"])
        )

    def test_validator_refuses_duplicate_repositories(self) -> None:
        changed = copy.deepcopy(self.document)
        changed["artifacts"].append(copy.deepcopy(changed["artifacts"][0]))
        with self.assertRaises(verifier.PortfolioError):
            verifier.validate_portfolio(changed)

    def test_validator_refuses_unreviewed_autonomy_promotion(self) -> None:
        changed = copy.deepcopy(self.document)
        changed["artifacts"][0]["autonomy_eligible"] = True
        with self.assertRaises(verifier.PortfolioError):
            verifier.validate_portfolio(changed)

    def test_live_audit_fails_closed_on_revision_or_weight_drift(self) -> None:
        artifact = {
            "repo_id": "SZLHOLDINGS/pinned-test",
            "kind": "trained_model",
            "maturity": "MEASURED_PUBLISHED_LIMITED",
            "autonomy_eligible": False,
            "hub_revision": "a" * 40,
            "expected_weight_sha256": {
                "adapter_model.safetensors": "b" * 64,
            },
            "required_files": ["adapter_model.safetensors"],
            "github_source": "https://github.com/szl-holdings/szl-forge",
        }
        info = SimpleNamespace(
            sha="c" * 40,
            card_data=SimpleNamespace(license="apache-2.0"),
            downloads=0,
            siblings=[
                SimpleNamespace(
                    rfilename="adapter_model.safetensors",
                    size=100,
                    lfs={"sha256": "d" * 64},
                )
            ],
        )
        api = mock.Mock()
        api.model_info.return_value = info
        result = verifier.audit_live_artifact(
            artifact,
            api=api,
            weight_extensions=(".safetensors",),
        )
        self.assertFalse(result["ok"])
        self.assertTrue(
            any("differs from pin" in error for error in result["errors"])
        )
        api.model_info.assert_called_once_with(
            artifact["repo_id"],
            files_metadata=True,
            revision=artifact["hub_revision"],
        )

    def test_local_signed_receipts_and_dataset_hashes_verify(self) -> None:
        for relative in ("receiptagent", "khipu"):
            with self.subTest(relative=relative):
                evidence = verifier.verify_signed_receipts(verifier.ROOT / relative)
                self.assertEqual(
                    "DECLARED_KEY_SIGNATURES_VALID", evidence["status"]
                )
                self.assertFalse(evidence["weights_hash_recomputed"])

    def test_receipt_hashes_use_committed_bytes_on_windows(self) -> None:
        path = verifier.ROOT / "receiptagent" / "train.jsonl"
        self.assertEqual(
            "775e25b526a96d1486e80aae048f731bdad02a0d94ea76144593e115802fa24f",
            verifier.sha256_source(path),
        )

    def test_live_receipt_parity_uses_committed_bytes(self) -> None:
        artifact = {
            "repo_id": "SZLHOLDINGS/test-software-kernel",
            "kind": "software_kernel",
            "maturity": "SOFTWARE_ARTIFACT",
            "local_receipt_dir": "receiptagent",
            "required_files": [],
            "github_source": "https://github.com/szl-holdings/szl-forge",
        }
        info = SimpleNamespace(
            sha="a" * 40,
            card_data=SimpleNamespace(license="apache-2.0"),
            downloads=0,
            siblings=[],
        )
        api = mock.Mock()
        api.model_info.return_value = info
        with tempfile.TemporaryDirectory() as directory:
            remote_files = {}
            for name in verifier.RECEIPT_FILES:
                data = subprocess.check_output(
                    ["git", "show", f"HEAD:receiptagent/{name}"],
                    cwd=verifier.ROOT,
                )
                path = Path(directory) / name
                path.write_bytes(data)
                remote_files[name] = str(path)

            def download(*, filename, **_):
                return remote_files[filename]

            with mock.patch(
                "huggingface_hub.hf_hub_download",
                side_effect=download,
            ):
                result = verifier.audit_live_artifact(
                    artifact,
                    api=api,
                    weight_extensions=(".safetensors",),
                )
        self.assertTrue(result["ok"])
        self.assertTrue(
            all(item["matched"] for item in result["receipt_parity"].values())
        )

    def test_khipu_limit_is_encoded_from_signed_counts(self) -> None:
        evidence = verifier.verify_signed_receipts(verifier.ROOT / "khipu")
        self.assertEqual(2, evidence["abstainCorrect"])
        self.assertEqual(6, evidence["abstainTotal"])
        item = next(
            entry
            for entry in self.document["artifacts"]
            if entry["repo_id"] == "SZLHOLDINGS/SZL-Khipu-1.5B"
        )
        self.assertFalse(item["autonomy_eligible"])
        self.assertIn("2/6", " ".join(item["limitations"]))

    def test_khipu_quickstart_is_pinned_and_read_only(self) -> None:
        card = (verifier.ROOT / "khipu" / "HF_MODEL_CARD.md").read_text(
            encoding="utf-8"
        )
        requirements = (
            verifier.ROOT / "khipu" / "requirements-verify.txt"
        ).read_text(encoding="utf-8")
        self.assertEqual(requirements.splitlines(), ["cryptography==50.0.0"])
        self.assertIn("python tools/verify_model_portfolio.py --offline", card)
        self.assertNotIn("python khipu/eval_khipu.py --help", card)
        self.assertNotIn("python khipu/sanity_gate.py", card)


class EstateReconciliationTests(unittest.TestCase):
    """Synthetic inventory arrays are observations, not an HF scope receipt."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.document = json.loads(
            verifier.DEFAULT_PORTFOLIO.read_text(encoding="utf-8")
        )

    @staticmethod
    def row(
        repo_id: str,
        *,
        revision: str = "a" * 40,
        private: bool = False,
        repo_type: str = "model",
    ) -> dict:
        return {
            "id": repo_id,
            "type": repo_type,
            "owner": repo_id.split("/", 1)[0],
            "private": private,
            "sha": revision,
            "files_coverage": "LISTED",
            "files_revision": revision,
        }

    def test_extra_public_model_is_unreviewed_without_qualifying_scope(self) -> None:
        curated_id = self.document["artifacts"][0]["repo_id"]
        snapshot = [
            self.row(curated_id),
            self.row("SZLHOLDINGS/unreviewed-research-model"),
            self.row("SZLHOLDINGS/other-repo", repo_type="dataset"),
            self.row("betterwithage/other-model"),
        ]
        result = verifier.reconcile_estate_snapshot(self.document, snapshot)
        self.assertEqual("UNKNOWN", result["scope_completeness"])
        self.assertEqual(2, result["counts"]["observed_public_models"])
        self.assertEqual(1, result["counts"]["curated_overlapping"])
        self.assertEqual(1, result["counts"]["unreviewed_observed_public_models"])
        self.assertEqual(15, result["counts"]["curated_not_observed"])
        self.assertEqual(
            "SZLHOLDINGS/unreviewed-research-model",
            result["unreviewed_observed_public_models"][0]["repo_id"],
        )
        self.assertIn("not observed does not mean absent", result["scope_reason"])
        self.assertNotIn(
            self.document["artifacts"][1]["repo_id"], json.dumps(result)
        )
        self.assertIn("visibility was not observed", result["curated_not_observed_visibility"])
        self.assertTrue(verifier.build_report(self.document, live=False)["ok"])

    def test_newer_observed_revision_does_not_invalidate_immutable_pin(self) -> None:
        document = copy.deepcopy(self.document)
        artifact = document["artifacts"][0]
        artifact["hub_revision"] = "a" * 40
        result = verifier.reconcile_estate_snapshot(
            document, [self.row(artifact["repo_id"], revision="b" * 40)]
        )
        self.assertEqual(
            "OBSERVED_REVISION_DIFFERS_FROM_PIN_AT_SNAPSHOT",
            result["pin_relationship"],
        )
        self.assertEqual(1, result["counts"]["observed_revision_differs_from_pin"])
        self.assertEqual(
            {
                "repo_id": artifact["repo_id"],
                "pinned_revision": "a" * 40,
                "observed_revision": "b" * 40,
            },
            result["observed_revision_differs_from_pin"][0],
        )
        self.assertEqual("UNKNOWN", result["scope_completeness"])
        self.assertIn("not evidence of release drift", result["pin_relationship_note"])
        self.assertTrue(verifier.build_report(document, live=False)["ok"])

    def test_private_model_identifiers_never_enter_public_report(self) -> None:
        private_id = "SZLHOLDINGS/private-evidence-secret"
        document = copy.deepcopy(self.document)
        document["artifacts"][0]["repo_id"] = private_id
        snapshot = [
            self.row(private_id, private=True),
            self.row("SZLHOLDINGS/public-observation"),
        ]
        result = verifier.reconcile_estate_snapshot(document, snapshot)
        self.assertNotIn(private_id, json.dumps(result))
        self.assertEqual(1, result["counts"]["observed_public_models"])
        self.assertEqual(0, result["counts"]["curated_overlapping"])
        self.assertEqual(1, result["counts"]["curated_known_private_excluded"])

    def test_duplicate_and_malformed_snapshots_fail_without_leaking_ids(self) -> None:
        private_id = "SZLHOLDINGS/private-evidence-secret"
        private_row = self.row(private_id, private=True)
        cases = (
            [private_row, copy.deepcopy(private_row)],
            {"repositories": [private_row]},
            [None],
            [{**private_row, "sha": "main"}],
            [{**private_row, "files_revision": "b" * 40}],
            [{**private_row, "private": "false"}],
        )
        for snapshot in cases:
            with self.subTest(snapshot=snapshot):
                with self.assertRaises(verifier.PortfolioError) as caught:
                    verifier.reconcile_estate_snapshot(self.document, snapshot)
                self.assertNotIn(private_id, str(caught.exception))

    def test_census_name_grammar_rejects_malformed_public_ids(self) -> None:
        bad_ids = (
            "SZLHOLDINGS/?fake",
            "SZLHOLDINGS/a..b",
            "SZLHOLDINGS/a.",
            "SZLHOLDINGS/a-",
            "SZLHOLDINGS/.foo",
            "SZLHOLDINGS/-foo",
            "SZLHOLDINGS/a--b",
            "SZLHOLDINGS/model.git",
            "SZLHOLDINGS/" + "x" * 97,
            "SZLHOLDINGS/a\u200bb",
            "SZL?HOLDINGS/model",
        )
        for bad_id in bad_ids:
            with self.subTest(bad_id=bad_id):
                with self.assertRaises(verifier.PortfolioError) as caught:
                    verifier.reconcile_estate_snapshot(
                        self.document, [self.row(bad_id)]
                    )
                self.assertNotIn(bad_id, str(caught.exception))

    def test_coverage_label_is_not_file_path_evidence(self) -> None:
        result = verifier.reconcile_estate_snapshot(
            self.document, [self.row(self.document["artifacts"][0]["repo_id"])]
        )
        self.assertIn("Caller-supplied", result["evidence_boundary"])
        self.assertIn("no file-path or file-byte validation", result["evidence_boundary"])
        self.assertNotIn("listed file paths", result["evidence_boundary"])
        self.assertEqual(
            "LISTED",
            result["observed_public_models"][0]["caller_reported_files_coverage"],
        )
        self.assertNotIn("files_coverage", result["observed_public_models"][0])

    def test_raw_json_duplicate_privacy_key_fails_before_reconciliation(self) -> None:
        private_id = "SZLHOLDINGS/private-evidence-secret"
        with tempfile.TemporaryDirectory() as directory:
            snapshot_path = Path(directory) / "snapshot.json"
            snapshot_path.write_text(
                '[{"id":"' + private_id + '","type":"model",'
                '"owner":"SZLHOLDINGS","private":true,"private":false}]',
                encoding="utf-8",
            )
            with self.assertRaises(verifier.PortfolioError) as caught:
                verifier.read_estate_snapshot(snapshot_path)
        self.assertNotIn(private_id, str(caught.exception))

    def test_missing_private_named_path_is_redacted_in_cli_report(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            missing = Path(directory) / "private-evidence-secret" / "missing.json"
            command = [
                sys.executable,
                "-B",
                str(verifier.ROOT / "tools" / "verify_model_portfolio.py"),
                "--offline",
                "--estate-snapshot",
                str(missing),
            ]
            completed = subprocess.run(command, capture_output=True, text=True, check=False)
        self.assertEqual(1, completed.returncode)
        self.assertNotIn("private-evidence-secret", completed.stdout)
        self.assertIn("ESTATE_PORTFOLIO_VERIFICATION_FAILED", completed.stdout)

    def test_oversized_snapshot_fails_before_json_parse(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            snapshot_path = Path(directory) / "snapshot.json"
            snapshot_path.write_bytes(b"x" * (verifier.MAX_ESTATE_SNAPSHOT_BYTES + 1))
            with self.assertRaisesRegex(
                verifier.PortfolioError, "estate snapshot exceeds the size limit"
            ):
                verifier.read_estate_snapshot(snapshot_path)

    def test_optional_cli_does_not_change_catalog_ok_or_default_shape(self) -> None:
        public_id = "SZLHOLDINGS/unreviewed-research-model"
        curated_id = self.document["artifacts"][0]["repo_id"]
        with tempfile.TemporaryDirectory() as directory:
            snapshot_path = Path(directory) / "snapshot.json"
            snapshot_path.write_text(
                json.dumps([self.row(public_id), self.row(curated_id)]), encoding="utf-8"
            )
            command = [sys.executable, "-B", str(verifier.ROOT / "tools" / "verify_model_portfolio.py"), "--offline"]
            default = subprocess.run(command, capture_output=True, text=True, check=False)
            enriched = subprocess.run(
                [*command, "--estate-snapshot", str(snapshot_path)],
                capture_output=True,
                text=True,
                check=False,
            )
        self.assertEqual(0, default.returncode, default.stderr)
        self.assertEqual(0, enriched.returncode, enriched.stderr)
        default_report = json.loads(default.stdout)
        enriched_report = json.loads(enriched.stdout)
        self.assertNotIn("estate_reconciliation", default_report)
        self.assertTrue(enriched_report["ok"])
        self.assertEqual("OBSERVED_PUBLIC_CURATED_SUBSET", enriched_report["catalog_scope"])
        self.assertEqual(1, enriched_report["portfolio_size"])
        self.assertEqual(16, enriched_report["curated_catalog_count"])
        self.assertEqual(15, enriched_report["curated_skipped_count"])
        self.assertEqual(
            64, len(enriched_report["estate_reconciliation"]["snapshot_sha256"])
        )
        self.assertEqual(
            public_id,
            enriched_report["estate_reconciliation"][
                "unreviewed_observed_public_models"
            ][0]["repo_id"],
        )

    def test_snapshot_mode_redacts_private_curated_id_in_stdout_and_report(self) -> None:
        private_id = "SZLHOLDINGS/private-evidence-secret"
        document = copy.deepcopy(self.document)
        document["artifacts"] = document["artifacts"][:2]
        document["artifacts"][0]["repo_id"] = private_id
        document["artifacts"][0]["local_receipt_dir"] = "private-evidence-secret"
        document["artifacts"][1].pop("local_receipt_dir", None)
        public_id = document["artifacts"][1]["repo_id"]
        with tempfile.TemporaryDirectory() as directory:
            portfolio_path = Path(directory) / "portfolio.json"
            snapshot_path = Path(directory) / "snapshot.json"
            report_path = Path(directory) / "report.json"
            portfolio_path.write_text(json.dumps(document), encoding="utf-8")
            snapshot_path.write_text(
                json.dumps([self.row(private_id, private=True), self.row(public_id)]),
                encoding="utf-8",
            )
            command = [
                sys.executable, "-B", str(verifier.ROOT / "tools" / "verify_model_portfolio.py"),
                "--offline", "--portfolio", str(portfolio_path),
                "--estate-snapshot", str(snapshot_path), "--report", str(report_path),
            ]
            completed = subprocess.run(command, capture_output=True, text=True, check=False)
            report_text = report_path.read_text(encoding="utf-8")
        self.assertEqual(0, completed.returncode, completed.stdout)
        self.assertNotIn(private_id, completed.stdout)
        self.assertNotIn(private_id, report_text)
        report = json.loads(report_text)
        self.assertEqual(1, report["portfolio_size"])
        self.assertEqual(2, report["curated_catalog_count"])
        self.assertEqual(1, report["curated_skipped_count"])
        self.assertEqual(1, report["estate_reconciliation"]["counts"]["curated_known_private_excluded"])

    def test_snapshot_mode_restricts_live_build_to_observed_public_subset(self) -> None:
        private_id = "SZLHOLDINGS/private-evidence-secret"
        document = copy.deepcopy(self.document)
        document["artifacts"] = document["artifacts"][:2]
        document["artifacts"][0]["repo_id"] = private_id
        public_id = document["artifacts"][1]["repo_id"]
        seen: list[str] = []

        def fake_build(public_document: dict, *, live: bool) -> dict:
            self.assertTrue(live)
            seen.extend(item["repo_id"] for item in public_document["artifacts"])
            return {"ok": True, "portfolio_size": len(seen), "live_artifacts": []}

        with tempfile.TemporaryDirectory() as directory:
            portfolio_path = Path(directory) / "portfolio.json"
            snapshot_path = Path(directory) / "snapshot.json"
            portfolio_path.write_text(json.dumps(document), encoding="utf-8")
            snapshot_path.write_text(
                json.dumps([self.row(private_id, private=True), self.row(public_id)]),
                encoding="utf-8",
            )
            output = io.StringIO()
            with mock.patch.object(verifier, "build_report", side_effect=fake_build), \
                 mock.patch.object(sys, "argv", [
                     "verify_model_portfolio.py", "--live", "--portfolio", str(portfolio_path),
                     "--estate-snapshot", str(snapshot_path),
                 ]), redirect_stdout(output):
                self.assertEqual(0, verifier.main())
        self.assertEqual([public_id], seen)
        self.assertNotIn(private_id, output.getvalue())

    def test_snapshot_mode_private_only_or_bad_portfolio_fails_without_id(self) -> None:
        private_id = "SZLHOLDINGS/private-evidence-secret"
        document = copy.deepcopy(self.document)
        document["artifacts"] = document["artifacts"][:1]
        document["artifacts"][0]["repo_id"] = private_id
        with tempfile.TemporaryDirectory() as directory:
            portfolio_path = Path(directory) / "portfolio.json"
            snapshot_path = Path(directory) / "snapshot.json"
            portfolio_path.write_text(json.dumps(document), encoding="utf-8")
            snapshot_path.write_text(json.dumps([self.row(private_id, private=True)]), encoding="utf-8")
            command = [
                sys.executable, "-B", str(verifier.ROOT / "tools" / "verify_model_portfolio.py"),
                "--offline", "--portfolio", str(portfolio_path),
                "--estate-snapshot", str(snapshot_path),
            ]
            private_only = subprocess.run(command, capture_output=True, text=True, check=False)
            document["artifacts"][0]["hub_revision"] = "not-a-revision"
            portfolio_path.write_text(json.dumps(document), encoding="utf-8")
            malformed = subprocess.run(command, capture_output=True, text=True, check=False)
        for completed in (private_only, malformed):
            self.assertEqual(1, completed.returncode)
            self.assertNotIn(private_id, completed.stdout)
            self.assertIn("ESTATE_PORTFOLIO_VERIFICATION_FAILED", completed.stdout)


class PortfolioArtifactMetadataTests(unittest.TestCase):
    def audit_sizes(self, sizes, *, maximum=None, kind="trained_model"):
        artifact = {
            "repo_id": "SZLHOLDINGS/synthetic-metadata",
            "kind": kind,
            "maturity": "RESEARCH_ONLY",
            "hub_revision": "a" * 40,
            "required_files": [],
            "github_source": "https://github.com/szl-holdings/szl-forge",
        }
        if maximum is not None:
            artifact["max_total_weight_bytes"] = maximum
        info = SimpleNamespace(
            sha="a" * 40,
            card_data=SimpleNamespace(license="apache-2.0"),
            downloads=0,
            siblings=[
                SimpleNamespace(rfilename=f"weight-{index}.safetensors", size=size, lfs=None)
                for index, size in enumerate(sizes)
            ],
        )
        api = mock.Mock()
        api.model_info.return_value = info
        with (
            mock.patch("socket.create_connection", side_effect=AssertionError("network forbidden")),
            mock.patch("socket.socket.connect", side_effect=AssertionError("network forbidden")),
            mock.patch("huggingface_hub.hf_hub_download") as download,
        ):
            result = verifier.audit_live_artifact(
                artifact, api=api, weight_extensions=(".safetensors",)
            )
        download.assert_not_called()
        api.model_info.assert_called_once_with(
            artifact["repo_id"], files_metadata=True, revision="a" * 40
        )
        return result

    def test_unknown_weight_size_remains_unknown_and_fails_closed(self):
        for sizes in ([None], [10, None]):
            with self.subTest(sizes=sizes):
                result = self.audit_sizes(sizes, maximum=100)
                self.assertFalse(result["ok"])
                self.assertIsNone(result["total_weight_bytes"])
                self.assertTrue(any("size is unknown" in error for error in result["errors"]))
                self.assertIsNone(result["weight_files"][-1]["size"])

    def test_empty_weight_payload_cannot_pass_the_artifact_gate(self):
        for sizes in ([0], [0, 10]):
            with self.subTest(sizes=sizes):
                result = self.audit_sizes(sizes)
                self.assertFalse(result["ok"])
                self.assertTrue(any("empty weight artifact" in error for error in result["errors"]))

    def test_invalid_weight_sizes_do_not_become_byte_counts(self):
        for size in (-1, True, "100", 0.0):
            with self.subTest(size=size):
                result = self.audit_sizes([size])
                self.assertFalse(result["ok"])
                self.assertIsNone(result["total_weight_bytes"])
                self.assertTrue(any("invalid weight size" in error for error in result["errors"]))

    def test_known_sizes_keep_the_existing_total_budget_check(self):
        within = self.audit_sizes([3, 7], maximum=10)
        self.assertTrue(within["ok"])
        self.assertEqual(10, within["total_weight_bytes"])
        over = self.audit_sizes([3, 7], maximum=9)
        self.assertFalse(over["ok"])
        self.assertTrue(any("exceed declared maximum" in error for error in over["errors"]))

    def test_small_positive_file_is_not_declared_a_placeholder(self):
        result = self.audit_sizes([1], maximum=10)
        self.assertTrue(result["ok"])
        self.assertEqual(1, result["total_weight_bytes"])
        self.assertEqual([], result["warnings"])

    def test_adapter_candidate_refuses_missing_or_unpinned_payloads(self):
        missing = self.audit_sizes([], kind="adapter_candidate")
        self.assertFalse(missing["ok"])
        extra = self.audit_sizes([10], kind="adapter_candidate")
        self.assertFalse(extra["ok"])
        self.assertTrue(any("unpinned weight" in message for message in extra["errors"]))

    def test_software_kernel_classification_is_unchanged(self):
        empty = self.audit_sizes([], kind="software_kernel")
        self.assertTrue(empty["ok"])
        self.assertEqual("software_kernel", empty["kind"])
        self.assertEqual("RESEARCH_ONLY", empty["maturity"])
        self.assertEqual(0, empty["total_weight_bytes"])
        weighted = self.audit_sizes([10], kind="software_kernel")
        self.assertFalse(weighted["ok"])
        self.assertTrue(any("unexpectedly contains" in error for error in weighted["errors"]))

    def audit_receipts(self, *, resolved_revision, requested_pin=None):
        artifact = {
            "repo_id": "SZLHOLDINGS/synthetic-receipts",
            "kind": "software_kernel",
            "maturity": "RESEARCH_ONLY",
            "local_receipt_dir": "receipts",
            "required_files": [],
            "github_source": "https://github.com/szl-holdings/szl-forge",
        }
        if requested_pin is not None:
            artifact["hub_revision"] = requested_pin
        info = SimpleNamespace(
            sha=resolved_revision,
            card_data=SimpleNamespace(license="apache-2.0"),
            downloads=0,
            siblings=[],
        )
        api = mock.Mock()
        api.model_info.return_value = info
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            receipts = root / "receipts"
            receipts.mkdir()
            remote_files = {}
            for name in verifier.RECEIPT_FILES:
                path = receipts / name
                path.write_bytes(b"synthetic receipt parity fixture\n")
                remote_files[name] = str(path)

            def download(*, filename, revision, **kwargs):
                self.assertIn(filename, verifier.RECEIPT_FILES)
                self.assertEqual(resolved_revision, revision)
                self.assertEqual("model", kwargs["repo_type"])
                self.assertTrue(kwargs["force_download"])
                return remote_files[filename]

            with (
                mock.patch("socket.create_connection", side_effect=AssertionError("network forbidden")),
                mock.patch("socket.socket.connect", side_effect=AssertionError("network forbidden")),
                mock.patch.object(verifier, "ROOT", root),
                mock.patch.object(verifier, "sha256_source", side_effect=verifier.sha256_path),
                mock.patch("huggingface_hub.hf_hub_download", side_effect=download) as downloader,
            ):
                result = verifier.audit_live_artifact(
                    artifact, api=api, weight_extensions=(".safetensors",)
                )
                calls = list(downloader.call_args_list)
        expected_arguments = {"files_metadata": True}
        if requested_pin is not None:
            expected_arguments["revision"] = requested_pin
        api.model_info.assert_called_once_with(artifact["repo_id"], **expected_arguments)
        return result, calls

    def test_receipt_downloads_bind_the_valid_metadata_revision(self):
        for pin in (None, "a" * 40):
            with self.subTest(pin=pin):
                result, calls = self.audit_receipts(
                    resolved_revision="a" * 40, requested_pin=pin
                )
                self.assertTrue(result["ok"])
                self.assertEqual(len(verifier.RECEIPT_FILES), len(calls))
                for call in calls:
                    self.assertEqual("a" * 40, call.kwargs["revision"])
                    self.assertEqual("model", call.kwargs["repo_type"])
                self.assertTrue(all(item["matched"] for item in result["receipt_parity"].values()))

    def test_missing_or_invalid_revision_never_downloads_receipts(self):
        for revision in (None, "main", "a" * 39, "A" * 40, "g" * 40):
            with self.subTest(revision=revision):
                result, calls = self.audit_receipts(resolved_revision=revision)
                self.assertFalse(result["ok"])
                self.assertIsNone(result["receipt_parity"])
                self.assertEqual([], calls)
                self.assertTrue(any("exact resolved Hub revision" in error for error in result["errors"]))

    def test_stale_resolved_head_never_downloads_receipts(self):
        result, calls = self.audit_receipts(
            resolved_revision="b" * 40, requested_pin="a" * 40
        )
        self.assertFalse(result["ok"])
        self.assertIsNone(result["receipt_parity"])
        self.assertEqual([], calls)
        self.assertTrue(any("differs from pin" in error for error in result["errors"]))


class ArtifactCompletenessTests(unittest.TestCase):
    """Synthetic same-commit observations; no providers, payloads or loaders."""

    REVISION = "a" * 40

    def classify(self, paths, *, documents=None, headers=None, complete=True, sizes=None, revision=None):
        revision = self.REVISION if revision is None else revision
        files = [
            {"path": path, "revision": revision, "size": (sizes or {}).get(path, 8)}
            for path in paths
        ]
        return verifier.classify_artifact_completeness(
            revision=revision, inventory_complete=complete, files=files,
            json_observations=documents, gguf_header_observations=headers,
        )

    def parsed(self, data, *, revision=None):
        return {"revision": revision or self.REVISION, "state": "PARSED", "data": data}

    def model_documents(self, index=None):
        result = {"config.json": self.parsed({"model_type": "synthetic"})}
        if index is not None:
            result["model.safetensors.index.json"] = self.parsed({"weight_map": index})
        return result

    def test_complete_index_requires_every_referenced_shard(self):
        paths = ["config.json", "model.safetensors.index.json", "model-1.safetensors", "model-2.safetensors"]
        documents = self.model_documents({"a": "model-1.safetensors", "b": "model-2.safetensors", "c": "model-1.safetensors"})
        result = self.classify(paths, documents=documents)
        self.assertEqual("COMPLETE_STRUCTURE", result["status"])
        self.assertEqual(["model-1.safetensors", "model-2.safetensors"], result["packages"][0]["referenced_shards"])
        self.assertEqual("NOT_EVALUATED", result["artifact_validity"])
        missing = self.classify(paths[:-1], documents=documents)
        self.assertEqual("INCOMPLETE_STRUCTURE", missing["status"])
        self.assertIn({"code": "ABSENT_AT_COMPLETE_INVENTORY", "path": "model-2.safetensors"}, missing["packages"][0]["issues"])

    def test_incomplete_inventory_cannot_establish_absence(self):
        documents = self.model_documents({"a": "missing.safetensors"})
        for complete in (None, False):
            with self.subTest(complete=complete):
                result = self.classify(["config.json", "model.safetensors.index.json"], documents=documents, complete=complete)
                self.assertEqual("UNKNOWN_STRUCTURE", result["status"])
                self.assertIn({"code": "PRESENCE_UNKNOWN", "path": "missing.safetensors"}, result["packages"][0]["issues"])
                self.assertNotIn("ABSENT_AT_COMPLETE_INVENTORY", str(result))

    def test_nested_referenced_shards_do_not_create_an_unconfigured_variant(self):
        paths = ["config.json", "model.safetensors.index.json", "shards/model-1.safetensors"]
        documents = self.model_documents({"a": "shards/model-1.safetensors"})
        result = self.classify(paths, documents=documents)
        self.assertEqual("COMPLETE_STRUCTURE", result["status"])
        self.assertEqual(1, len(result["packages"]))
        self.assertEqual(["shards/model-1.safetensors"], result["packages"][0]["referenced_shards"])
        # A directory with independent payload or config remains its own variant.
        result = self.classify(paths + ["shards/independent.safetensors"], documents=documents)
        self.assertEqual("INCOMPLETE_STRUCTURE", result["status"])
        self.assertEqual(2, len(result["packages"]))
        result = self.classify(paths + ["shards/config.json"], documents=documents)
        self.assertEqual("UNKNOWN_STRUCTURE", result["status"])
        self.assertEqual(2, len(result["packages"]))

    def test_parsed_zero_byte_sidecars_are_conflicting_evidence(self):
        paths = ["config.json", "model.safetensors.index.json", "model-1.safetensors"]
        documents = self.model_documents({"a": "model-1.safetensors"})
        for path in ("config.json", "model.safetensors.index.json"):
            with self.subTest(path=path):
                result = self.classify(paths, documents=documents, sizes={path: 0})
                self.assertEqual("UNKNOWN_STRUCTURE", result["status"])
                self.assertIn({"code": "PARSED_EMPTY_METADATA_CONFLICT", "path": path}, result["packages"][0]["issues"])

    def test_index_alone_is_metadata_not_weight_payload(self):
        documents = self.model_documents({"a": "missing.safetensors"})
        result = self.classify(["config.json", "model.safetensors.index.json"], documents=documents)
        self.assertEqual("INCOMPLETE_STRUCTURE", result["status"])
        self.assertEqual([], result["packages"][0]["payloads"])
        self.assertEqual("WEIGHT_INDEX_METADATA", result["file_roles"][1]["role"])

    def test_binary_index_and_variant_config_use_their_own_directory(self):
        documents = {
            "config.json": self.parsed({"model_type": "synthetic"}),
            "variant/pytorch_model.bin.index.json": self.parsed({"weight_map": {"a": "pytorch_model-1.bin"}}),
        }
        paths = ["config.json", "variant/pytorch_model.bin.index.json", "variant/pytorch_model-1.bin"]
        result = self.classify(paths, documents=documents)
        group = next(item for item in result["packages"] if item.get("directory") == "variant")
        self.assertEqual("INCOMPLETE_STRUCTURE", group["status"])
        self.assertIn({"code": "ABSENT_AT_COMPLETE_INVENTORY", "path": "variant/config.json"}, group["issues"])
        paths.append("variant/config.json")
        documents["variant/config.json"] = self.parsed({"architectures": ["SyntheticModel"]})
        result = self.classify(paths, documents=documents)
        self.assertEqual("COMPLETE_STRUCTURE", next(item for item in result["packages"] if item.get("directory") == "variant")["status"])

    def test_unsafe_or_unsupported_index_references_stay_unknown(self):
        for shard in ("../outside.safetensors", "/absolute.safetensors", "C:/outside.safetensors", "dir\\part.safetensors", "bad\x00.safetensors", "model.safetensors.index.json", "", None):
            with self.subTest(shard=shard):
                result = self.classify(["config.json", "model.safetensors.index.json"], documents=self.model_documents({"a": shard}))
                self.assertEqual("UNKNOWN_STRUCTURE", result["status"])
                self.assertIn("UNSAFE_OR_UNSUPPORTED_SHARD_REFERENCE", str(result))
                self.assertEqual([], result["packages"][0]["referenced_shards"])

    def test_empty_or_malformed_indexes_are_unknown_schema(self):
        for data in ({}, {"weight_map": {}}, {"weight_map": []}, {"weight_map": "not a map"}, []):
            with self.subTest(data=data):
                documents = self.model_documents()
                documents["model.safetensors.index.json"] = self.parsed(data)
                result = self.classify(["config.json", "model.safetensors.index.json"], documents=documents)
                self.assertEqual("UNKNOWN_STRUCTURE", result["status"])
                self.assertIn("SCHEMA", str(result))

    def test_config_only_and_missing_config_are_reported(self):
        config_only = self.classify(["config.json"], documents=self.model_documents())
        self.assertEqual("INCOMPLETE_STRUCTURE", config_only["status"])
        self.assertIn("NO_PRINCIPAL_PAYLOAD", str(config_only))
        missing_config = self.classify(["model.safetensors"])
        self.assertEqual("INCOMPLETE_STRUCTURE", missing_config["status"])
        self.assertIn({"code": "ABSENT_AT_COMPLETE_INVENTORY", "path": "config.json"}, missing_config["packages"][0]["issues"])

    def test_empty_and_unsupported_config_objects_are_not_valid_configs(self):
        for data in ({}, [], {"unrecognized": True}, {"model_type": ""}, {"architectures": []}):
            with self.subTest(data=data):
                result = self.classify(["config.json", "model.safetensors"], documents={"config.json": self.parsed(data)})
                self.assertEqual("UNKNOWN_STRUCTURE", result["status"])
                self.assertIn("SCHEMA", str(result))

    def test_metadata_read_failures_remain_distinct_from_absence(self):
        for state in ("ACCESS_DENIED", "FETCH_FAILED", "PARSE_FAILED", "NOT_OBSERVED", "TRUNCATED"):
            with self.subTest(state=state):
                result = self.classify(["config.json", "model.safetensors"], documents={"config.json": {"revision": self.REVISION, "state": state}})
                self.assertEqual("UNKNOWN_STRUCTURE", result["status"])
                self.assertIn({"code": state, "path": "config.json"}, result["packages"][0]["issues"])
                self.assertNotIn("ABSENT_AT_COMPLETE_INVENTORY", str(result))

    def test_every_file_and_document_requires_the_same_immutable_revision(self):
        for revision in (None, "main", "A" * 40, "a" * 39):
            with self.subTest(revision=revision):
                result = verifier.classify_artifact_completeness(revision=revision, inventory_complete=True, files=[])
                self.assertEqual("UNKNOWN_STRUCTURE", result["status"])
                self.assertIn("INVALID_REVISION", str(result))
        rows = [{"path": "model.gguf", "revision": "b" * 40, "size": 8}]
        result = verifier.classify_artifact_completeness(revision=self.REVISION, inventory_complete=True, files=rows)
        self.assertEqual("UNKNOWN_STRUCTURE", result["status"])
        self.assertIn("FILE_REVISION_MISMATCH", str(result))
        documents = {"config.json": self.parsed({"model_type": "synthetic"}, revision="b" * 40)}
        result = self.classify(["config.json", "model.safetensors"], documents=documents)
        self.assertEqual("UNKNOWN_STRUCTURE", result["status"])
        self.assertIn("DOCUMENT_REVISION_MISMATCH", str(result))
        result = self.classify(["model.gguf"], headers={"model.gguf": self.parsed({"quantization": "QUANTIZED"}, revision="b" * 40)})
        self.assertEqual("UNKNOWN_STRUCTURE", result["status"])

    def test_unknown_empty_and_small_payloads_keep_distinct_meanings(self):
        for size, expected, code in ((None, "UNKNOWN_STRUCTURE", "PAYLOAD_SIZE_UNKNOWN"), (0, "INCOMPLETE_STRUCTURE", "EMPTY_PAYLOAD"), (0.0, "UNKNOWN_STRUCTURE", "INVALID_PAYLOAD_SIZE"), (-1, "UNKNOWN_STRUCTURE", "INVALID_PAYLOAD_SIZE"), (True, "UNKNOWN_STRUCTURE", "INVALID_PAYLOAD_SIZE"), (1, "COMPLETE_STRUCTURE", None)):
            with self.subTest(size=size):
                result = self.classify(["config.json", "model.safetensors"], documents=self.model_documents(), sizes={"model.safetensors": size})
                self.assertEqual(expected, result["status"])
                if code:
                    self.assertIn(code, str(result))
                self.assertNotIn("placeholder", str(result).lower())

    def test_config_inventory_revision_controls_adapter_lineage(self):
        documents = {"adapter_config.json": self.parsed({
            "peft_type": "LORA", "base_model_name_or_path": "exact/base",
            "revision": "c" * 40,
        })}
        for revision in (None, "main", "b" * 40, self.REVISION):
            with self.subTest(revision=revision):
                files = [
                    {"path": "adapter_config.json", "revision": revision, "size": 8},
                    {"path": "adapter_model.safetensors", "revision": self.REVISION, "size": 8},
                ]
                result = verifier.classify_artifact_completeness(
                    revision=self.REVISION, inventory_complete=True, files=files,
                    json_observations=documents,
                )
                bound = revision == self.REVISION
                expected = "COMPLETE_STRUCTURE" if bound else "UNKNOWN_STRUCTURE"
                self.assertEqual(expected, result["status"])
                self.assertEqual(expected, result["packages"][0]["status"])
                adapter = result["adapter_groups"][0]
                self.assertEqual("RECORDED" if bound else "UNKNOWN", adapter["lineage_status"])
                self.assertEqual("exact/base" if bound else None, adapter["base_model_name_or_path"])
                if not bound:
                    self.assertIn({"code": "FILE_REVISION_MISMATCH", "path": "adapter_config.json"}, result["packages"][0]["issues"])

    def test_conflicting_payload_and_index_revisions_invalidate_local_package(self):
        paths = ["config.json", "model.safetensors.index.json", "shards/part.safetensors"]
        documents = self.model_documents({"tensor": "shards/part.safetensors"})
        for conflict in paths:
            with self.subTest(conflict=conflict):
                files = [{"path": path, "revision": "b" * 40 if path == conflict else self.REVISION, "size": 8} for path in paths]
                result = verifier.classify_artifact_completeness(
                    revision=self.REVISION, inventory_complete=True, files=files,
                    json_observations=documents,
                )
                self.assertEqual("UNKNOWN_STRUCTURE", result["status"])
                package = next(item for item in result["packages"] if item.get("directory") == "")
                self.assertEqual("UNKNOWN_STRUCTURE", package["status"])
                self.assertIn({"code": "FILE_REVISION_MISMATCH", "path": conflict}, package["issues"])

    def test_gguf_header_cannot_qualify_a_conflicting_inventory_revision(self):
        result = verifier.classify_artifact_completeness(
            revision=self.REVISION, inventory_complete=True,
            files=[{"path": "model.gguf", "revision": "b" * 40, "size": 8}],
            gguf_header_observations={"model.gguf": self.parsed({"quantization": "QUANTIZED"})},
        )
        self.assertEqual("UNKNOWN_STRUCTURE", result["packages"][0]["status"])
        self.assertEqual("UNKNOWN", result["gguf_quantization"][0]["status"])
        self.assertIn({"code": "FILE_REVISION_MISMATCH", "path": "model.gguf"}, result["gguf_quantization"][0]["issues"])

    def test_duplicate_inventory_cannot_establish_local_claims_in_either_order(self):
        documents = {"adapter_config.json": self.parsed({
            "peft_type": "LORA", "base_model_name_or_path": "exact/base", "revision": "c" * 40,
        })}
        for path in ("adapter_config.json", "adapter_model.safetensors"):
            for reversed_order in (False, True):
                with self.subTest(path=path, reversed_order=reversed_order):
                    files = [{"path": item, "revision": self.REVISION, "size": 8} for item in
                             ("adapter_config.json", "adapter_model.safetensors")]
                    files.append({"path": path, "revision": "b" * 40, "size": 8})
                    if reversed_order:
                        files.reverse()
                    result = verifier.classify_artifact_completeness(
                        revision=self.REVISION, inventory_complete=True, files=files,
                        json_observations=documents,
                    )
                    package = result["packages"][0]
                    self.assertEqual("UNKNOWN_STRUCTURE", package["status"])
                    self.assertIn({"code": "DUPLICATE_FILE_OBSERVATION", "path": path}, package["issues"])
                    if path == "adapter_config.json":
                        self.assertEqual("UNKNOWN", result["adapter_groups"][0]["lineage_status"])

    def test_mmproj_is_auxiliary_and_gguf_needs_no_external_config(self):
        for path in ("mmproj.gguf", "vision/mmproj-model-f16.gguf", "MMProj.gguf"):
            with self.subTest(path=path):
                result = self.classify([path])
                self.assertEqual("INCOMPLETE_STRUCTURE", result["status"])
                self.assertEqual([], result["packages"])
                self.assertEqual("AUXILIARY_GGUF_FILENAME", result["file_roles"][0]["role"])
        result = self.classify(["model-Q4_K_M.gguf", "mmproj-f16.gguf"])
        self.assertEqual("COMPLETE_STRUCTURE", result["status"])
        self.assertEqual(None, result["packages"][0]["config"])
        self.assertEqual("UNKNOWN", result["gguf_quantization"][0]["status"])

    def test_filenames_never_prove_gguf_quantization(self):
        for path in ("model-F16.gguf", "model-BF16.gguf", "model-Q4_K_M.gguf", "model-Q8_0.gguf"):
            with self.subTest(path=path):
                result = self.classify([path])
                self.assertEqual("UNKNOWN", result["gguf_quantization"][0]["status"])
                self.assertEqual(None, result["gguf_quantization"][0]["precision"])

    def test_supplied_headers_separate_floating_quantized_and_conflicting_evidence(self):
        for precision in ("F16", "BF16"):
            with self.subTest(precision=precision):
                result = self.classify(["model.gguf"], headers={"model.gguf": self.parsed({"quantization": "UNKNOWN", "precision": precision})})
                self.assertEqual("FLOATING", result["gguf_quantization"][0]["status"])
                result = self.classify(["model.gguf"], headers={"model.gguf": self.parsed({"quantization": "QUANTIZED", "precision": precision})})
                self.assertEqual("UNKNOWN", result["gguf_quantization"][0]["status"])
                self.assertIn("CONFLICTING_HEADER_OBSERVATION", str(result))
        result = self.classify(["model.gguf"], headers={"model.gguf": self.parsed({"quantization": "QUANTIZED"})})
        self.assertEqual("QUANTIZED", result["gguf_quantization"][0]["status"])

    def test_adapter_variants_preserve_exact_mixed_bases_and_unknown_revisions(self):
        paths = ["adapter_model.safetensors", "adapter_config.json", "alt/adapter_model.safetensors", "alt/adapter_config.json"]
        documents = {
            "adapter_config.json": self.parsed({"base_model_name_or_path": "Qwen/Qwen2.5-0.5B-Instruct", "revision": None}),
            "alt/adapter_config.json": self.parsed({"base_model_name_or_path": "unsloth/qwen2.5-0.5b-instruct-unsloth-bnb-4bit", "revision": None}),
        }
        result = self.classify(paths, documents=documents)
        self.assertEqual("COMPLETE_STRUCTURE", result["status"])
        self.assertTrue(result["mixed_adapter_bases"])
        self.assertEqual(2, len(result["adapter_groups"]))
        self.assertEqual({"Qwen/Qwen2.5-0.5B-Instruct", "unsloth/qwen2.5-0.5b-instruct-unsloth-bnb-4bit"}, {item["base_model_name_or_path"] for item in result["adapter_groups"]})
        for item in result["adapter_groups"]:
            self.assertIsNone(item["base_revision"])
            self.assertEqual("UNKNOWN", item["lineage_status"])
            self.assertEqual("NOT_EVALUATED", item["compatibility"])

    def test_adapter_unknown_base_and_index_without_payload_remain_explicit(self):
        for base in (None, "", " "):
            with self.subTest(base=base):
                documents = {"adapter_config.json": self.parsed({"peft_type": "LORA", "base_model_name_or_path": base})}
                result = self.classify(["adapter_config.json", "adapter_model.safetensors"], documents=documents)
                self.assertEqual("UNKNOWN", result["adapter_groups"][0]["base_status"])
                self.assertIsNone(result["mixed_adapter_bases"])
        documents = {
            "adapter_config.json": self.parsed({"peft_type": "LORA", "base_model_name_or_path": "exact/base", "revision": "b" * 40}),
            "adapter_model.safetensors.index.json": self.parsed({"weight_map": {"a": "adapter_model-1.safetensors"}}),
        }
        result = self.classify(["adapter_config.json", "adapter_model.safetensors.index.json"], documents=documents)
        self.assertEqual("INCOMPLETE_STRUCTURE", result["status"])
        self.assertEqual("RECORDED", result["adapter_groups"][0]["lineage_status"])
        self.assertEqual([], result["packages"][0]["payloads"])

    def test_adapter_index_owns_arbitrarily_named_safe_shards(self):
        for shard in ("part-00001.safetensors", "parts/part-00001.safetensors"):
            with self.subTest(shard=shard):
                documents = {
                    "adapter_config.json": self.parsed({"peft_type": "LORA", "base_model_name_or_path": "exact/base"}),
                    "adapter_model.safetensors.index.json": self.parsed({"weight_map": {"a": shard}}),
                }
                result = self.classify(["adapter_config.json", "adapter_model.safetensors.index.json", shard], documents=documents)
                self.assertEqual("COMPLETE_STRUCTURE", result["status"])
                self.assertEqual(1, len(result["packages"]))
                self.assertEqual("ADAPTER", result["packages"][0]["kind"])
                self.assertEqual([shard], result["adapter_groups"][0]["payloads"])

    def test_classifier_is_pure_and_does_not_modify_supplied_observations(self):
        files = [{"path": "model.gguf", "revision": self.REVISION, "size": 1}]
        documents = {}
        headers = {"model.gguf": self.parsed({"quantization": "UNKNOWN"})}
        before = copy.deepcopy((files, documents, headers))
        import socket
        with mock.patch.object(socket, "create_connection", side_effect=AssertionError("network forbidden")), mock.patch.object(socket.socket, "connect", side_effect=AssertionError("network forbidden")), mock.patch.object(subprocess, "run", side_effect=AssertionError("process forbidden")), mock.patch.object(Path, "open", side_effect=AssertionError("file I/O forbidden")):
            result = verifier.classify_artifact_completeness(revision=self.REVISION, inventory_complete=True, files=files, json_observations=documents, gguf_header_observations=headers)
        self.assertEqual(before, (files, documents, headers))
        self.assertEqual("COMPLETE_STRUCTURE", result["status"])

    def test_malformed_observation_envelopes_fail_closed_without_crashing(self):
        for state in (None, [], {}, 7):
            with self.subTest(state=state):
                result = self.classify(["config.json", "model.safetensors"], documents={"config.json": {"revision": self.REVISION, "state": state}})
                self.assertEqual("UNKNOWN_STRUCTURE", result["status"])
                self.assertIn("UNKNOWN_OBSERVATION_STATE", str(result))
        for data in ({"quantization": []}, {"quantization": [], "precision": "F16"}, {"precision": "BF16"}, {"quantization": "QUANTIZED", "precision": []}, {}):
            with self.subTest(data=data):
                result = self.classify(["model.gguf"], headers={"model.gguf": self.parsed(data)})
                self.assertEqual("UNKNOWN", result["gguf_quantization"][0]["status"])
                self.assertIn("SCHEMA", str(result))
        result = self.classify(["model.gguf"], documents=[])
        self.assertEqual("UNKNOWN_STRUCTURE", result["status"])
        self.assertIn("INVALID_DOCUMENT_COLLECTION", str(result))

    def test_unusable_inventory_cannot_assert_absence_even_when_claimed_complete(self):
        for files in ({}, None, [{"path": "bad/../path", "revision": self.REVISION, "size": 8}], [{"path": "model.safetensors", "revision": "b" * 40, "size": 8}]):
            with self.subTest(files=files):
                result = verifier.classify_artifact_completeness(revision=self.REVISION, inventory_complete=True, files=files)
                self.assertEqual("UNKNOWN_STRUCTURE", result["status"])
                self.assertFalse(result["absence_supported"])
                self.assertNotIn("ABSENT_AT_COMPLETE_INVENTORY", str(result))
                self.assertNotIn("NO_PRINCIPAL_PAYLOAD", str(result))

    def test_live_audit_keeps_old_ok_scope_and_makes_no_new_reads(self):
        artifact = {"repo_id": "example/synthetic", "kind": "quantized_model", "maturity": "HELD_TEST_ONLY", "required_files": [], "github_source": "https://example.invalid/source"}
        info = SimpleNamespace(sha=self.REVISION, siblings=[SimpleNamespace(rfilename="model.gguf", size=8, lfs=None)], card_data=SimpleNamespace(license="apache-2.0"))
        api = SimpleNamespace(model_info=mock.Mock(return_value=info))
        with mock.patch("huggingface_hub.hf_hub_download", side_effect=AssertionError("download forbidden")):
            result = verifier.audit_live_artifact(artifact, api=api, weight_extensions=(".gguf", ".safetensors"))
        api.model_info.assert_called_once_with(artifact["repo_id"], files_metadata=True)
        self.assertTrue(result["ok"])
        self.assertEqual("UNKNOWN_STRUCTURE", result["metadata_structure"]["status"])
        self.assertIsNone(result["metadata_structure"]["inventory_complete"])
        self.assertEqual("existing catalog suffix/size/pin/license/receipt checks only", result["ok_scope"])
        self.assertEqual("NOT_EVALUATED", result["artifact_validity"])
        self.assertEqual("NOT_EVALUATED", result["runtime_validity"])
        self.assertEqual("HELD_TEST_ONLY", result["maturity"])

    def test_live_mmproj_alone_cannot_satisfy_principal_weight_gate(self):
        artifact = {"repo_id": "example/synthetic", "kind": "quantized_model", "maturity": "HELD_TEST_ONLY", "required_files": [], "github_source": "https://example.invalid/source"}
        info = SimpleNamespace(sha=self.REVISION, siblings=[SimpleNamespace(rfilename="mmproj-f16.gguf", size=8, lfs=None)], card_data=SimpleNamespace(license="apache-2.0"))
        api = SimpleNamespace(model_info=mock.Mock(return_value=info))
        with mock.patch("huggingface_hub.hf_hub_download", side_effect=AssertionError("download forbidden")):
            result = verifier.audit_live_artifact(artifact, api=api, weight_extensions=(".gguf",))
        self.assertFalse(result["ok"])
        self.assertEqual([], result["weight_files"])
        self.assertIn("quantized_model has no weight artifact", result["errors"])
        self.assertEqual("quantized_model", result["kind"])
        self.assertEqual("HELD_TEST_ONLY", result["maturity"])


class ArtifactObservationCliTests(unittest.TestCase):
    """Exercise local metadata through the executable CLI, without providers."""

    def observation(self):
        revision = "a" * 40
        return {
            "schema": "szl.artifact-observation/v1", "revision": revision,
            "inventory_complete": True,
            "files": [{"path": path, "revision": revision, "size": 8} for path in
                      ("adapter_config.json", "adapter_model.safetensors")],
            "json_observations": {"adapter_config.json": {
                "revision": revision, "state": "PARSED", "data": {
                    "peft_type": "LORA", "base_model_name_or_path": "exact/base",
                    "revision": "c" * 40,
                },
            }},
        }

    def invoke(self, source, *extra):
        # The child forbids network, provider imports and external processes.
        bootstrap = """import runpy, sys
class NoProvider:
    def find_spec(self, fullname, *args):
        if fullname.split('.')[0] in {'huggingface_hub', 'cryptography', 'torch'}:
            raise AssertionError('provider import forbidden')
sys.meta_path.insert(0, NoProvider())
def audit(event, args):
    if event in {'socket.connect', 'subprocess.Popen'}:
        raise AssertionError('external execution forbidden')
sys.addaudithook(audit)
script = sys.argv.pop(1)
sys.argv[0] = script
runpy.run_path(script, run_name='__main__')
"""
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "observation.json"
            report = Path(directory) / "report.json"
            path.write_bytes(source)
            args = [str(path) if item == "INPUT" else item for item in extra]
            completed = subprocess.run([
                sys.executable, "-B", "-c", bootstrap, str(Path(verifier.__file__).resolve()),
                "--artifact-observation", str(path), "--report", str(report), *args,
            ], capture_output=True, text=True, timeout=15, check=False)
            self.assertEqual(source, path.read_bytes(), "input evidence was modified")
            saved = report.read_text(encoding="utf-8") if report.exists() else None
        if saved is not None:
            self.assertEqual(completed.stdout, saved)
        return completed, saved

    def test_complete_metadata_cli_preserves_exact_hash_and_unassessed_limits(self):
        source = (json.dumps(self.observation(), indent=2) + "\n").encode()
        completed, saved = self.invoke(source, "--portfolio", "missing-portfolio.json")
        self.assertEqual(0, completed.returncode, completed.stderr + completed.stdout)
        report = json.loads(saved)
        self.assertEqual("szl.artifact-observation-report/v1", report["schema"])
        self.assertEqual(hashlib.sha256(source).hexdigest(), report["observation_sha256"])
        self.assertTrue(report["ok"])
        self.assertEqual("principal-weight package metadata closure only", report["ok_scope"])
        self.assertEqual("NOT_EVALUATED", report["metadata_structure"]["artifact_validity"])
        self.assertEqual("NOT_EVALUATED", report["metadata_structure"]["runtime_validity"])

    def test_unknown_and_incomplete_metadata_exit_nonzero_with_diagnostics(self):
        for kind, code, status in (
            ("revision", "FILE_REVISION_MISMATCH", "UNKNOWN_STRUCTURE"),
            ("empty", "EMPTY_PAYLOAD", "INCOMPLETE_STRUCTURE"),
            ("inventory", "INVENTORY_COMPLETENESS_UNPROVEN", "UNKNOWN_STRUCTURE"),
        ):
            with self.subTest(kind=kind):
                document = self.observation()
                if kind == "revision":
                    document["files"][0]["revision"] = "b" * 40
                elif kind == "empty":
                    document["files"][1]["size"] = 0
                else:
                    document["inventory_complete"] = None
                completed, saved = self.invoke(json.dumps(document).encode())
                self.assertEqual(1, completed.returncode, completed.stderr)
                report = json.loads(saved)
                self.assertFalse(report["ok"])
                self.assertEqual(status, report["metadata_structure"]["status"])
                self.assertIn(code, saved)
                if kind == "revision":
                    self.assertEqual("UNKNOWN", report["metadata_structure"]["adapter_groups"][0]["lineage_status"])

    def test_invalid_json_or_envelopes_fail_without_echoing_source(self):
        valid = json.dumps(self.observation())
        malformed = [b'private-marker', b'\xff', b'null', b'[]', b'{}',
                     valid.encode('utf-16'),
                     valid.encode().replace(b'exact/base', b'\xed\xa0\x80'),
                     valid.replace('exact/base', '\\ud800').encode(),
                     valid.replace('"size": 8', '"\\ud800": 8', 1).encode(),
                     valid.replace('"szl.artifact-observation/v1"', '"wrong"').encode(),
                     valid.replace('"inventory_complete": true', '"inventory_complete": "true"').encode(),
                     valid.replace('"size": 8', '"size": NaN', 1).encode(),
                     valid.replace('"size": 8', '"size": Infinity', 1).encode(),
                     valid.replace('"size": 8', '"size": 1e400', 1).encode(),
                     valid.replace('"size": 8', '"size": 8, "size": 9', 1).encode(),
                     valid.replace('"files": [', '"files": [], "files": [', 1).encode()]
        for source in malformed:
            with self.subTest(source=source[:50]):
                completed, saved = self.invoke(source)
                self.assertEqual(1, completed.returncode, completed.stderr)
                report = json.loads(saved)
                self.assertEqual("ARTIFACT_OBSERVATION_FAILED", report["fatal"])
                self.assertNotIn("observation_sha256", report)
                self.assertNotIn("private-marker", saved)

    def test_valid_paired_unicode_remains_usable_metadata(self):
        document = self.observation()
        document["json_observations"]["adapter_config.json"]["data"]["model_note"] = "\U0001f680"
        for escape in (False, True):
            with self.subTest(escape=escape):
                source = json.dumps(document, ensure_ascii=escape).encode("utf-8")
                completed, saved = self.invoke(source)
                self.assertEqual(0, completed.returncode, completed.stderr)
                self.assertEqual(hashlib.sha256(source).hexdigest(), json.loads(saved)["observation_sha256"])

    def test_incompatible_modes_and_input_overwrite_are_rejected(self):
        for extra in (("--offline",), ("--live",), ("--estate-snapshot", "INPUT"), ("--report", "INPUT")):
            with self.subTest(extra=extra):
                completed, saved = self.invoke(json.dumps(self.observation()).encode(), *extra)
                self.assertEqual(2, completed.returncode, completed.stdout)
                self.assertIsNone(saved)

    def test_missing_input_fails_without_publishing_a_source_digest(self):
        completed, saved = self.invoke(
            json.dumps(self.observation()).encode(), "--artifact-observation",
            "missing-private-observation.json",
        )
        self.assertEqual(1, completed.returncode, completed.stderr)
        report = json.loads(saved)
        self.assertEqual("ARTIFACT_OBSERVATION_FAILED", report["fatal"])
        self.assertNotIn("observation_sha256", report)
        self.assertNotIn("missing-private-observation", saved)

    def test_oversized_input_is_rejected_before_classification(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "observation.json"
            path.write_bytes(b" " * 65)
            with mock.patch.object(verifier, "MAX_ESTATE_SNAPSHOT_BYTES", 64), \
                 mock.patch.object(verifier, "classify_artifact_completeness", side_effect=AssertionError("classification forbidden")):
                with self.assertRaises(verifier.PortfolioError):
                    verifier.build_artifact_observation_report(path)

    def test_existing_hard_link_report_cannot_overwrite_input(self):
        source = json.dumps(self.observation()).encode()
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "observation.json"
            alias = Path(directory) / "report.json"
            path.write_bytes(source)
            alias.hardlink_to(path)
            with mock.patch.object(sys, "argv", ["verify_model_portfolio.py",
                                  "--artifact-observation", str(path), "--report", str(alias)]), \
                 mock.patch("sys.stderr", new_callable=io.StringIO):
                with self.assertRaises(SystemExit) as stopped:
                    verifier.main()
            self.assertEqual(2, stopped.exception.code)
            self.assertEqual(source, path.read_bytes())
            self.assertEqual(source, alias.read_bytes())

    def test_existing_portfolio_modes_retain_their_report_route(self):
        for mode in ("--offline", "--live"):
            with self.subTest(mode=mode), tempfile.TemporaryDirectory() as directory:
                path = Path(directory) / "portfolio.json"
                path.write_text('{}', encoding="utf-8")
                output = io.StringIO()
                with mock.patch.object(sys, "argv", ["verify_model_portfolio.py", mode, "--portfolio", str(path)]), \
                     mock.patch.object(verifier, "build_report", return_value={"ok": True}) as builder, \
                     mock.patch.object(verifier, "build_artifact_observation_report", side_effect=AssertionError("wrong route")), \
                     redirect_stdout(output):
                    self.assertEqual(0, verifier.main())
                builder.assert_called_once_with({}, live=mode == "--live")
                self.assertEqual({"ok": True}, json.loads(output.getvalue()))


if __name__ == "__main__":
    unittest.main(verbosity=2)

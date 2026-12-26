from __future__ import annotations

import json
import subprocess
import tempfile
import unittest
from pathlib import Path

import httpx
from huggingface_hub.utils import RepositoryNotFoundError
from types import SimpleNamespace
from unittest.mock import Mock, patch

import publish_hf_space as publisher


REVISION = "a" * 40


class SmokeReadinessTests(unittest.TestCase):
    def setUp(self) -> None:
        self.clock = 0.0
        self.session = Mock()
        self.probes: dict[str, object] = {}

    @staticmethod
    def _response(status: int, content: bytes = b"ready") -> SimpleNamespace:
        return SimpleNamespace(
            status_code=status,
            content=content,
            headers={"content-type": "text/plain"},
        )

    def _verify(self, *, deadline: float = 6, max_attempts: int = 3) -> None:
        with patch("publish_hf_space.time.monotonic", side_effect=lambda: self.clock), \
                patch("publish_hf_space.time.sleep", side_effect=self._sleep):
            publisher.verify_live_smoke_paths(
                self.session,
                "https://owner-space.hf.space",
                ["/health"],
                deadline=deadline,
                probes=self.probes,
                max_attempts=max_attempts,
            )

    def _sleep(self, seconds: float) -> None:
        self.clock += seconds

    def test_transient_503_then_nonempty_200_is_recorded_and_admitted(self) -> None:
        self.session.get.side_effect = [self._response(503), self._response(200)]
        self._verify()
        self.assertEqual(2, self.probes["/health"]["attempt_count"])
        self.assertEqual(
            [503, 200],
            [item["status"] for item in self.probes["/health"]["attempts"]],
        )
        self.assertEqual([6, 4], [call.kwargs["timeout"] for call in self.session.get.call_args_list])
        self.assertTrue(all(call.kwargs["allow_redirects"] is False
                            for call in self.session.get.call_args_list))

    def test_persistent_503_fails_at_attempt_cap_with_status_evidence(self) -> None:
        self.session.get.return_value = self._response(503)
        with self.assertRaisesRegex(publisher.PublishError, "attempt limit exhausted"):
            self._verify(deadline=20)
        self.assertEqual(3, self.session.get.call_count)
        self.assertEqual(3, self.probes["/health"]["attempt_count"])
        self.assertEqual(
            [503, 503, 503],
            [item["status"] for item in self.probes["/health"]["attempts"]],
        )

    def test_empty_200_remains_a_failed_smoke_probe(self) -> None:
        self.session.get.return_value = self._response(200, b"")
        with self.assertRaisesRegex(publisher.PublishError, "attempt limit exhausted"):
            self._verify(deadline=20)
        self.assertEqual(0, self.probes["/health"]["bytes"])

    def test_200_arriving_after_deadline_is_not_admitted(self) -> None:
        def late_response(*args, **kwargs):
            self.clock = 7
            return self._response(200)

        self.session.get.side_effect = late_response
        with self.assertRaisesRegex(publisher.PublishError, "deadline exhausted"):
            self._verify(deadline=6)
        self.session.get.assert_called_once()

    def test_credential_denial_status_is_not_retried(self) -> None:
        self.session.get.return_value = self._response(401)
        with self.assertRaisesRegex(publisher.PublishError, "status=401, attempts=1"):
            self._verify()
        self.session.get.assert_called_once()

    def test_terminal_report_preserves_partial_publish_and_smoke_evidence(self) -> None:
        plan = {"ok": True, "repo_id": "owner/space", "source_revision": REVISION}

        def failed_publish(candidate, **kwargs):
            candidate["hf_commit"] = "b" * 40
            candidate["smoke_verification"] = {
                "state": "FAILED",
                "probes": {"/health": {"status": 503, "attempt_count": 3}},
            }
            raise publisher.PublishError("live smoke probe failed: /health")

        with tempfile.TemporaryDirectory() as directory:
            report = Path(directory) / "publication.json"
            argv = [
                "publish_hf_space.py", "--source-dir", "spaces/szl-model-inference-lab",
                "--repo-id", "owner/space", "--source-revision", REVISION,
                "--report", str(report), "--publish",
            ]
            with patch.object(publisher.sys, "argv", argv), \
                    patch.dict("os.environ", {"HF_TOKEN": "controlled-publisher-test"}), \
                    patch("publish_hf_space.build_plan", return_value=plan), \
                    patch("publish_hf_space.publish_and_verify", side_effect=failed_publish):
                self.assertEqual(1, publisher.main())
            terminal = json.loads(report.read_text(encoding="utf-8"))
        self.assertFalse(terminal["ok"])
        self.assertEqual("b" * 40, terminal["hf_commit"])
        self.assertEqual("FAILED", terminal["smoke_verification"]["state"])
        self.assertEqual(503, terminal["smoke_verification"]["probes"]["/health"]["status"])


class SpaceFileDeletionTests(unittest.TestCase):
    def test_only_the_exact_extra_files_are_removable(self):
        live = {"app.py", "b.txt", "a.txt"}
        expected = {"app.py", "new.txt"}
        self.assertEqual(
            ["a.txt", "b.txt"],
            publisher.reconcile_space_file_deletions(live, expected, {"b.txt", "a.txt"}),
        )
        self.assertEqual([], publisher.reconcile_space_file_deletions(expected, expected))

    def test_blocked_file_plan_preserves_evidence_before_volume_cleanup(self):
        for static in (False, True):
            for approved in (set(), {"gone.txt", "app.py"}):
                with self.subTest(static=static, approved=approved):
                    api = Mock()
                    api.list_repo_files.return_value = ["app.py", "gone.txt"]
                    plan = {"repo_id": "owner/space", "files": {"app.py": {}}}
                    with patch("huggingface_hub.HfApi", return_value=api), \
                            patch.object(publisher, "ensure_space_repository",
                                         return_value={"parent_revision": REVISION}), \
                            patch.object(publisher, "clear_legacy_space_volumes") as clear:
                        with self.assertRaises(publisher.PublishError):
                            publisher.publish_and_verify(
                                plan, token="test", source_dir=Path("."), smoke_paths=[],
                                wait_seconds=5, static=static, clear_space_volumes=True,
                                approved_delete_paths=approved,
                            )
                        clear.assert_not_called()
                        api.create_commit.assert_not_called()
                    evidence = plan["file_reconciliation"]
                    self.assertEqual("BLOCKED", evidence["state"])
                    self.assertEqual(["gone.txt"], evidence["extra_paths"])
                    self.assertEqual(sorted(approved), evidence["approved_paths"])
                    self.assertEqual([], evidence["delete_targets"])


class StaticEntryPointTests(unittest.TestCase):
    origin = "https://owner-space.static.hf.space"

    def setUp(self) -> None:
        self.clock = 0.0
        self.session = Mock()
        self.probes: dict[str, object] = {}

    @staticmethod
    def _response(status=302, content=b"entry", location="/index.html"):
        headers = {"content-type": "text/html"}
        if location is not None:
            headers["location"] = location
        return SimpleNamespace(status_code=status, content=content, headers=headers)

    def _sleep(self, seconds):
        self.clock += seconds

    def _verify(self, *, paths=None, static=True, origin=None):
        with patch("publish_hf_space.time.monotonic", side_effect=lambda: self.clock), \
                patch("publish_hf_space.time.sleep", side_effect=self._sleep):
            publisher.verify_live_smoke_paths(
                self.session, origin or self.origin,
                paths if paths is not None else ["/", "/index.html"],
                deadline=6, probes=self.probes, max_attempts=3, static=static,
            )

    def test_exact_static_root_redirect_requires_independent_entry_probe(self):
        self.session.get.side_effect = [self._response(), self._response(200)]
        self._verify()
        self.assertEqual(
            [self.origin + "/", self.origin + "/index.html"],
            [call.args[0] for call in self.session.get.call_args_list],
        )
        self.assertTrue(all(call.kwargs["allow_redirects"] is False
                            for call in self.session.get.call_args_list))
        self.assertEqual(302, self.probes["/"]["status"])
        self.assertEqual("EXPECTED_STATIC_ENTRY_REDIRECT", self.probes["/"]["verification"])
        self.assertEqual("/index.html", self.probes["/"]["redirect_target_probe"])
        self.assertFalse(self.probes["/"]["redirects_followed"])
        self.assertEqual(200, self.probes["/index.html"]["status"])

    def test_static_root_can_still_serve_nonempty_200_directly(self):
        self.session.get.return_value = self._response(200)
        self._verify()
        self.assertEqual(200, self.probes["/"]["status"])
        self.assertNotIn("redirect_target_probe", self.probes["/"])

    def test_dynamic_mode_never_admits_the_static_redirect(self):
        for origin in (self.origin, "https://owner-space.hf.space"):
            with self.subTest(origin=origin):
                self.setUp()
                self.session.get.return_value = self._response()
                with self.assertRaisesRegex(publisher.PublishError, "status=302, attempts=1"):
                    self._verify(static=False, origin=origin)
                self.session.get.assert_called_once()

    def test_static_redirect_is_confined_to_the_canonical_https_origin(self):
        for origin in (
            "https://owner-space.hf.space", "http://owner-space.static.hf.space",
            self.origin + ".example.invalid", self.origin + ":443",
            "https://user@owner-space.static.hf.space", self.origin + "/prefix",
            self.origin + "?query", self.origin + "#fragment",
        ):
            with self.subTest(origin=origin):
                self.setUp()
                self.session.get.return_value = self._response()
                with self.assertRaises(publisher.PublishError):
                    self._verify(origin=origin)
                self.session.get.assert_called_once()

    def test_only_the_exact_relative_location_is_admitted(self):
        for location in (
            None, "", "index.html", "/index.html?next=elsewhere", "/index.html#x",
            self.origin + "/index.html", "//owner-space.static.hf.space/index.html",
            "https://example.invalid/index.html", "/foundation/index.html",
            "/%69ndex.html", "/index.html/", "/a/../index.html", r"\index.html",
        ):
            with self.subTest(location=location):
                self.setUp()
                self.session.get.return_value = self._response(location=location)
                with self.assertRaisesRegex(publisher.PublishError, "status=302, attempts=1"):
                    self._verify()
                self.session.get.assert_called_once()
                self.assertFalse(self.session.get.call_args.kwargs["allow_redirects"])

    def test_other_redirect_statuses_remain_terminal(self):
        for status in (301, 303, 307, 308):
            with self.subTest(status=status):
                self.setUp()
                self.session.get.return_value = self._response(status)
                with self.assertRaisesRegex(publisher.PublishError, f"status={status}, attempts=1"):
                    self._verify()
                self.session.get.assert_called_once()

    def test_other_paths_and_missing_target_probe_cannot_use_the_exception(self):
        for paths in (["/foundation/index.html", "/index.html"], ["/"]):
            with self.subTest(paths=paths):
                self.setUp()
                self.session.get.return_value = self._response()
                with self.assertRaises(publisher.PublishError):
                    self._verify(paths=paths)
                self.session.get.assert_called_once()

    def test_target_failure_is_not_hidden_by_a_valid_root_redirect(self):
        for status, content in ((302, b"redirect"), (401, b"denied"), (200, b""), (503, b"down")):
            with self.subTest(status=status, content=content):
                self.setUp()
                target = self._response(status, content)
                self.session.get.side_effect = [self._response(), target, target, target]
                with self.assertRaises(publisher.PublishError):
                    self._verify()
                self.assertEqual(status, self.probes["/index.html"]["status"])
                self.assertLessEqual(self.session.get.call_count, 4)
                self.assertTrue(all(call.kwargs["allow_redirects"] is False
                                    for call in self.session.get.call_args_list))

    def test_late_root_redirect_does_not_admit_or_probe_the_target(self):
        def late(*args, **kwargs):
            self.clock = 7
            return self._response()
        self.session.get.side_effect = late
        with self.assertRaises(publisher.PublishError):
            self._verify()
        self.session.get.assert_called_once()

    def test_target_must_complete_within_the_original_deadline(self):
        def get(url, **kwargs):
            self.clock = 5 if url.endswith("/") else 7
            return self._response() if url.endswith("/") else self._response(200)
        self.session.get.side_effect = get
        with self.assertRaisesRegex(publisher.PublishError, "deadline exhausted"):
            self._verify()
        self.assertEqual([6, 1], [call.kwargs["timeout"] for call in self.session.get.call_args_list])

    def test_transient_target_retries_keep_the_same_deadline_and_statuses(self):
        self.session.get.side_effect = [self._response(), self._response(503), self._response(200)]
        self._verify()
        self.assertEqual([503, 200], [x["status"] for x in self.probes["/index.html"]["attempts"]])
        self.assertEqual([6, 6, 4], [call.kwargs["timeout"] for call in self.session.get.call_args_list])

    def test_static_publication_keeps_immutable_bytes_as_a_prior_gate(self):
        for drift in (False, True):
            with self.subTest(drift=drift), tempfile.TemporaryDirectory() as directory:
                self.setUp()
                source = Path(directory)
                source.joinpath("index.html").write_bytes(b"<html>exact source</html>")
                remote = source / "published.html"
                remote.write_bytes(b"drift" if drift else source.joinpath("index.html").read_bytes())
                plan = {
                    "repo_id": "owner/space", "source_revision": REVISION,
                    "files": {"index.html": {"sha256": publisher.sha256_bytes(
                        source.joinpath("index.html").read_bytes())}},
                }
                api = Mock()
                api.list_repo_files.return_value = []
                api.create_commit.return_value = SimpleNamespace(oid="b" * 40)
                info = SimpleNamespace(sha="b" * 40, runtime=SimpleNamespace(stage="RUNNING"))
                self.session.get.side_effect = [self._response(), self._response(200)]
                with patch("huggingface_hub.HfApi", return_value=api), \
                        patch("huggingface_hub.hf_hub_download", return_value=str(remote)) as download, \
                        patch.object(publisher, "ensure_space_repository", return_value={"parent_revision": REVISION}), \
                        patch.object(publisher, "wait_for_exact_running_space", return_value=info), \
                        patch("requests.Session", return_value=self.session), \
                        patch.object(publisher.time, "monotonic", return_value=0):
                    if drift:
                        with self.assertRaisesRegex(publisher.PublishError, "immutable Space byte mismatch"):
                            publisher.publish_and_verify(
                                plan, token="controlled-publisher-test", source_dir=source,
                                smoke_paths=["/", "/index.html"], wait_seconds=6,
                                static=True, clear_space_volumes=False,
                            )
                        self.session.get.assert_not_called()
                    else:
                        result = publisher.publish_and_verify(
                            plan, token="controlled-publisher-test", source_dir=source,
                            smoke_paths=["/", "/index.html"], wait_seconds=6,
                            static=True, clear_space_volumes=False,
                        )
                        self.assertEqual("VERIFIED", result["smoke_verification"]["state"])
                        self.assertEqual("EXACT_HF_COMMIT_PLUS_BYTE_PARITY",
                                         result["live"]["source_revision_evidence"])
                    self.assertEqual("b" * 40, download.call_args.kwargs["revision"])
                    api.list_repo_files.assert_any_call(repo_id="owner/space", repo_type="space", revision=REVISION)
                    self.assertEqual(REVISION, api.create_commit.call_args.kwargs["parent_commit"])
                    api.add_space_variable.assert_not_called()

    def test_static_workflow_is_dispatch_only_and_runs_the_static_publisher(self):
        import yaml
        text = (publisher.ROOT / ".github/workflows/publish-forge-lab.yml").read_text(encoding="utf-8")
        workflow = yaml.safe_load(text)
        events = workflow.get("on", workflow.get(True))
        # Publication is dispatch-only: push runs failed closed on Hub-side
        # state without regression signal; the static/byte gates run per dispatch.
        self.assertNotIn("push", events)
        self.assertIn("workflow_dispatch", events)
        self.assertIn("--repo-id SZLHOLDINGS/szl-forge-lab", text)
        self.assertIn("--static", text)
        self.assertIn("--smoke-path / \\\n", text)
        self.assertIn("--smoke-path /index.html", text)


class SpacePublicationPlanTests(unittest.TestCase):
    def _tracked_files(self, *names: str) -> bytes:
        return b"\0".join(name.encode("utf-8") for name in names) + b"\0"

    def test_docker_plan_requires_dockerfile(self) -> None:
        source = publisher.ROOT / "spaces" / "szl-model-inference-lab"
        output = self._tracked_files(
            "spaces/szl-model-inference-lab/README.md",
        )
        result = subprocess.CompletedProcess([], 0, stdout=output, stderr=b"")
        with patch("publish_hf_space.subprocess.run", return_value=result):
            with self.assertRaisesRegex(
                publisher.PublishError, "Dockerfile"
            ):
                publisher.build_plan(source, "owner/space", REVISION)

    def test_static_plan_requires_index_not_dockerfile(self) -> None:
        source = publisher.ROOT / "spaces" / "szl-forge-lab"
        output = self._tracked_files(
            "spaces/szl-forge-lab/README.md",
            "spaces/szl-forge-lab/index.html",
        )
        result = subprocess.CompletedProcess([], 0, stdout=output, stderr=b"")
        with patch("publish_hf_space.subprocess.run", return_value=result):
            plan = publisher.build_plan(
                source,
                "owner/space",
                REVISION,
                static=True,
            )
        self.assertEqual(
            {"README.md", "index.html"},
            set(plan["files"]),
        )

    def test_static_plan_rejects_missing_index(self) -> None:
        source = publisher.ROOT / "spaces" / "szl-forge-lab"
        output = self._tracked_files(
            "spaces/szl-forge-lab/README.md",
        )
        result = subprocess.CompletedProcess([], 0, stdout=output, stderr=b"")
        with patch("publish_hf_space.subprocess.run", return_value=result):
            with self.assertRaisesRegex(publisher.PublishError, "index.html"):
                publisher.build_plan(
                    source,
                    "owner/space",
                    REVISION,
                    static=True,
                )

    @staticmethod
    def _missing_space() -> RepositoryNotFoundError:
        request = httpx.Request(
            "GET", "https://huggingface.co/api/spaces/owner/space"
        )
        return RepositoryNotFoundError(
            "missing Space",
            response=httpx.Response(404, request=request),
        )

    def test_existing_space_is_write_confirmed_without_recreation(self) -> None:
        api = Mock()
        api.space_info.return_value = SimpleNamespace(
            id="owner/space",
            runtime=SimpleNamespace(volumes=[]),
        )

        result = publisher.ensure_space_repository(api, "owner/space")

        self.assertEqual(
            "EXISTING_AND_WRITE_CONFIRMED", result["state"]
        )
        self.assertFalse(result["created"])
        self.assertEqual("docker", result["sdk"])
        api.create_repo.assert_not_called()
        api.auth_check.assert_called_once_with(
            repo_id="owner/space",
            repo_type="space",
            write=True,
        )

    def test_missing_docker_space_is_created_and_read_back(self) -> None:
        api = Mock()
        api.space_info.side_effect = [
            self._missing_space(),
            SimpleNamespace(
                id="owner/space",
                runtime=SimpleNamespace(volumes=[]),
            ),
        ]

        result = publisher.ensure_space_repository(api, "owner/space")

        self.assertEqual(
            "CREATED_AND_WRITE_CONFIRMED", result["state"]
        )
        self.assertTrue(result["created"])
        self.assertEqual("public", result["visibility_on_create"])
        api.create_repo.assert_called_once_with(
            repo_id="owner/space",
            repo_type="space",
            space_sdk="docker",
            private=False,
            exist_ok=True,
        )
        api.auth_check.assert_called_once_with(
            repo_id="owner/space",
            repo_type="space",
            write=True,
        )

    def test_missing_static_space_uses_static_sdk(self) -> None:
        api = Mock()
        api.space_info.side_effect = [
            self._missing_space(),
            SimpleNamespace(
                id="owner/space", sdk="static", sha=REVISION,
                runtime=SimpleNamespace(volumes=[]),
            ),
        ]

        result = publisher.ensure_space_repository(
            api,
            "owner/space",
            static=True,
        )

        self.assertEqual("static", result["sdk"])
        api.create_repo.assert_called_once_with(
            repo_id="owner/space",
            repo_type="space",
            space_sdk="static",
            private=False,
            exist_ok=True,
        )

    def test_static_mode_rejects_unknown_or_docker_topology_before_writes(self) -> None:
        cases = [
            ("docker", REVISION, {"Dockerfile", "default.conf"}, "static SDK"),
            (None, REVISION, set(), "static SDK"),
            ("static", "main", set(), "exact Hub parent"),
            ("static", REVISION, {"Dockerfile"}, "Docker runtime files"),
            ("static", REVISION, {"default.conf"}, "Docker runtime files"),
        ]
        for sdk, revision, remote_files, error in cases:
            with self.subTest(sdk=sdk, revision=revision, remote_files=remote_files):
                api = Mock()
                api.space_info.return_value = SimpleNamespace(id="owner/space", sdk=sdk, sha=revision)
                api.list_repo_files.return_value = list(remote_files)
                with patch("huggingface_hub.HfApi", return_value=api), self.assertRaisesRegex(
                    publisher.PublishError, error
                ):
                    publisher.publish_and_verify(
                        {"repo_id": "owner/space", "files": {"index.html": {}}},
                        token="test", source_dir=publisher.ROOT, smoke_paths=["/"],
                        wait_seconds=6, static=True, clear_space_volumes=True,
                    )
                api.create_repo.assert_not_called()
                api.create_commit.assert_not_called()
                api.delete_space_volumes.assert_not_called()
                api.add_space_variable.assert_not_called()
                if sdk == "static" and revision == REVISION:
                    api.list_repo_files.assert_called_once_with(
                        repo_id="owner/space", repo_type="space", revision=REVISION
                    )
                else:
                    api.list_repo_files.assert_not_called()

    def test_static_unauthorized_lookup_cannot_create_a_space(self) -> None:
        api = Mock()
        req = httpx.Request("GET", "https://huggingface.co/api/spaces/owner/space")
        api.space_info.side_effect = RepositoryNotFoundError(
            "denied", response=httpx.Response(401, request=req)
        )
        with self.assertRaisesRegex(publisher.PublishError, "lookup denied"):
            publisher.ensure_space_repository(api, "owner/space", static=True)
        api.create_repo.assert_not_called()

    def test_legacy_volume_removal_is_observed(self) -> None:
        api = Mock()
        api.space_info.side_effect = [
            SimpleNamespace(
                runtime=SimpleNamespace(
                    volumes=[SimpleNamespace(source="owner/model")]
                )
            ),
            SimpleNamespace(runtime=SimpleNamespace(volumes=[])),
        ]
        result = publisher.clear_legacy_space_volumes(
            api,
            "owner/space",
            wait_seconds=1,
        )
        self.assertEqual("CLEARED_AND_OBSERVED", result["state"])
        self.assertEqual(1, result["before_count"])
        self.assertEqual(0, result["after_count"])
        api.delete_space_volumes.assert_called_once_with(repo_id="owner/space")
        api.get_space_runtime.assert_not_called()

    def test_read_only_volume_observation_keeps_missing_metadata_unknown(self) -> None:
        for runtime in (None, SimpleNamespace(), SimpleNamespace(volumes=None)):
            with self.subTest(runtime=runtime):
                self.assertEqual(
                    {"state": "UNKNOWN", "count": None},
                    publisher.observe_space_volumes(SimpleNamespace(runtime=runtime)),
                )
        self.assertEqual(
            {"state": "OBSERVED_ZERO", "count": 0},
            publisher.observe_space_volumes(
                SimpleNamespace(runtime=SimpleNamespace(volumes=[]))
            ),
        )

    def test_read_only_volume_guard_blocks_explicit_attachment_before_commit(self) -> None:
        api = Mock()
        api.space_info.return_value = SimpleNamespace(
            runtime=SimpleNamespace(volumes=[SimpleNamespace(source="owner/model")])
        )
        plan = {"repo_id": "owner/space"}
        with patch("huggingface_hub.HfApi", return_value=api), \
                patch("publish_hf_space.ensure_space_repository", return_value={}):
            with self.assertRaisesRegex(
                publisher.PublishError, "explicitly attached volume"
            ):
                publisher.publish_and_verify(
                    plan, token="controlled-publisher-test", source_dir=publisher.ROOT,
                    smoke_paths=["/live"], wait_seconds=6, static=False,
                    clear_space_volumes=False, reject_attached_space_volumes=True,
                )
        api.create_commit.assert_not_called()
        api.delete_space_volumes.assert_not_called()
        api.list_repo_files.assert_not_called()

    def test_model_lab_workflow_uses_read_only_volume_guard(self) -> None:
        workflow = (publisher.ROOT / ".github/workflows/publish-model-inference-lab.yml")
        text = workflow.read_text(encoding="utf-8")
        self.assertIn("--reject-attached-space-volumes", text)
        self.assertNotIn("--clear-space-volumes", text)
        self.assertIn("tools/test_publish_hf_space.py", text)
        self.assertIn('"PyYAML==6.0.3"', text)

    def test_exact_runtime_wait_can_require_final_zero_volumes(self) -> None:
        api = Mock()
        info = SimpleNamespace(
            sha="b" * 40,
            runtime=SimpleNamespace(stage="RUNNING", volumes=[]),
        )
        api.space_info.return_value = info
        with patch("publish_hf_space.time.sleep") as sleep:
            observed = publisher.wait_for_exact_running_space(
                api,
                "owner/space",
                "b" * 40,
                wait_seconds=1,
                require_zero_volumes=True,
            )
        self.assertIs(info, observed)
        self.assertEqual(2, api.space_info.call_count)
        sleep.assert_called_once()
        self.assertGreater(sleep.call_args.args[0], 0)
        self.assertLessEqual(sleep.call_args.args[0], 1)

    def test_final_volume_reconciliation_restarts_changed_runtime(self) -> None:
        api = Mock()
        info = SimpleNamespace(
            sha="b" * 40,
            runtime=SimpleNamespace(stage="RUNNING", volumes=[]),
        )
        api.space_info.side_effect = [
            SimpleNamespace(
                runtime=SimpleNamespace(
                    volumes=[SimpleNamespace(source="owner/model")]
                )
            ),
            SimpleNamespace(runtime=SimpleNamespace(volumes=[])),
            SimpleNamespace(runtime=SimpleNamespace(
                stage="BUILDING", raw={"domains": [{"stage": "BUILDING"}]},
            )),
            info,
            info,
        ]
        with patch("publish_hf_space.time.sleep"):
            evidence, observed = publisher.reconcile_final_space_volumes(
                api,
                "owner/space",
                "b" * 40,
                wait_seconds=1,
            )
        self.assertIs(info, observed)
        self.assertTrue(evidence["restart_requested"])
        self.assertTrue(evidence["restart_transition"]["observed"])
        self.assertEqual("BUILDING", evidence["restart_transition"]["runtime_stage"])
        self.assertEqual(0, evidence["final_count"])
        api.delete_space_volumes.assert_called_once_with(repo_id="owner/space")
        api.restart_space.assert_called_once_with(repo_id="owner/space")



class PublishedByteVerificationTests(unittest.TestCase):
    def _files(self, **contents: bytes) -> dict[str, dict[str, object]]:
        return {
            name: {"sha256": publisher.sha256_bytes(data), "size": len(data)}
            for name, data in contents.items()
        }

    def test_payload_files_require_exact_bytes(self) -> None:
        import tempfile
        from pathlib import Path

        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory)
            (source / "Dockerfile").write_bytes(b"FROM scratch\n")
            files = self._files(Dockerfile=b"FROM scratch\n")
            receipt = publisher.verify_published_bytes(
                files, source, lambda target: b"FROM scratch\n"
            )
            self.assertEqual({}, receipt)
            with self.assertRaisesRegex(publisher.PublishError, "byte mismatch: Dockerfile"):
                publisher.verify_published_bytes(files, source, lambda target: b"FROM other\n")

    def test_gitattributes_accepts_hub_appended_lfs_rules_only(self) -> None:
        import tempfile
        from pathlib import Path

        source_text = b"* -text\nrelease.zip -filter -diff -merge -text\n"
        published = source_text + b"release.zip filter=lfs diff=lfs merge=lfs -text\n"
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory)
            (source / ".gitattributes").write_bytes(source_text)
            files = self._files(**{".gitattributes": source_text})
            receipt = publisher.verify_published_bytes(files, source, lambda target: published)
            entry = receipt[".gitattributes"]
            self.assertEqual("SOURCE_LINES_PRESENT_NOT_BYTE_PARITY", entry["verification"])
            self.assertEqual(publisher.sha256_bytes(source_text), entry["source_sha256"])
            self.assertEqual(publisher.sha256_bytes(published), entry["published_sha256"])
            self.assertEqual(
                ["release.zip filter=lfs diff=lfs merge=lfs -text"], entry["hub_appended_lines"]
            )
            with self.assertRaisesRegex(publisher.PublishError, "missing="):
                publisher.verify_published_bytes(files, source, lambda target: b"* -text\n")
            with self.assertRaisesRegex(publisher.PublishError, "foreign="):
                publisher.verify_published_bytes(
                    files, source, lambda target: source_text + b"secret.bin -text\n"
                )


LIVE_GITATTRIBUTES = (
    "* -text\n"
    "*.zip filter=lfs diff=lfs merge=lfs -text\n"
    "release.zip filter=lfs diff=lfs merge=lfs -text\n"
)
REGRESSED_GITATTRIBUTES = "* -text\nrelease.zip -filter -diff -merge -text\n"
FOUNDATION_DIGEST = "869e318dd5f328205dd181ee836ef267bd2ae278f6430a9e8ddc661fbc689d03"


def lfs_pointer(oid: str, size: int) -> bytes:
    return f"version https://git-lfs.github.com/spec/v1\noid sha256:{oid}\nsize {size}\n".encode()


class FrozenLfsArchivePublicationTests(unittest.TestCase):
    ARCHIVE = b"PK\x03\x04 frozen archive bytes"

    def setUp(self) -> None:
        import tempfile
        from pathlib import Path

        self._directory = tempfile.TemporaryDirectory()
        self.addCleanup(self._directory.cleanup)
        self.source = Path(self._directory.name)
        self.digest = publisher.sha256_bytes(self.ARCHIVE)
        (self.source / ".gitattributes").write_text(LIVE_GITATTRIBUTES, encoding="utf-8")
        (self.source / "release.zip").write_bytes(self.ARCHIVE)

    def files(self, *, pointer_oid: str | None = None) -> dict:
        files = {
            ".gitattributes": {"sha256": publisher.sha256_bytes(LIVE_GITATTRIBUTES.encode()),
                               "size": len(LIVE_GITATTRIBUTES)},
            "release.zip": {"sha256": self.digest, "size": len(self.ARCHIVE)},
        }
        if pointer_oid is not None:
            files["release.zip"]["lfs_pointer"] = {"oid": pointer_oid, "size": len(self.ARCHIVE)}
        return files

    def test_live_gitattributes_routes_release_zip_through_lfs(self) -> None:
        self.assertEqual({"filter": "lfs", "diff": "lfs", "merge": "lfs"},
                         publisher.require_lfs_routing(LIVE_GITATTRIBUTES, "release.zip"))
        repository = (publisher.ROOT / "spaces" / "szl-foundation-confirmation" / ".gitattributes")
        self.assertEqual(LIVE_GITATTRIBUTES, repository.read_text(encoding="utf-8"))
        publisher.require_lfs_routing(repository.read_text(encoding="utf-8"), "release.zip")

    def test_gitattributes_that_disable_lfs_are_refused(self) -> None:
        for text in (REGRESSED_GITATTRIBUTES, "* -text\n", LIVE_GITATTRIBUTES + "release.zip -filter\n",
                     LIVE_GITATTRIBUTES + "*.zip binary\n", LIVE_GITATTRIBUTES + "release.zip !filter\n",
                     "*.zip filter=lfs\n"):
            with self.subTest(text=text):
                with self.assertRaisesRegex(publisher.PublishError, "does not route release.zip through LFS"):
                    publisher.require_lfs_routing(text, "release.zip")

    def test_frozen_archive_is_bound_before_upload(self) -> None:
        evidence = publisher.verify_frozen_archives_before(
            self.files(pointer_oid=self.digest), self.source, {"release.zip": self.digest})
        item = evidence["release.zip"]
        self.assertTrue(item["verified_before_upload"])
        self.assertFalse(item["verified_after_publish"])
        self.assertEqual(self.digest, item["lfs_pointer_oid"])

    def test_frozen_archive_failures_before_upload(self) -> None:
        cases = [
            ({"release.zip": "0" * 64}, self.files(), "digest mismatch before upload"),
            ({"release.zip": self.digest}, self.files(pointer_oid="1" * 64), "pointer oid mismatch"),
            ({"absent.zip": self.digest}, self.files(), "not a tracked Space file"),
        ]
        for frozen, files, message in cases:
            with self.subTest(message=message):
                with self.assertRaisesRegex(publisher.PublishError, message):
                    publisher.verify_frozen_archives_before(files, self.source, frozen)
        (self.source / ".gitattributes").write_text(REGRESSED_GITATTRIBUTES, encoding="utf-8")
        with self.assertRaisesRegex(publisher.PublishError, "does not route"):
            publisher.verify_frozen_archives_before(self.files(), self.source, {"release.zip": self.digest})
        files = self.files()
        del files[".gitattributes"]
        with self.assertRaisesRegex(publisher.PublishError, "require a tracked Space .gitattributes"):
            publisher.verify_frozen_archives_before(files, self.source, {"release.zip": self.digest})

    def test_frozen_archive_is_reverified_after_publication(self) -> None:
        evidence = publisher.verify_frozen_archives_before(
            self.files(), self.source, {"release.zip": self.digest})
        published = {".gitattributes": LIVE_GITATTRIBUTES.encode(), "release.zip": self.ARCHIVE}
        result = publisher.verify_frozen_archives_after(evidence, published.__getitem__)
        self.assertTrue(result["release.zip"]["verified_after_publish"])
        for broken, message in (
            ({**published, "release.zip": lfs_pointer(self.digest, len(self.ARCHIVE))}, "published frozen archive digest mismatch"),
            ({**published, ".gitattributes": REGRESSED_GITATTRIBUTES.encode()}, "does not route"),
        ):
            with self.subTest(message=message):
                fresh = publisher.verify_frozen_archives_before(
                    self.files(), self.source, {"release.zip": self.digest})
                with self.assertRaisesRegex(publisher.PublishError, message):
                    publisher.verify_frozen_archives_after(fresh, broken.__getitem__)

    def test_frozen_archive_declarations_are_exact(self) -> None:
        self.assertEqual({"release.zip": FOUNDATION_DIGEST},
                         publisher.parse_frozen_archives([f"release.zip={FOUNDATION_DIGEST}"]))
        for value in ("release.zip", f"={FOUNDATION_DIGEST}", "release.zip=abc", f"/release.zip={FOUNDATION_DIGEST}",
                      f"../release.zip={FOUNDATION_DIGEST}", f"release.zip={FOUNDATION_DIGEST.upper()}"):
            with self.subTest(value=value):
                with self.assertRaisesRegex(publisher.PublishError, "invalid --frozen-archive"):
                    publisher.parse_frozen_archives([value])
        with self.assertRaisesRegex(publisher.PublishError, "invalid --frozen-archive"):
            publisher.parse_frozen_archives([f"release.zip={FOUNDATION_DIGEST}"] * 2)

    def test_pointer_is_never_uploaded_in_place_of_the_archive(self) -> None:
        source = publisher.ROOT / "spaces" / "szl-foundation-confirmation"
        ls_files = b"\0".join(path.encode() for path in (
            "spaces/szl-foundation-confirmation/README.md",
            "spaces/szl-foundation-confirmation/Dockerfile",
            "spaces/szl-foundation-confirmation/release.zip",
        )) + b"\0"
        result = subprocess.CompletedProcess([], 0, stdout=ls_files, stderr=b"")
        pointer = lfs_pointer(FOUNDATION_DIGEST, 2893790)
        real_read = publisher.Path.read_bytes

        def read(path):
            return pointer if path.name == "release.zip" else real_read(path)

        with patch("publish_hf_space.subprocess.run", return_value=result), \
                patch.object(publisher.Path, "read_bytes", autospec=True, side_effect=read):
            with self.assertRaisesRegex(publisher.PublishError, "LFS object not materialized"):
                publisher.build_plan(source, "owner/space", REVISION)

    def test_materialized_bytes_must_match_the_committed_pointer(self) -> None:
        source = publisher.ROOT / "spaces" / "szl-foundation-confirmation"
        paths = ["spaces/szl-foundation-confirmation/README.md",
                 "spaces/szl-foundation-confirmation/Dockerfile",
                 "spaces/szl-foundation-confirmation/release.zip"]
        real_read = publisher.Path.read_bytes

        def read(path):
            return self.ARCHIVE if path.name == "release.zip" else real_read(path)

        for oid, expected_error in ((self.digest, None), ("2" * 64, "do not match the committed pointer")):
            committed = lfs_pointer(oid, len(self.ARCHIVE))

            def run(argv, **kwargs):
                if argv[:2] == ["git", "ls-files"]:
                    return subprocess.CompletedProcess(argv, 0, stdout=b"\0".join(p.encode() for p in paths) + b"\0")
                if argv[:2] == ["git", "check-attr"]:
                    out = b"".join(p.encode() + b"\0filter\0" + (b"lfs" if p.endswith(".zip") else b"unspecified") + b"\0"
                                   for p in paths)
                    return subprocess.CompletedProcess(argv, 0, stdout=out)
                if argv[:2] == ["git", "cat-file"]:
                    return subprocess.CompletedProcess(argv, 0, stdout=committed)
                raise AssertionError(argv)

            with self.subTest(oid=oid), patch("publish_hf_space.subprocess.run", side_effect=run), \
                    patch.object(publisher.Path, "read_bytes", autospec=True, side_effect=read):
                if expected_error:
                    with self.assertRaisesRegex(publisher.PublishError, expected_error):
                        publisher.build_plan(source, "owner/space", REVISION)
                else:
                    plan = publisher.build_plan(source, "owner/space", REVISION)
                    self.assertEqual({"oid": oid, "size": len(self.ARCHIVE)}, plan["files"]["release.zip"]["lfs_pointer"])


class RuntimeSourceRolloutTests(unittest.TestCase):
    """A saved Space variable can precede the running process's observation."""

    def setUp(self):
        self.clock = 0.0
        self.session = Mock()
        self.origin = "https://owner-space.hf.space"

    def _response(self, revision=REVISION, *, status=200, minted=False, state="OBSERVED"):
        response = Mock(status_code=status)
        response.json.return_value = {
            "build": {"state": state, "revision": revision},
            "receipt_minted": minted,
        }
        return response

    def _sleep(self, seconds):
        self.clock += seconds

    def _wait(self, deadline=6):
        with patch("publish_hf_space.time.monotonic", side_effect=lambda: self.clock), \
                patch("publish_hf_space.time.sleep", side_effect=self._sleep):
            return publisher.wait_for_exact_runtime_source(
                self.session, self.origin, REVISION, deadline=deadline,
            )

    def test_old_running_source_is_waited_for_then_exact_source_is_admitted(self):
        self.session.get.side_effect = [self._response("b" * 40), self._response()]
        build, evidence = self._wait()
        self.assertEqual(REVISION, build["build"]["revision"])
        self.assertEqual(2, evidence["attempts"])
        self.assertEqual(["b" * 40, REVISION], evidence["observed_revisions"])
        self.assertGreater(evidence["elapsed_seconds"], 0)
        self.assertTrue(all(call.kwargs["allow_redirects"] is False
                            for call in self.session.get.call_args_list))

    def test_permanently_wrong_source_exhausts_the_shared_budget(self):
        self.session.get.return_value = self._response("b" * 40)
        with self.assertRaisesRegex(publisher.PublishError, "runtime source binding.*deadline"):
            self._wait()
        self.assertEqual(6, self.clock)
        self.assertEqual([6, 4, 2], [call.kwargs["timeout"]
                                    for call in self.session.get.call_args_list])

    def test_invalid_json_and_temporary_restart_http503_can_recover(self):
        invalid = Mock(status_code=200)
        invalid.json.side_effect = ValueError("Controlled invalid JSON")
        self.session.get.side_effect = [invalid, self._response(status=503), self._response()]
        build, evidence = self._wait()
        self.assertEqual(REVISION, build["build"]["revision"])
        self.assertEqual(3, evidence["attempts"])

    def test_unknown_source_or_minted_receipt_is_never_admitted(self):
        for response in [self._response(state="UNKNOWN"), self._response(minted=True)]:
            with self.subTest(response=response):
                self.clock = 0
                self.session.get.return_value = response
                with self.assertRaises(publisher.PublishError):
                    self._wait(deadline=2)

    def test_redirect_is_not_followed_or_admitted_even_with_matching_json(self):
        self.session.get.return_value = self._response(status=302)
        with self.assertRaises(publisher.PublishError):
            self._wait(deadline=2)
        self.session.get.assert_called_once_with(
            self.origin + "/api/build-info", timeout=2, allow_redirects=False,
        )

    def test_spent_hub_budget_does_not_start_another_runtime_wait(self):
        self.clock = 10
        with self.assertRaises(publisher.PublishError):
            self._wait(deadline=6)
        self.session.get.assert_not_called()

    def test_exact_response_after_the_deadline_is_still_not_admitted(self):
        def late_response(*args, **kwargs):
            self.clock = 7
            return self._response()
        self.session.get.side_effect = late_response
        with self.assertRaises(publisher.PublishError):
            self._wait(deadline=6)
        self.session.get.assert_called_once()

    def test_nonobject_json_is_waited_for_without_assuming_source_identity(self):
        invalid = Mock(status_code=200)
        invalid.json.return_value = ["not a build identity"]
        self.session.get.side_effect = [invalid, self._response()]
        build, evidence = self._wait()
        self.assertEqual(REVISION, build["build"]["revision"])
        self.assertEqual(2, evidence["attempts"])

    def test_foundation_workflow_watches_the_publisher_and_its_controls(self):
        import yaml
        data = yaml.safe_load((publisher.ROOT / ".github/workflows/foundation-runtime.yml")
                              .read_text(encoding="utf-8"))
        events = data.get("on", data.get(True))
        for event in ("pull_request", "push"):
            with self.subTest(event=event):
                self.assertIn("tools/publish_hf_space.py", events[event]["paths"])
                self.assertIn("tools/test_publish_hf_space.py", events[event]["paths"])

    def test_publication_passes_only_the_budget_remaining_after_hub_wait(self):
        api = Mock()
        api.space_info.return_value = SimpleNamespace(
            runtime=SimpleNamespace(volumes=None),
        )
        api.list_repo_files.return_value = []
        api.create_commit.return_value = SimpleNamespace(oid="c" * 40)
        api.get_space_variables.return_value = {
            "SZL_GITHUB_SOURCE_REVISION": {"value": REVISION},
        }
        plan = {"repo_id": "owner/space", "files": {}, "source_revision": REVISION,
                "source_revision_variable": "SZL_GITHUB_SOURCE_REVISION"}
        info = SimpleNamespace(sha="c" * 40, runtime=SimpleNamespace(stage="RUNNING"))

        def hub_wait(*args, **kwargs):
            self.clock = 4
            return info

        response = self._response()
        response.content = b"{}"
        response.headers = {"content-type": "application/json"}
        self.session.get.return_value = response
        with patch("huggingface_hub.HfApi", return_value=api), \
                patch("publish_hf_space.ensure_space_repository", return_value={}), \
                patch("publish_hf_space.wait_for_exact_running_space", side_effect=hub_wait), \
                patch("requests.Session", return_value=self.session), \
                patch("publish_hf_space.time.monotonic", side_effect=lambda: self.clock):
            result = publisher.publish_and_verify(
                plan, token="controlled-publisher-test", source_dir=publisher.ROOT,
                smoke_paths=["/live"], wait_seconds=6, static=False, clear_space_volumes=False,
                reject_attached_space_volumes=True,
            )
        self.assertEqual(REVISION, result["live"]["source_revision"])
        self.assertEqual("UNKNOWN", result["volume_observation"]["pre_publish"]["state"])
        self.assertEqual("UNKNOWN", result["volume_observation"]["post_publish"]["state"])
        api.delete_space_volumes.assert_not_called()
        self.assertEqual(2, self.session.get.call_args_list[0].kwargs["timeout"])
        self.assertTrue(result["runtime_source_wait"]["shared_publication_deadline"])

    def test_volume_reconciliation_cannot_reset_an_already_consumed_budget(self):
        api = Mock()
        api.space_info.return_value = SimpleNamespace(
            sha="c" * 40, runtime=SimpleNamespace(stage="RUNNING", volumes=[]),
        )
        def clearing(*args, **kwargs):
            self.assertEqual(6, kwargs["deadline"])
            self.clock = 4
            return {"before_count": 0, "after_count": 0}
        with patch("publish_hf_space.time.monotonic", side_effect=lambda: self.clock), \
                patch("publish_hf_space.time.sleep", side_effect=self._sleep), \
                patch("publish_hf_space.clear_legacy_space_volumes", side_effect=clearing):
            with self.assertRaises(publisher.PublishError):
                publisher.reconcile_final_space_volumes(
                    api, "owner/space", "c" * 40, wait_seconds=100, deadline=6,
                )
        self.assertEqual(6, self.clock)
        self.assertEqual(2, api.space_info.call_args.kwargs["timeout"])

    def test_unknown_domain_stage_does_not_prove_a_restart_transition(self):
        api = Mock()
        api.space_info.return_value = SimpleNamespace(
            runtime=SimpleNamespace(stage="RUNNING", raw={"domains": [{}]}),
        )
        with patch("publish_hf_space.time.monotonic", side_effect=lambda: self.clock), \
                patch("publish_hf_space.time.sleep", side_effect=self._sleep):
            with self.assertRaises(publisher.PublishError):
                publisher.wait_for_space_restart_transition(
                    api, "owner/space", wait_seconds=100, deadline=2,
                )
        self.assertEqual(2, self.clock)


if __name__ == "__main__":
    unittest.main(verbosity=2)

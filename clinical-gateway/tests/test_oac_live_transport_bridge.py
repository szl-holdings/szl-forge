from __future__ import annotations

from datetime import datetime, timedelta, timezone
from io import BytesIO
import ipaddress
import json
from pathlib import Path
import socket
import ssl
import sys
import tempfile
import threading
import time
import unittest
from unittest.mock import Mock, patch
import urllib.error
import urllib.request

from cryptography import x509
from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import rsa
from cryptography.x509.oid import ExtendedKeyUsageOID, NameOID


sys.path.insert(0, str(Path(__file__).resolve().parent))

from oac_live_transport_bridge import (
    FileDropTransport,
    IngestOutcome,
    IngestRejected,
    LiveTransportRuntime,
    MLLPClientReceiverTransport,
    MLLPListenerTransport,
    NoRedirectHandler,
    RestPollingTransport,
    TransportDrainPending,
    TransportFailure,
    binding_lookup_token,
    build_mllp_ack,
)


def hl7_frame(
    control_id: str = "CONTROL-123",
    patient_id: str = "PATIENT-SECRET",
    order_id: str = "ORDER-SECRET",
    version: str = "2.5.1",
) -> bytes:
    body = (
        "MSH|^~\\&|LIAT|LAB|HOST|FAC|20260904120000-0400||"
        f"ORU^R30^ORU_R30|{control_id}|P|{version}\r"
        f"PID|||{patient_id}\r"
        "ORC|RE\r"
        f"OBR|1|{order_id}\r"
        "NTE|1\r"
        "OBX|1\r"
    ).encode("ascii")
    return b"\x0b" + body + b"\x1c\r"


def live_shadow_frame(
    *,
    include_patient_name: bool = False,
    subject_token: str = "DEID-SUBJECT01",
    order_token: str = "DEID-ORDER0001",
    report_token: str = "DEID-REPORT001",
    control_id: str = "TECH-MSG-001",
) -> bytes:
    msh = ["MSH"] + [""] * 17
    msh[1] = "^~\\&"
    msh[2] = "LIAT-DEID"
    msh[3] = "SITE-DEID"
    msh[6] = "20260904090000-0400"
    msh[8] = "ORU^R30^ORU_R30"
    msh[9] = control_id
    msh[10] = "P"
    msh[11] = "2.5"
    msh[17] = "UNICODE UTF-8"

    pid = ["PID"] + [""] * 5
    pid[3] = subject_token
    if include_patient_name:
        pid[5] = "PERSON^NAME"

    orc = ["ORC", "NW"]
    obr = ["OBR"] + [""] * 25
    obr[1] = "1"
    obr[2] = order_token
    obr[3] = report_token
    obr[4] = "SITE-FLU^Site configured influenza assay^urn:szl:site:assay"
    obr[7] = "20260904085900-0400"
    obr[11] = "O"
    obr[22] = "20260904090000-0400"
    obr[25] = "F"
    nte = [
        "NTE",
        "1",
        "L",
        "Run=RUN001;Device=LIAT001;Version=3.5.0;Tube=TUBE001;TubeExp=2099-01-01",
    ]
    obx = ["OBX"] + [""] * 11
    obx[1] = "1"
    obx[2] = "ST"
    obx[3] = "FLU-A-B^Influenza A/B result^urn:szl:site:observation"
    obx[5] = "Not detected"
    obx[11] = "F"
    body = ("\r".join("|".join(segment) for segment in (msh, pid, orc, obr, nte, obx)) + "\r").encode()
    return b"\x0b" + body + b"\x1c\r"


def wait_for(predicate, timeout: float = 10.0) -> bool:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return True
        time.sleep(0.02)
    return bool(predicate())


def write_ephemeral_localhost_certificate(root: Path) -> tuple[Path, Path]:
    key = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    subject = x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, "localhost")])
    now = datetime.now(timezone.utc)
    certificate = (
        x509.CertificateBuilder()
        .subject_name(subject)
        .issuer_name(subject)
        .public_key(key.public_key())
        .serial_number(x509.random_serial_number())
        .not_valid_before(now - timedelta(minutes=1))
        .not_valid_after(now + timedelta(hours=1))
        .add_extension(
            x509.SubjectAlternativeName(
                [
                    x509.DNSName("localhost"),
                    x509.IPAddress(ipaddress.ip_address("127.0.0.1")),
                ]
            ),
            critical=False,
        )
        .add_extension(x509.BasicConstraints(ca=False, path_length=None), critical=True)
        .add_extension(
            x509.ExtendedKeyUsage([ExtendedKeyUsageOID.SERVER_AUTH]),
            critical=False,
        )
        .sign(key, hashes.SHA256())
    )
    certificate_path = root / "localhost-test-cert.pem"
    key_path = root / "localhost-test-key.pem"
    certificate_path.write_bytes(certificate.public_bytes(serialization.Encoding.PEM))
    key_path.write_bytes(
        key.private_bytes(
            serialization.Encoding.PEM,
            serialization.PrivateFormat.PKCS8,
            serialization.NoEncryption(),
        )
    )
    return certificate_path, key_path


class AckTests(unittest.TestCase):
    def test_ack_is_deterministic_and_does_not_echo_patient_data(self) -> None:
        inbound = hl7_frame()
        first = build_mllp_ack(inbound, "AA", timestamp="20260904160000+0000")
        second = build_mllp_ack(inbound, "AA", timestamp="20260904160000+0000")
        self.assertEqual(first, second)
        self.assertIn(b"ACK^R33^ACK", first)
        self.assertIn(b"MSA|AA|CONTROL-123|NONE", first)
        self.assertNotIn(b"PATIENT-SECRET", first)
        self.assertNotIn(b"ERR|", first)

    def test_error_ack_has_err_segment(self) -> None:
        result = build_mllp_ack(
            hl7_frame(), "AE", "STORE_FAILED", timestamp="20260904160000+0000"
        )
        self.assertIn(b"MSA|AE|CONTROL-123|STORE_FAILED", result)
        self.assertIn(b"ERR|||STORE_FAILED^OAC^99OAC|E", result)


class ListenerTests(unittest.TestCase):
    def _exchange(
        self,
        ingest,
        control_id: str = "CONTROL-123",
        *,
        version: str = "2.5.1",
        extra_config: dict[str, object] | None = None,
    ) -> tuple[bytes, MLLPListenerTransport]:
        stop = threading.Event()
        config: dict[str, object] = {
            "bind_host": "127.0.0.1",
            "bind_port": 0,
            "socket_timeout": 0.1,
            "idle_timeout": 1.0,
            "ingest_timeout": 2.0,
            "queue_capacity": 2,
        }
        config.update(extra_config or {})
        transport = MLLPListenerTransport(
            "listener-test",
            config,
            ingest,
            stop_event=stop,
        )
        transport.start()
        self.assertIsNotNone(transport.bound_port)
        with socket.create_connection(("127.0.0.1", int(transport.bound_port)), timeout=2.0) as client:
            client.settimeout(2.0)
            client.sendall(hl7_frame(control_id=control_id, version=version))
            response = b""
            while not response.endswith(b"\x1c\r"):
                response += client.recv(4096)
        transport.stop()
        return response, transport

    def test_listener_sends_aa_only_after_ingest_success(self) -> None:
        seen: list[bytes] = []

        def ingest(raw: bytes, metadata: dict[str, object]) -> dict[str, object]:
            seen.append(raw)
            self.assertEqual(metadata["kind"], "mllp-listener")
            return {"ok": True}

        response, transport = self._exchange(ingest)
        self.assertEqual(seen, [hl7_frame()])
        self.assertIn(b"MSA|AA|CONTROL-123|INGESTED", response)
        status = transport.status().asdict()
        self.assertEqual(status["messages_succeeded"], 1)
        self.assertEqual(status["operational_mode"], "live-shadow")
        self.assertFalse(status["site_validated"])
        self.assertFalse(status["clinical_use_authorized"])
        self.assertFalse(status["device_commands_enabled"])

    def test_listener_sends_ae_with_err_after_ingest_failure(self) -> None:
        def ingest(_raw: bytes, _metadata: dict[str, object]) -> dict[str, object]:
            return {"ok": False, "code": "STORE_FAILED"}

        response, transport = self._exchange(ingest, "CONTROL-FAIL")
        self.assertIn(b"MSA|AE|CONTROL-FAIL|STORE_FAILED", response)
        self.assertIn(b"ERR|||STORE_FAILED^OAC^99OAC|E", response)
        self.assertEqual(transport.status().messages_failed, 1)

    def test_listener_never_acknowledges_ambiguous_ingest_success(self) -> None:
        for result in (None, {}, {"ok": 1}, {"ok": "false"}):
            with self.subTest(result=result):
                response, transport = self._exchange(
                    lambda _raw, _metadata: result,
                    "CONTROL-AMBIGUOUS",
                )
                self.assertIn(b"MSA|AE|CONTROL-AMBIGUOUS|INVALID_INGEST_RESULT", response)
                self.assertNotIn(b"MSA|AA|", response)
                self.assertEqual(transport.status().messages_succeeded, 0)

    def test_status_never_includes_exception_details(self) -> None:
        def ingest(_raw: bytes, _metadata: dict[str, object]) -> None:
            raise RuntimeError(r"patient PATIENT-SECRET at C:\secret\result.hl7")

        _response, transport = self._exchange(ingest, "CONTROL-REDACT")
        status_text = str(transport.status().asdict())
        self.assertNotIn("PATIENT-SECRET", status_text)
        self.assertNotIn("result.hl7", status_text)
        self.assertIn("INGEST_EXCEPTION:RuntimeError", status_text)

    def test_non_loopback_requires_explicit_gate(self) -> None:
        with self.assertRaises(TransportFailure):
            MLLPListenerTransport(
                "unsafe-bind",
                {"bind_host": "0.0.0.0", "bind_port": 0},
                lambda _raw, _meta: None,
                stop_event=threading.Event(),
            )

    def test_pinned_version_mismatch_is_rejected_before_ingest(self) -> None:
        seen: list[bytes] = []

        def ingest(raw: bytes, _metadata: dict[str, object]) -> dict[str, object]:
            seen.append(raw)
            return {"ok": True}

        response, transport = self._exchange(
            ingest,
            "CONTROL-VERSION",
            version="2.5.1",
            extra_config={"required_hl7_version": "2.5"},
        )
        self.assertEqual(seen, [])
        self.assertIn(b"MSA|AR|CONTROL-VERSION|HL7_VERSION_DENIED", response)
        self.assertIn(b"|2.5\rMSA|", response)
        self.assertEqual(transport.status().messages_failed, 1)

    def test_single_message_connection_processes_only_first_buffered_frame(self) -> None:
        seen: list[bytes] = []

        def ingest(raw: bytes, _metadata: dict[str, object]) -> dict[str, object]:
            seen.append(raw)
            return {"ok": True}

        transport = MLLPListenerTransport(
            "single-message-test",
            {
                "bind_host": "127.0.0.1",
                "bind_port": 0,
                "socket_timeout": 0.1,
                "idle_timeout": 1.0,
                "ingest_timeout": 2.0,
                "single_message_per_connection": True,
            },
            ingest,
            stop_event=threading.Event(),
        )
        self.assertTrue(transport.single_message_per_connection)
        transport.start()
        self.assertIsNotNone(transport.bound_port)
        first = hl7_frame(control_id="CONTROL-FIRST")
        second = hl7_frame(control_id="CONTROL-SECOND")
        with socket.create_connection(("127.0.0.1", int(transport.bound_port)), timeout=2.0) as client:
            client.settimeout(2.0)
            client.sendall(first + second)
            response = b""
            while not response.endswith(b"\x1c\r"):
                response += client.recv(4096)
        self.assertTrue(wait_for(lambda: len(seen) == 1))
        transport.stop()
        self.assertEqual(seen, [first])
        self.assertIn(b"MSA|AA|CONTROL-FIRST|INGESTED", response)
        self.assertNotIn(b"CONTROL-SECOND", response)

    def test_rejection_consumes_one_message_even_with_more_bytes_available(self) -> None:
        first = hl7_frame(control_id="REJECT")
        second = hl7_frame(control_id="NEXT")
        # One byte beyond the limit, including the MLLP delimiters.
        oversized = first[:-2] + b"x" * (257 - len(first)) + first[-2:]
        for reason, frame, control in (
            ("MLLP_FRAME_TOO_LARGE", oversized, "REJECT"),
            ("INVALID_HL7_ENVELOPE", b"\x0bINVALID\r\x1c\r", "UNKNOWN"),
            ("HL7_VERSION_DENIED", hl7_frame("REJECT", version="2.3"), "REJECT"),
            ("HL7_MESSAGE_TYPE_DENIED", first.replace(b"ORU^R30^ORU_R30", b"ADT^A01"), "REJECT"),
        ):
            for single in (True, False):
                with self.subTest(reason=reason, single=single):
                    transport = MLLPListenerTransport(
                        "ack-boundary",
                        {
                            "bind_host": "127.0.0.1", "bind_port": 0,
                            "required_hl7_version": "2.5.1",
                            "max_frame_bytes": 256,
                            "single_message_per_connection": single,
                        },
                        lambda *_: {"ok": True},
                        stop_event=threading.Event(),
                    )
                    wire = frame + second
                    connection = Mock(spec=socket.socket)
                    # Match the receiver's read limit. Exercise a coalesced
                    # second frame and a split one after an oversized frame.
                    connection.recv.side_effect = [wire[:258], wire[258:], b""]
                    with patch.object(transport, "_submit", return_value=IngestOutcome(True, "INGESTED")) as submit:
                        transport._consume_connection(connection)
                    replies = [call.args[0] for call in connection.sendall.call_args_list]
                    self.assertEqual(len(replies), 1 if single else 2)
                    self.assertIn(f"MSA|AR|{control}|{reason}\r".encode(), replies[0])
                    self.assertIn(b"\rERR|", replies[0])
                    self.assertEqual(transport.status().messages_failed, 1)
                    if single:
                        submit.assert_not_called()
                        connection.recv.assert_called_once()
                    else:
                        submit.assert_called_once()
                        self.assertEqual(submit.call_args.args[0], second)
                        self.assertIn(b"MSA|AA|NEXT|INGESTED", replies[1])

    def test_queue_failure_returns_ae_not_ar(self) -> None:
        transport = MLLPListenerTransport(
            "queue-failure-test",
            {
                "bind_host": "127.0.0.1",
                "bind_port": 0,
                "socket_timeout": 0.1,
                "idle_timeout": 1.0,
                "single_message_per_connection": True,
            },
            lambda _raw, _metadata: {"ok": True},
            stop_event=threading.Event(),
        )
        transport._submit = lambda *_args, **_kwargs: IngestOutcome(  # type: ignore[method-assign]
            False, "INGEST_QUEUE_FULL"
        )
        transport.start()
        self.assertIsNotNone(transport.bound_port)
        with socket.create_connection(("127.0.0.1", int(transport.bound_port)), timeout=2.0) as client:
            client.settimeout(2.0)
            client.sendall(hl7_frame(control_id="CONTROL-QUEUE"))
            response = b""
            while not response.endswith(b"\x1c\r"):
                response += client.recv(4096)
        transport.stop()
        self.assertIn(b"MSA|AE|CONTROL-QUEUE|INGEST_QUEUE_FULL", response)
        self.assertIn(b"ERR|||INGEST_QUEUE_FULL^OAC^99OAC|E", response)
        self.assertNotIn(b"MSA|AR|", response)


class TransportBackpressureTests(unittest.TestCase):
    def _poller(self, ingest, stop: threading.Event, response: bytes) -> RestPollingTransport:
        transport = RestPollingTransport(
            "synthetic-poll",
            {"endpoint": "https://example.invalid/synthetic", "queue_capacity": 1,
             "queue_put_timeout": 0, "poll_interval": 0.05},
            ingest, stop_event=stop,
        )
        def open_response(*args, **kwargs):
            return BytesIO(response)

        transport._opener.open = Mock(side_effect=open_response)
        return transport

    def test_slow_poll_ingest_preserves_burst_order_and_failure(self) -> None:
        entered, release, stop = threading.Event(), threading.Event(), threading.Event()
        received = []
        messages = [f"synthetic-{i}" for i in range(64)]

        def ingest(raw, metadata):
            received.append((raw, metadata["item_index"]))
            if len(received) == 1:
                entered.set()
                release.wait(10)
            if len(received) == len(messages):
                stop.set()
            return {"ok": metadata["item_index"] != 23, "code": "SYNTHETIC_REJECTION"}

        transport = self._poller(ingest, stop, json.dumps(messages).encode())
        transport.start()
        try:
            self.assertTrue(entered.wait(3))
            self.assertFalse(stop.wait(0.2))
            self.assertEqual(transport.status().queue_depth, 0)
            self.assertEqual(transport._opener.open.call_count, 1)
            release.set()
            self.assertTrue(stop.wait(5))
        finally:
            release.set()
            transport.stop()
        self.assertEqual(received, [(v.encode(), i) for i, v in enumerate(messages)])
        self.assertEqual(transport._opener.open.call_count, 1)
        status = transport.status()
        self.assertEqual((status.messages_total, status.messages_succeeded, status.messages_failed), (64, 63, 1))
        self.assertEqual(status.queue_rejected, 0)
        self.assertEqual(status.last_error, "SYNTHETIC_REJECTION")

    def test_poll_stop_accounts_for_unsubmitted_remainder(self) -> None:
        entered, release, stop = threading.Event(), threading.Event(), threading.Event()
        seen = []

        def ingest(raw, metadata):
            seen.append(raw)
            entered.set()
            release.wait(10)
            return {"ok": True}

        transport = self._poller(ingest, stop, b'["first","second","third"]')
        transport.start()
        try:
            self.assertTrue(entered.wait(3))
            stop.set()
            self.assertTrue(wait_for(lambda: not transport.running, timeout=3))
            self.assertEqual(transport.status().messages_failed, 2)
        finally:
            release.set()
            transport.stop()
        self.assertEqual(seen, [b"first"])
        status = transport.status()
        self.assertEqual((status.messages_total, status.messages_succeeded, status.messages_failed), (3, 1, 2))
        self.assertEqual(status.last_error, "REST_BATCH_INTERRUPTED")

    def test_worker_stays_until_in_progress_admission_finishes(self) -> None:
        putting, release, stop = threading.Event(), threading.Event(), threading.Event()
        seen = []

        def ingest(raw, metadata):
            seen.append(raw)
            return {"ok": True}

        transport = self._poller(ingest, stop, b'["admitted"]')
        put = transport._inbound_queue.put

        def gated_put(*args, **kwargs):
            putting.set()
            release.wait(10)
            return put(*args, **kwargs)

        with patch.object(transport._inbound_queue, "put", gated_put):
            transport.start()
            try:
                self.assertTrue(putting.wait(3))
                stop.set()
                transport._worker.join(0.3)
                self.assertTrue(transport._worker.is_alive())
                self.assertEqual(transport._enqueue(b"late", {}), IngestOutcome(False, "TRANSPORT_STOPPING"))
            finally:
                release.set()
                transport.stop()
        self.assertEqual(seen, [b"admitted"])
        self.assertEqual(transport.status().queue_depth, 0)
        self.assertFalse(transport._worker.is_alive())

    def test_runtime_reserves_id_through_real_worker_timeout(self) -> None:
        entered, release = threading.Event(), threading.Event()

        def ingest(raw, metadata):
            entered.set()
            release.wait(20)
            return {"ok": True}

        transport = self._poller(ingest, threading.Event(), b'["slow"]')
        with tempfile.TemporaryDirectory() as root:
            runtime = LiveTransportRuntime(Mock(), state_dir=Path(root))
            args = (transport.transport_id, "rest-poll", {"binding_dir": root}, "synthetic")
            with patch.object(runtime, "_create_transport", return_value=transport):
                runtime.start(*args)
            try:
                self.assertTrue(entered.wait(3))
                with self.assertRaises(TransportDrainPending):
                    runtime.stop(transport.transport_id)
                self.assertEqual(runtime.status(transport.transport_id).last_error, "TRANSPORT_DRAIN_PENDING")
                with self.assertRaisesRegex(TransportFailure, "already running"):
                    runtime.start(*args)
            finally:
                release.set()
                stopped = runtime.stop(transport.transport_id)
            self.assertFalse(stopped.running)
            self.assertEqual(stopped.messages_succeeded, 1)
            self.assertIsNone(runtime.status(transport.transport_id))
            replacement = self._poller(ingest, threading.Event(), b'[]')
            with patch.object(runtime, "_create_transport", return_value=replacement):
                runtime.start(*args)
            try:
                self.assertTrue(runtime._release_if_drained(transport.transport_id, transport))
                self.assertTrue(runtime.status(transport.transport_id).running)
            finally:
                runtime.stop(transport.transport_id)

    def test_listener_reservation_includes_remaining_peer(self) -> None:
        transport = MLLPListenerTransport(
            "peer-drain", {"bind_host": "127.0.0.1", "bind_port": 0},
            lambda *_: {"ok": True}, stop_event=threading.Event(),
        )
        release = threading.Event()
        peer = threading.Thread(target=release.wait, args=(10.0,))
        transport._connection_threads.add(peer)
        peer.start()
        try:
            self.assertTrue(transport.has_live_threads())
        finally:
            release.set()
            peer.join(2)
        self.assertFalse(transport.has_live_threads())

    def test_repeated_overflow_needs_a_new_success_each_time(self) -> None:
        from oac_live_transport_bridge import BaseTransport

        release = threading.Event()
        entered = threading.Event()

        def ingest(raw, metadata):
            if raw == b"blocked":
                entered.set()
                release.wait(10)
            return {"ok": raw != b"denied"}

        stop = threading.Event()
        transport = BaseTransport("synthetic", {"queue_capacity": 1, "queue_put_timeout": 0},
                                  ingest, stop_event=stop)
        transport._worker.start()
        try:
            for count in (1, 2):
                release.clear()
                entered.clear()
                first = transport._enqueue(b"blocked", {})
                self.assertTrue(entered.wait(3))
                second = transport._enqueue(b"queued", {})
                result = transport._enqueue(b"overflow", {})
                self.assertEqual(result, IngestOutcome(False, "INGEST_QUEUE_FULL"))
                self.assertEqual(transport.status().queue_rejected, count)
                self.assertIs(transport.status().queue_success_after_rejection, False)
                release.set()
                self.assertTrue(first.completion.wait(3))
                self.assertTrue(second.completion.wait(3))
                self.assertFalse(transport._submit(b"denied", {}, wait=True, timeout=3).ok)
                self.assertIs(transport.status().queue_success_after_rejection, False)
                self.assertTrue(transport._submit(b"new", {}, wait=True, timeout=3).ok)
                self.assertIs(transport.status().queue_success_after_rejection, True)
        finally:
            release.set()
            stop.set()
            transport._worker.join(4)
        self.assertFalse(transport._worker.is_alive())

    def test_real_listener_saturation_and_recovery(self) -> None:
        entered, release = threading.Event(), threading.Event()
        seen = []

        def ingest(raw, metadata):
            seen.append(raw)
            if len(seen) == 1:
                entered.set()
                release.wait(15)
            return {"ok": True}

        transport = MLLPListenerTransport(
            "loopback-load", {"bind_host": "127.0.0.1", "bind_port": 0, "max_connections": 4,
                              "queue_capacity": 1, "queue_put_timeout": 0, "ingest_timeout": 12,
                              "socket_timeout": 0.2, "single_message_per_connection": True},
            ingest, stop_event=threading.Event(),
        )
        clients = []

        def send(control):
            client = socket.create_connection(("127.0.0.1", int(transport.bound_port)), timeout=4)
            clients.append(client)
            client.sendall(hl7_frame(control_id=control))
            return client

        def ack(client):
            reply = b""
            while not reply.endswith(b"\x1c\r"):
                part = client.recv(4096)
                self.assertTrue(part)
                reply += part
                self.assertLess(len(reply), 8192)
            return reply

        transport.start()
        try:
            first = send("WORKING")
            self.assertTrue(entered.wait(3))
            queued = send("QUEUED")
            self.assertTrue(wait_for(lambda: transport.status().queue_depth == 1, timeout=3))
            full = transport.status()
            self.assertEqual((full.queue_depth, full.queue_in_flight, full.queue_rejected), (1, 1, 0))
            self.assertIsNone(full.queue_success_after_rejection)
            self.assertGreaterEqual(full.queue_oldest_wait_ms, 0)
            rejected = ack(send("FULL"))
            self.assertIs(transport.status().queue_success_after_rejection, False)
            self.assertIn(b"MSA|AE|FULL|INGEST_QUEUE_FULL", rejected)
            self.assertNotIn(b"MSA|AA|", rejected)
            self.assertEqual(transport.status().messages_succeeded, 0)
            release.set()
            self.assertIn(b"MSA|AA|WORKING|INGESTED", ack(first))
            self.assertIn(b"MSA|AA|QUEUED|INGESTED", ack(queued))
            # Both previous AAs belong to admissions started before the failure.
            drained = transport.status()
            self.assertIs(drained.queue_success_after_rejection, False)
            self.assertEqual((drained.queue_depth, drained.queue_in_flight), (0, 0))
            self.assertIsNone(drained.queue_oldest_wait_ms)
            self.assertIn(b"MSA|AA|RESUMED|INGESTED", ack(send("RESUMED")))
            self.assertIs(transport.status().queue_success_after_rejection, True)
        finally:
            release.set()
            for client in clients:
                client.close()
            transport.stop()
        self.assertEqual(seen, [hl7_frame(control_id=x) for x in ("WORKING", "QUEUED", "RESUMED")])
        status = transport.status()
        self.assertEqual((status.messages_total, status.messages_succeeded, status.messages_failed), (4, 3, 1))
        self.assertEqual((status.queue_rejected, status.queue_depth), (1, 0))
        self.assertFalse(status.site_validated)
        self.assertFalse(status.clinical_use_authorized)


class FileDropTests(unittest.TestCase):
    # The ingest stub only tests delivery counts and file lifecycle.
    FILE_BYTES = b"synthetic file-drop fixture\n"

    def test_stop_retains_directory_until_finalization_without_redelivery(self) -> None:
        for accepted in (True, False):
            with self.subTest(accepted=accepted), tempfile.TemporaryDirectory() as temporary:
                root = Path(temporary)
                inbox = root / "inbox"
                inbox.mkdir()
                source = inbox / "only.hl7"
                source.write_bytes(self.FILE_BYTES)
                config = {"binding_dir": str(root), "watch_dir": str(inbox),
                          "poll_interval": 0.05, "settle_seconds": 0, "queue_capacity": 1}
                runtime = LiveTransportRuntime(Mock(), state_dir=root)
                args = ("file-drain", "file-drop", config, "synthetic")
                ingest = Mock(return_value={"ok": accepted, "code": "DENIED"})
                failed = threading.Event()

                def unavailable(*_args):
                    failed.set()
                    raise OSError("synthetic destination outage")

                with patch.object(runtime, "_ingest_callback", return_value=ingest):
                    try:
                        with patch.object(FileDropTransport, "_move", unavailable):
                            runtime.start(*args)
                            self.assertTrue(failed.wait(4))
                            for _ in range(2):
                                with self.assertRaises(TransportDrainPending):
                                    runtime.stop(args[0])
                                status = runtime.status(args[0])
                                self.assertFalse(status.running)
                                self.assertEqual(status.queue_depth, 0)
                                self.assertEqual(status.asdict()["pending_files"], 1)
                                self.assertTrue(source.is_file())
                                with self.assertRaisesRegex(TransportFailure, "already running"):
                                    runtime.start(*args)
                                with self.assertRaisesRegex(TransportFailure, "directory is already reserved"):
                                    runtime.start("alias", *args[1:])
                                self.assertNotIn("alias", runtime._stop_signals)
                                ingest.assert_called_once()
                        result = runtime.stop(args[0])
                        self.assertEqual(result.pending_files, 0)
                        self.assertIsNone(runtime.status(args[0]))
                        self.assertFalse(source.exists())
                        target = inbox / (".oac-archive" if accepted else ".oac-quarantine")
                        moved, = target.glob("*.hl7")
                        self.assertEqual(moved.read_bytes(), self.FILE_BYTES)
                        if not accepted:
                            self.assertEqual(json.loads(moved.with_suffix(".json").read_text())["code"], "DENIED")
                        runtime.start(*args)
                    finally:
                        runtime.stop(args[0])
                ingest.assert_called_once()

    def test_concurrent_stop_does_not_repeat_file_move(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            runtime = LiveTransportRuntime(Mock(), state_dir=root)
            inbox = root / "inbox"
            inbox.mkdir()
            (inbox / "only.hl7").write_bytes(self.FILE_BYTES)
            config = {"binding_dir": str(root), "watch_dir": str(inbox),
                      "settle_seconds": 0, "poll_interval": 0.05}
            ingest = Mock(return_value={"ok": True})
            failed, entered, release = threading.Event(), threading.Event(), threading.Event()
            original = FileDropTransport._move

            def hold(transport, *args):
                entered.set()
                if not release.wait(5):
                    raise OSError("timed out")
                return original(transport, *args)

            def unavailable(*_args):
                failed.set()
                raise OSError("synthetic archive offline")

            with patch.object(runtime, "_ingest_callback", return_value=ingest):
                try:
                    with patch.object(FileDropTransport, "_move", unavailable):
                        runtime.start("drain", "file-drop", config, "synthetic")
                        self.assertTrue(failed.wait(4))
                        with self.assertRaises(TransportDrainPending):
                            runtime.stop("drain")
                    results = []
                    with patch.object(FileDropTransport, "_move", hold):
                        first = threading.Thread(target=lambda: results.append(runtime.stop("drain")))
                        first.start()
                        try:
                            self.assertTrue(entered.wait(3))
                            with self.assertRaises(TransportDrainPending):
                                runtime.stop("drain")
                            self.assertEqual(runtime.status("drain").pending_files, 1)
                        finally:
                            release.set()
                            first.join(5)
                        self.assertFalse(first.is_alive())
                    self.assertEqual(len(results), 1)
                    self.assertEqual(results[0].pending_files, 0)
                    self.assertIsNone(runtime.status("drain"))
                    self.assertEqual(len(list((inbox / ".oac-archive").glob("*.hl7"))), 1)
                    ingest.assert_called_once()
                finally:
                    release.set()
                    runtime.stop("drain")

    def test_stop_retries_quarantine_receipt_without_moving_replacement(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            runtime = LiveTransportRuntime(Mock(), state_dir=root)
            inbox = root / "inbox"
            inbox.mkdir()
            source = inbox / "only.hl7"
            source.write_bytes(self.FILE_BYTES)
            config = {"binding_dir": str(root), "watch_dir": str(inbox),
                      "settle_seconds": 0, "poll_interval": 0.05}
            ingest = Mock(return_value={"ok": False, "code": "DENIED"})
            failed = threading.Event()

            def unavailable(*_args, **_kwargs):
                failed.set()
                raise OSError("synthetic receipt failure")

            with patch.object(runtime, "_ingest_callback", return_value=ingest):
                try:
                    with patch.object(Path, "write_text", unavailable):
                        runtime.start("receipt", "file-drop", config, "synthetic")
                        self.assertTrue(failed.wait(4))
                        with self.assertRaises(TransportDrainPending):
                            runtime.stop("receipt")
                        self.assertEqual(runtime.status("receipt").pending_files, 1)
                        self.assertFalse(source.exists())
                        source.write_bytes(b"replacement")
                    self.assertEqual(runtime.stop("receipt").pending_files, 0)
                    self.assertEqual(source.read_bytes(), b"replacement")
                    moved, = (inbox / ".oac-quarantine").glob("*.hl7")
                    self.assertEqual(moved.read_bytes(), self.FILE_BYTES)
                    self.assertEqual(json.loads(moved.with_suffix(".json").read_text())["code"], "DENIED")
                    ingest.assert_called_once()
                finally:
                    runtime.stop("receipt")

    def test_size_rejections_retry_move_and_receipt_once_without_ingest(self) -> None:
        for data in (b"", b"x" * 131073):
            with self.subTest(size=len(data)), tempfile.TemporaryDirectory() as temporary:
                root = Path(temporary)
                runtime = LiveTransportRuntime(Mock(), state_dir=root)
                inbox = root / "inbox"
                inbox.mkdir()
                source = inbox / "only.hl7"
                source.write_bytes(data)
                config = {"binding_dir": str(root), "watch_dir": str(inbox), "max_file_bytes": 32,
                          "settle_seconds": 0, "poll_interval": 0.05, "queue_capacity": 1}
                ingest = Mock()
                failed = threading.Event()

                def unavailable(*_args, **_kwargs):
                    failed.set()
                    raise OSError("synthetic outage")

                with patch.object(runtime, "_ingest_callback", return_value=ingest):
                    try:
                        with patch.object(FileDropTransport, "_move", unavailable):
                            runtime.start("invalid", "file-drop", config, "synthetic")
                            self.assertTrue(failed.wait(4))
                            with self.assertRaises(TransportDrainPending):
                                runtime.stop("invalid")
                            self.assertTrue(source.exists())
                            retained, = runtime._transports["invalid"]._pending_files.values()
                            self.assertIsNone(retained[0])
                            self.assertEqual(len(retained[1]), 32)
                        with patch.object(Path, "write_text", unavailable):
                            with self.assertRaises(TransportDrainPending):
                                runtime.stop("invalid")
                            self.assertEqual(runtime.status("invalid").pending_files, 1)
                            self.assertFalse(source.exists())
                        stopped = runtime.stop("invalid")
                        self.assertEqual((stopped.messages_total, stopped.messages_failed), (1, 1))
                        self.assertEqual((stopped.queue_rejected, stopped.pending_files), (0, 0))
                        moved, = (inbox / ".oac-quarantine").glob("*.hl7")
                        self.assertEqual(moved.read_bytes(), data)
                        receipt = json.loads(moved.with_suffix(".json").read_text())
                        self.assertEqual(receipt["code"], "INVALID_FILE_SIZE")
                        ingest.assert_not_called()
                    finally:
                        runtime.stop("invalid")

    def test_recursive_directory_overlap_in_either_order_preserves_siblings(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            runtime = LiveTransportRuntime(Mock(), state_dir=root)
            parent = {"binding_dir": str(root), "watch_dir": str(root / "inbox"), "pattern": "**/*.hl7"}
            child = dict(parent, watch_dir=str(root / "inbox" / "a"), pattern="*.hl7")
            sibling = dict(child, watch_dir=str(root / "inbox" / "b"))
            for first, second in ((parent, child), (child, parent)):
                try:
                    runtime.start("first", "file-drop", first, "synthetic")
                    with self.assertRaisesRegex(TransportFailure, "directory is already reserved"):
                        runtime.start("second", "file-drop", second, "synthetic")
                    if first is child:
                        runtime.start("sibling", "file-drop", sibling, "synthetic")
                        self.assertTrue(runtime.status("sibling").running)
                finally:
                    for name in ("first", "second", "sibling"):
                        runtime.stop(name)

    def _run_timeout_case(self, result: dict[str, object], destination_name: str) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            inbox, archive, quarantine = (root / name for name in ("inbox", "archive", "quarantine"))
            inbox.mkdir()
            entered, release = threading.Event(), threading.Event()
            calls: list[bytes] = []

            def ingest(raw: bytes, _metadata: dict[str, object]) -> dict[str, object]:
                calls.append(raw)
                entered.set()
                release.wait(30.0)
                return result

            transport = FileDropTransport(
                "pending-file-test",
                {"watch_dir": str(inbox), "archive_dir": str(archive),
                 "quarantine_dir": str(quarantine), "poll_interval": 0.05,
                 "settle_seconds": 0.0, "ingest_timeout": 1.0},
                ingest, stop_event=threading.Event(),
            )
            source = inbox / "result.hl7"
            payload = hl7_frame()
            transport.start()
            try:
                source.write_bytes(payload)
                self.assertTrue(entered.wait(2.0))
                self.assertTrue(wait_for(lambda: transport.status().last_error == "INGEST_WAIT_TIMEOUT"))
                time.sleep(0.2)  # Allow additional polls while the same work is unresolved.
                self.assertEqual(source.read_bytes(), payload)
                self.assertEqual(list(archive.glob("*.hl7")), [])
                self.assertEqual(list(quarantine.glob("*.hl7")), [])
                self.assertEqual(calls, [payload])
                self.assertEqual(transport.status().messages_total, 0)
                release.set()
                destination = archive if destination_name == "archive" else quarantine
                self.assertTrue(
                    wait_for(lambda: not transport._pending_files and not source.exists()
                             and len(list(destination.glob("*.hl7"))) == 1, timeout=10.0),
                    {"status": transport.status().asdict(), "calls": len(calls),
                     "pending_count": len(transport._pending_files)},
                )
                self.assertEqual(calls, [payload])
                self.assertEqual(transport.status().messages_total, 1)
                if destination_name == "quarantine":
                    receipt = list(quarantine.glob("*.json"))[0].read_text(encoding="utf-8")
                    self.assertIn("BINDING_REJECTED", receipt)
                    self.assertNotIn("INGEST_WAIT_TIMEOUT", receipt)
            finally:
                release.set()
                transport.stop()

    def test_wait_timeout_retains_one_pending_ingest_until_success(self) -> None:
        self._run_timeout_case({"ok": True}, "archive")

    def test_wait_timeout_quarantines_only_after_actual_rejection(self) -> None:
        self._run_timeout_case({"ok": False, "code": "BINDING_REJECTED"}, "quarantine")

    def test_archive_retry_does_not_repeat_completed_ingest(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            inbox, archive = root / "inbox", root / "archive"
            inbox.mkdir()
            calls: list[bytes] = []

            def ingest(raw: bytes, _metadata: dict[str, object]) -> dict[str, object]:
                calls.append(raw)
                return {"ok": True}

            transport = FileDropTransport(
                "archive-retry-test",
                {"watch_dir": str(inbox), "archive_dir": str(archive),
                 "poll_interval": 0.05, "settle_seconds": 0.0},
                ingest, stop_event=threading.Event(),
            )
            original_move = transport._move
            move_calls = 0

            def fail_once(path: Path, destination: Path, payload: bytes) -> Path:
                nonlocal move_calls
                move_calls += 1
                if move_calls == 1:
                    raise OSError("temporary archive failure")
                return original_move(path, destination, payload)

            source = inbox / "result.hl7"
            with patch.object(transport, "_move", side_effect=fail_once):
                transport.start()
                try:
                    source.write_bytes(hl7_frame())
                    self.assertTrue(wait_for(lambda: not transport._pending_files and not source.exists()
                                             and len(list(archive.glob("*.hl7"))) == 1))
                    self.assertEqual(len(calls), 1)
                    self.assertEqual(move_calls, 2)
                finally:
                    transport.stop()

    def test_pending_archive_backlog_is_bounded_and_leaves_new_sources_intact(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            inbox, archive = root / "inbox", root / "archive"
            inbox.mkdir()
            calls: list[bytes] = []
            allow_archive = threading.Event()

            def ingest(raw: bytes, _metadata: dict[str, object]) -> dict[str, object]:
                calls.append(raw)
                return {"ok": True}

            transport = FileDropTransport(
                "bounded-pending-file-test",
                {"watch_dir": str(inbox), "archive_dir": str(archive),
                 "poll_interval": 0.05, "settle_seconds": 0.0, "queue_capacity": 1},
                ingest, stop_event=threading.Event(),
            )
            original_move = transport._move

            def hold_archive(path: Path, destination: Path, payload: bytes) -> Path:
                if not allow_archive.is_set():
                    raise OSError("archive unavailable")
                return original_move(path, destination, payload)

            first, second = inbox / "a.hl7", inbox / "b.hl7"
            first_payload = hl7_frame(control_id="FIRST")
            second_payload = hl7_frame(control_id="SECOND")
            first.write_bytes(first_payload)
            second.write_bytes(second_payload)
            with patch.object(transport, "_move", side_effect=hold_archive):
                transport.start()
                try:
                    self.assertTrue(wait_for(
                        lambda: transport.status().last_error == "FILE_PENDING_CAPACITY", timeout=10.0
                    ))
                    time.sleep(0.15)
                    self.assertEqual(len(transport._pending_files), 1)
                    self.assertEqual(calls, [first_payload])
                    self.assertEqual(first.read_bytes(), first_payload)
                    self.assertEqual(second.read_bytes(), second_payload)
                    self.assertEqual(list(archive.glob("*.hl7")), [])
                    allow_archive.set()
                    self.assertTrue(
                        wait_for(lambda: not first.exists() and not second.exists(), timeout=10.0),
                        {"status": transport.status().asdict(), "calls": len(calls),
                         "pending_count": len(transport._pending_files)},
                    )
                    self.assertEqual(len(list(archive.glob("*.hl7"))), 2)
                    self.assertEqual(calls, [first_payload, second_payload])
                finally:
                    allow_archive.set()
                    transport.stop()

    def _run_case(self, result: dict[str, object], destination_name: str) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            inbox = root / "inbox"
            archive = root / "archive"
            quarantine = root / "quarantine"
            inbox.mkdir()
            stop = threading.Event()

            def ingest(_raw: bytes, _metadata: dict[str, object]) -> dict[str, object]:
                return result

            transport = FileDropTransport(
                "file-test",
                {
                    "watch_dir": str(inbox),
                    "archive_dir": str(archive),
                    "quarantine_dir": str(quarantine),
                    "poll_interval": 0.05,
                    "settle_seconds": 0.0,
                    "ingest_timeout": 2.0,
                },
                ingest,
                stop_event=stop,
            )
            transport.start()
            source = inbox / "patient-name-must-not-survive.hl7"
            source.write_bytes(hl7_frame())
            destination = archive if destination_name == "archive" else quarantine
            self.assertTrue(
                wait_for(lambda: not transport._pending_files and not source.exists()
                         and len(list(destination.glob("*.hl7"))) == 1, timeout=10.0),
                {"status": transport.status().asdict(), "pending_count": len(transport._pending_files)},
            )
            transport.stop()
            self.assertFalse(source.exists())
            self.assertEqual(len(list(destination.glob("*.hl7"))), 1)
            self.assertNotIn("patient-name", list(destination.glob("*.hl7"))[0].name)

    def test_success_archives_only_after_ingest(self) -> None:
        self._run_case({"ok": True}, "archive")

    def test_failure_moves_source_to_quarantine(self) -> None:
        self._run_case({"ok": False, "code": "BINDING_REJECTED"}, "quarantine")

    def test_source_is_not_moved_before_ingest_finishes(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            inbox = root / "inbox"
            archive = root / "archive"
            inbox.mkdir()
            entered = threading.Event()
            release = threading.Event()

            def ingest(_raw: bytes, _metadata: dict[str, object]) -> dict[str, object]:
                entered.set()
                self.assertTrue(release.wait(2.0))
                return {"ok": True}

            transport = FileDropTransport(
                "lossless-file-test",
                {
                    "watch_dir": str(inbox),
                    "archive_dir": str(archive),
                    "poll_interval": 0.05,
                    "settle_seconds": 0.0,
                    "ingest_timeout": 3.0,
                },
                ingest,
                stop_event=threading.Event(),
            )
            transport.start()
            source = inbox / "result.hl7"
            source.write_bytes(hl7_frame())
            self.assertTrue(entered.wait(2.0))
            self.assertTrue(source.exists())
            self.assertEqual(list(archive.glob("*.hl7")), [])
            release.set()
            self.assertTrue(wait_for(lambda: not source.exists() and len(list(archive.glob("*.hl7"))) == 1))
            transport.stop()


class RuntimeGateTests(unittest.TestCase):
    def test_loopback_exemption_requires_a_complete_literal_ip_address(self) -> None:
        for host in ("localhost", "127.0.0.1.example.invalid", "127.example.invalid", "127.1", "127.0.0.999"):
            constructors = (
                (MLLPListenerTransport, {"bind_host": host, "bind_port": 0}),
                (MLLPClientReceiverTransport, {"remote_host": host}),
                (RestPollingTransport, {"endpoint": f"http://{host}/results"}),
            )
            for constructor, config in constructors:
                with self.subTest(host=host, transport=constructor.__name__):
                    with self.assertRaises(TransportFailure):
                        constructor("literal-ip-test", config, lambda *_args: {"ok": True},
                                    stop_event=threading.Event())
        for host in ("127.0.0.1", "127.0.0.2", "::1"):
            with self.subTest(valid_literal=host):
                transport = MLLPListenerTransport(
                    "literal-valid-test", {"bind_host": host, "bind_port": 0},
                    lambda *_args: {"ok": True}, stop_event=threading.Event(),
                )
                self.assertEqual(transport.bind_host, host)

    def test_security_flags_reject_non_boolean_values_even_on_loopback(self) -> None:
        cases = (
            (MLLPListenerTransport, {"bind_host": "127.0.0.1"}, "allow_non_loopback"),
            (MLLPListenerTransport, {"bind_host": "127.0.0.1"}, "tls_enabled"),
            (MLLPListenerTransport, {"bind_host": "127.0.0.1"}, "tls_require_client_cert"),
            (MLLPClientReceiverTransport, {"remote_host": "127.0.0.1"}, "allow_plaintext_upstream"),
            (RestPollingTransport, {"endpoint": "https://example.invalid/results"}, "allow_insecure_http"),
        )
        for constructor, base_config, flag in cases:
            for value in ("false", "true", 0, 1, None, [], {}):
                with self.subTest(flag=flag, value=value):
                    with self.assertRaisesRegex(TransportFailure, f"{flag} must be a boolean"):
                        constructor("strict-boolean-test", {**base_config, flag: value},
                                    lambda *_args: {"ok": True}, stop_event=threading.Event())

    def test_client_certificate_requirement_cannot_be_silently_disabled_with_tls(self) -> None:
        with self.assertRaisesRegex(TransportFailure, "requires tls_enabled=true"):
            MLLPListenerTransport(
                "required-mtls-test", {"tls_enabled": False, "tls_require_client_cert": True},
                lambda *_args: {"ok": True}, stop_event=threading.Event(),
            )

    def test_rest_poll_rejects_url_credentials_and_redirects(self) -> None:
        stop = threading.Event()
        with self.assertRaisesRegex(TransportFailure, "credentials"):
            RestPollingTransport(
                "poll-with-credentials",
                {"endpoint": "https://user:password@example.invalid/results"},
                lambda *_args: {"ok": True},
                stop_event=stop,
            )

        handler = NoRedirectHandler()
        request = urllib.request.Request("https://source.example.invalid/results")
        with self.assertRaisesRegex(urllib.error.HTTPError, "redirect denied"):
            handler.redirect_request(
                request,
                None,
                302,
                "Found",
                {},
                "https://target.example.invalid/results",
            )

    def test_fixed_and_dynamic_bindings_are_mutually_exclusive(self) -> None:
        class Kernel:
            def run(self, *_args, **_kwargs):  # pragma: no cover - start is rejected first
                return {"ok": True}

        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            binding = root / "binding.json"
            binding.write_text("{}", encoding="utf-8")
            binding_dir = root / "bindings"
            binding_dir.mkdir()
            runtime = LiveTransportRuntime(Kernel(), state_dir=root)
            with self.assertRaisesRegex(TransportFailure, "mutually exclusive"):
                runtime.start(
                    "ambiguous-binding",
                    "mllp-listener",
                    {"binding_dir": str(binding_dir)},
                    "source",
                    binding,
                )
            self.assertEqual(runtime.list(), [])

    def test_roche_compatible_profile_fails_closed_without_tls(self) -> None:
        class Kernel:
            def run(self, *_args, **_kwargs):  # pragma: no cover - start is rejected first
                return {"ok": True}

        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            binding = root / "binding.json"
            binding.write_text("{}", encoding="utf-8")
            runtime = LiveTransportRuntime(Kernel(), state_dir=root)
            with self.assertRaises(TransportFailure):
                runtime.start(
                    "roche-shadow",
                    "roche-cobas-liat-v2.0",
                    {},
                    "source",
                    binding,
                )
            self.assertEqual(runtime.list(), [])
            self.assertEqual(runtime._stop_signals, {})

    def test_roche_compatible_profile_requires_peer_allowlist(self) -> None:
        class Kernel:
            def run(self, *_args, **_kwargs):  # pragma: no cover - start is rejected first
                return {"ok": True}

        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            binding = root / "binding.json"
            binding.write_text("{}", encoding="utf-8")
            runtime = LiveTransportRuntime(Kernel(), state_dir=root)
            with self.assertRaisesRegex(TransportFailure, "allowed_peer_ips"):
                runtime.start(
                    "roche-no-peers",
                    "roche-cobas-liat-v2.0",
                    {"tls_enabled": True},
                    "source",
                    binding,
                )
            self.assertEqual(runtime.list(), [])
            self.assertEqual(runtime._stop_signals, {})

    def test_invalid_tls_material_fails_before_background_start(self) -> None:
        class Kernel:
            def run(self, *_args, **_kwargs):  # pragma: no cover - start is rejected first
                return {"ok": True}

        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            binding = root / "binding.json"
            binding.write_text("{}", encoding="utf-8")
            certificate = root / "invalid.crt"
            private_key = root / "invalid.key"
            certificate.write_text("not a certificate", encoding="utf-8")
            private_key.write_text("not a key", encoding="utf-8")
            runtime = LiveTransportRuntime(Kernel(), state_dir=root)
            with self.assertRaisesRegex(TransportFailure, "TLS context"):
                runtime.start(
                    "roche-invalid-tls",
                    "roche-cobas-liat-v2.0",
                    {
                        "tls_enabled": True,
                        "tls_certfile": str(certificate),
                        "tls_keyfile": str(private_key),
                        "allowed_peer_ips": ["127.0.0.1"],
                    },
                    "source",
                    binding,
                )
            self.assertEqual(runtime.list(), [])
            self.assertEqual(runtime._stop_signals, {})

    def test_dynamic_binding_directory_selects_hashed_subject_order_file(self) -> None:
        calls: list[dict[str, object]] = []

        class Kernel:
            def run(self, _command, args, **_kwargs):
                calls.append(dict(args))
                return {"ok": True, "return_code": 0, "payload": {"ok": True}}

        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            binding_dir = root / "bindings"
            binding_dir.mkdir()
            raw = live_shadow_frame()
            lookup_token = binding_lookup_token(raw)
            selected = binding_dir / f"{lookup_token}.json"
            selected.write_text("{}", encoding="utf-8")
            runtime = LiveTransportRuntime(Kernel(), state_dir=root)
            callback = runtime._ingest_callback(
                "binding-lookup-test",
                {
                    "kind": "mllp-listener",
                    "source_id": "source",
                    "binding_path": None,
                    "binding_dir": str(binding_dir),
                    "state_dir": str(root),
                },
            )
            result = callback(raw, {"kind": "mllp-listener"})
            self.assertTrue(result["ok"])
            self.assertEqual(len(calls), 1)
            self.assertEqual(Path(str(calls[0]["binding"])).resolve(), selected.resolve())

            missing_raw = live_shadow_frame(
                subject_token="DEID-UNKNOWN01",
                order_token="DEID-UNKNOWN02",
                report_token="DEID-UNKNOWN03",
                control_id="TECH-MSG-002",
            )
            with self.assertRaisesRegex(IngestRejected, "BINDING_NOT_FOUND"):
                callback(missing_raw, {"kind": "mllp-listener"})

    def test_kernel_response_requires_literal_success_and_zero_exit(self) -> None:
        class Kernel:
            def __init__(self) -> None:
                self.response: dict[str, object] = {}

            def run(self, _command, _args, **_kwargs):
                return self.response

        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            binding = root / "binding.json"
            binding.write_text("{}", encoding="utf-8")
            kernel = Kernel()
            runtime = LiveTransportRuntime(kernel, state_dir=root)
            callback = runtime._ingest_callback(
                "literal-success-test",
                {
                    "kind": "mllp-listener",
                    "source_id": "source",
                    "binding_path": str(binding),
                    "binding_dir": None,
                    "state_dir": str(root),
                },
            )
            for response in (
                {"ok": "false", "return_code": 0, "payload": {"ok": True}},
                {"ok": True, "return_code": 1, "payload": {"ok": True}},
                {"ok": True, "return_code": 0, "payload": {"ok": 1}},
            ):
                with self.subTest(response=response):
                    kernel.response = response
                    with self.assertRaisesRegex(IngestRejected, "INVALID_KERNEL_RESPONSE"):
                        callback(live_shadow_frame(), {"kind": "mllp-listener"})
            self.assertEqual(
                len(list((root / "clinical-inbound" / "quarantine").glob("*.hl7"))),
                3,
            )

    def test_contradictory_kernel_response_returns_ae_on_wire(self) -> None:
        class Kernel:
            def run(self, _command, _args, **_kwargs):
                return {"ok": True, "return_code": 1, "payload": {"ok": True}}

        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            binding = root / "binding.json"
            binding.write_text("{}", encoding="utf-8")
            runtime = LiveTransportRuntime(Kernel(), state_dir=root)
            callback = runtime._ingest_callback(
                "contradictory-kernel-test",
                {
                    "kind": "mllp-listener",
                    "source_id": "source",
                    "binding_path": str(binding),
                    "binding_dir": None,
                    "state_dir": str(root),
                },
            )
            transport = MLLPListenerTransport(
                "contradictory-kernel-test",
                {"bind_host": "127.0.0.1", "bind_port": 0, "socket_timeout": 0.1},
                callback,
                stop_event=threading.Event(),
            )
            transport.start()
            try:
                with socket.create_connection(("127.0.0.1", int(transport.bound_port)), timeout=2.0) as client:
                    client.settimeout(2.0)
                    client.sendall(live_shadow_frame())
                    response = b""
                    while not response.endswith(b"\x1c\r"):
                        response += client.recv(4096)
            finally:
                transport.stop()
            self.assertIn(b"MSA|AE|TECH-MSG-001|INVALID_KERNEL_RESPONSE", response)
            self.assertNotIn(b"MSA|AA|", response)
            self.assertEqual(transport.status().messages_succeeded, 0)

    def test_deidentification_gate_runs_before_any_raw_disk_write(self) -> None:
        calls: list[dict[str, object]] = []
        observed_raw: list[bytes] = []

        class Kernel:
            def run(self, _command, args, **_kwargs):
                calls.append(dict(args))
                message_path = Path(str(args["hl7_file"]))
                observed_raw.append(message_path.read_bytes())
                return {"ok": True, "return_code": 0, "payload": {"ok": True}}

        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            binding = root / "binding.json"
            binding.write_text("{}", encoding="utf-8")
            runtime = LiveTransportRuntime(Kernel(), state_dir=root)
            callback = runtime._ingest_callback(
                "pre-persistence-gate-test",
                {
                    "kind": "mllp-listener",
                    "source_id": "source",
                    "binding_path": str(binding),
                    "binding_dir": None,
                    "state_dir": str(root),
                },
            )

            rejected = live_shadow_frame(include_patient_name=True)
            with self.assertRaisesRegex(
                IngestRejected, "LIVE_SHADOW_DEIDENTIFICATION_REQUIRED"
            ):
                callback(rejected, {"kind": "mllp-listener"})
            self.assertEqual(calls, [])
            inbound = root / "clinical-inbound"
            self.assertFalse(inbound.exists())

            accepted = live_shadow_frame()
            result = callback(accepted, {"kind": "mllp-listener"})
            self.assertTrue(result["ok"])
            self.assertEqual(len(calls), 1)
            self.assertEqual(observed_raw, [accepted])
            self.assertEqual(list(inbound.rglob("*.hl7")), [])

    def test_roche_alias_negotiates_tls_and_returns_r33_ack(self) -> None:
        calls: list[dict[str, object]] = []

        class Kernel:
            def run(self, _command, args, **_kwargs):
                calls.append(dict(args))
                if len(calls) == 1:
                    return {
                        "ok": False,
                        "return_code": 1,
                        "payload": {"ok": False, "code": "STORE_FAILED"},
                    }
                return {"ok": True, "return_code": 0, "payload": {"ok": True}}

        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            certificate, private_key = write_ephemeral_localhost_certificate(root)
            binding = root / "binding.json"
            binding.write_text("{}", encoding="utf-8")
            runtime = LiveTransportRuntime(Kernel(), state_dir=root)
            status = runtime.start(
                "roche-tls-loopback",
                "roche-cobas-liat-v2.0",
                {
                    "bind_host": "127.0.0.1",
                    "bind_port": 0,
                    "tls_enabled": True,
                    "tls_certfile": str(certificate),
                    "tls_keyfile": str(private_key),
                    "allowed_peer_ips": ["127.0.0.1"],
                    "socket_timeout": 0.1,
                    "idle_timeout": 5.0,
                    "ingest_timeout": 10.0,
                },
                "source",
                binding,
            )
            self.assertEqual(status.transport_security, "tls-server-minimum-1.2")
            self.assertIn("roche-liat-host-interface-v11.3", status.profile_assertion)
            self.assertIsNotNone(status.listener_port)

            client_context = ssl.create_default_context(
                ssl.Purpose.SERVER_AUTH,
                cafile=str(certificate),
            )
            client_context.minimum_version = ssl.TLSVersion.TLSv1_2

            def exchange(frames: bytes) -> bytes:
                with socket.create_connection(
                    ("127.0.0.1", int(status.listener_port)), timeout=10.0
                ) as plain_socket:
                    with client_context.wrap_socket(
                        plain_socket, server_hostname="localhost"
                    ) as client:
                        self.assertIn(client.version(), {"TLSv1.2", "TLSv1.3"})
                        # TLS and durable temporary-file admission share the
                        # host scheduler; the outer deadline exceeds ingestion.
                        client.settimeout(15.0)
                        client.sendall(frames)
                        response = b""
                        while not response.endswith(b"\x1c\r"):
                            chunk = client.recv(4096)
                            self.assertTrue(chunk, "connection closed before a complete ACK")
                            response += chunk
                        self.assertEqual(response.count(b"\x1c\r"), 1)
                        self.assertIn(b"ACK^R33^ACK", response)
                        return response

            try:
                invalid = live_shadow_frame(control_id="TECH-BAD-001").replace(
                    b"|P|2.5|", b"|P|2.3|", 1
                )
                rejected = exchange(invalid + live_shadow_frame(control_id="TECH-EXTRA-001"))
                self.assertIn(b"MSA|AR|TECH-BAD-001|HL7_VERSION_DENIED\r", rejected)
                self.assertIn(b"\rERR|", rejected)
                self.assertNotIn(b"TECH-EXTRA-001", rejected)
                self.assertEqual(calls, [])

                # Retry the identical control ID over a new TLS connection.
                valid = live_shadow_frame()
                failed = exchange(valid)
                self.assertIn(b"MSA|AE|TECH-MSG-001|STORE_FAILED\r", failed)
                self.assertIn(b"\rERR|", failed)
                self.assertEqual(len(calls), 1)

                accepted = exchange(valid)
                self.assertIn(b"MSA|AA|TECH-MSG-001|INGESTED\r", accepted)
                self.assertNotIn(b"\rERR|", accepted)
            finally:
                stopped = runtime.stop("roche-tls-loopback")

            self.assertEqual(len(calls), 2)
            self.assertIsNotNone(stopped)
            self.assertFalse(stopped.running)


if __name__ == "__main__":
    unittest.main()

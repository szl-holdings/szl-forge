"""Offline contracts for provider-directed runtime probe retries."""
from __future__ import annotations

import contextlib
from datetime import datetime, timezone
from email.message import Message
from email.utils import format_datetime
import io
import unittest
import unittest.mock as mock
import urllib.error

import publish_model_source_bindings as bindings


class FakeClock:
    def __init__(self):
        self.elapsed = 0.0
        self.epoch = 1_800_000_000.0
        self.sleeps = []

    def monotonic(self):
        return self.elapsed

    def time(self):
        return self.epoch + self.elapsed

    def sleep(self, delay):
        self.sleeps.append(delay)
        self.elapsed += delay


class RuntimeProbeRetryTests(unittest.TestCase):
    URL = "https://runtime.example.invalid/api/v1/infer"

    def error(self, value=None, status=429):
        headers = Message()
        if value is not None:
            headers["retry-after"] = value
        return urllib.error.HTTPError(self.URL, status, "synthetic", headers, io.BytesIO())

    def response(self):
        response = mock.MagicMock()
        response.__enter__.return_value = response
        response.status = 200
        response.read.return_value = b'{"status":"ok"}'
        return response

    @contextlib.contextmanager
    def transport(self, outcomes, clock=None):
        clock = clock or FakeClock()
        with (
            mock.patch.object(bindings.time, "monotonic", side_effect=clock.monotonic),
            mock.patch.object(bindings.time, "time", side_effect=clock.time),
            mock.patch.object(bindings.time, "sleep", side_effect=clock.sleep),
            mock.patch.object(bindings.urllib.request, "urlopen", side_effect=outcomes) as opened,
        ):
            yield clock, opened

    def test_server_45_second_delta_is_honored_before_retry(self):
        with self.transport([self.error("45"), self.response()]) as (clock, opened):
            result = bindings._json_request(self.URL, payload={"prompt": "synthetic"})
        self.assertEqual(result, {"status": "ok"})
        self.assertEqual(clock.sleeps, [45.0])
        self.assertEqual(opened.call_count, 2)
        first, second = [call.args[0] for call in opened.call_args_list]
        self.assertEqual(first.data, second.data)
        self.assertEqual(first.get_method(), "POST")

    def test_http_date_is_resolved_against_wall_clock(self):
        clock = FakeClock()
        header = format_datetime(datetime.fromtimestamp(clock.epoch + 45, timezone.utc), usegmt=True)
        with self.transport([self.error(header), self.response()], clock):
            self.assertEqual(bindings._json_request(self.URL), {"status": "ok"})
        self.assertEqual(clock.sleeps, [45.0])

    def test_obsolete_asctime_http_date_is_utc(self):
        clock = FakeClock()
        date = datetime.fromtimestamp(clock.epoch + 45, timezone.utc)
        header = date.strftime("%a %b ") + f"{date.day:2d}" + date.strftime(" %H:%M:%S %Y")
        with self.transport([self.error(header), self.response()], clock):
            bindings._json_request(self.URL)
        self.assertEqual(clock.sleeps, [45.0])

    def test_past_date_and_zero_use_existing_backoff_floor(self):
        clock = FakeClock()
        past = format_datetime(datetime.fromtimestamp(clock.epoch - 10, timezone.utc), usegmt=True)
        for header in (past, "0"):
            with self.subTest(header=header), self.transport([self.error(header), self.response()]) as (active, _):
                bindings._json_request(self.URL)
            self.assertEqual(active.sleeps, [0.8])

    def test_absent_or_malformed_retry_after_uses_bounded_fallback(self):
        for header in (None, "nonsense", "-1", "NaN", "inf", "1.5", "Wed, 99 Nov 2026 08:00:00 GMT"):
            with self.subTest(header=header), self.transport([self.error(header), self.response()]) as (clock, _):
                bindings._json_request(self.URL)
            self.assertEqual(clock.sleeps, [0.8])

    def test_server_delay_above_cap_is_not_truncated_into_early_retry(self):
        for header in ("66", "9" * 500):
            with self.subTest(header=header), self.transport([self.error(header), self.response()]) as (clock, opened):
                with self.assertRaises(bindings.TransientBindingError):
                    bindings._json_request(self.URL)
            self.assertEqual(opened.call_count, 1)
            self.assertEqual(clock.sleeps, [])

    def test_wait_cannot_consume_all_remaining_deadline(self):
        for budget in (30.0, 45.0):
            with self.subTest(budget=budget), self.transport([self.error("45"), self.response()]) as (clock, opened):
                with self.assertRaises(bindings.TransientBindingError):
                    bindings._json_request(self.URL, total_budget_seconds=budget)
            self.assertEqual(opened.call_count, 1)
            self.assertEqual(clock.sleeps, [])

    def test_elapsed_request_time_is_charged_before_waiting(self):
        clock = FakeClock()

        def timed_error(*_args, **_kwargs):
            clock.elapsed += 30
            raise self.error("45")

        with self.transport(timed_error, clock) as (_, opened):
            with self.assertRaises(bindings.TransientBindingError):
                bindings._json_request(self.URL, total_budget_seconds=70)
        self.assertEqual(opened.call_count, 1)
        self.assertEqual(clock.sleeps, [])

    def test_next_socket_timeout_uses_remaining_total_budget(self):
        clock = FakeClock()
        calls = []

        def timed_response(_request, *, timeout):
            calls.append(timeout)
            if len(calls) == 1:
                clock.elapsed += 10
                raise self.error("30")
            clock.elapsed += 3
            return self.response()

        with self.transport(timed_response, clock):
            self.assertEqual(bindings._json_request(self.URL, total_budget_seconds=50), {"status": "ok"})
        self.assertEqual(calls, [50.0, 10.0])
        self.assertEqual(clock.sleeps, [30.0])
        self.assertEqual(clock.elapsed, 43.0)

    def test_success_returning_after_deadline_is_rejected(self):
        clock = FakeClock()

        def late_response(*_args, **_kwargs):
            response = self.response()
            def late_read():
                clock.elapsed += 51
                return b'{"status":"ok"}'
            response.read.side_effect = late_read
            return response

        with self.transport(late_response, clock) as (_, opened):
            with self.assertRaises(bindings.TransientBindingError):
                bindings._json_request(self.URL, total_budget_seconds=50)
        self.assertEqual(opened.call_count, 1)
        self.assertEqual(clock.sleeps, [])

    def test_attempt_limit_still_fails_closed_after_repeated_429(self):
        with self.transport([self.error("45") for _ in range(3)]) as (clock, opened):
            with self.assertRaises(bindings.TransientBindingError):
                bindings._json_request(self.URL)
        self.assertEqual(opened.call_count, 3)
        self.assertEqual(clock.sleeps, [45.0, 45.0])

    def test_503_honors_retry_after_and_transport_error_keeps_backoff(self):
        with self.transport([self.error("45", status=503), OSError("synthetic"), self.response()]) as (clock, _):
            self.assertEqual(bindings._json_request(self.URL), {"status": "ok"})
        self.assertEqual(clock.sleeps, [45.0, 1.6])

    def test_permanent_errors_and_404_do_not_retry(self):
        for status, expected in ((400, bindings.BindingError), (404, bindings.RuntimeUnavailableBindingError)):
            with self.subTest(status=status), self.transport([self.error("45", status=status)]) as (clock, opened):
                with self.assertRaises(expected):
                    bindings._json_request(self.URL)
            self.assertEqual(opened.call_count, 1)
            self.assertEqual(clock.sleeps, [])

    def test_invalid_budgets_and_attempts_fail_before_network(self):
        for kwargs in ({"attempts": 0}, {"attempts": True}, {"timeout": float("nan")}, {"timeout": -1},
                       {"base_delay_seconds": float("inf")}, {"total_budget_seconds": 0},
                       {"total_budget_seconds": float("inf")}):
            with self.subTest(kwargs=kwargs), self.transport([]) as (_, opened):
                with self.assertRaises(ValueError):
                    bindings._json_request(self.URL, **kwargs)
            opened.assert_not_called()


if __name__ == "__main__":
    unittest.main()

"""Local Python dashboard and JSON API for reviewing synthetic robot handoffs."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from html import escape
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from string import Template
from urllib.parse import parse_qs, urlsplit

import math_bridge
import model
import replay

ROOT = Path(__file__).resolve().parent
EXAMPLES = {
    "intact": ROOT / "fixtures" / "intact.json",
    "gap": ROOT / "fixtures" / "gap.json",
    "late": ROOT / "fixtures" / "late.json",
}
REPORTS = {
    "/reports/training_report.json": "training_report.json",
    "/reports/shift_report.json": "shift_report.json",
    "/reports/ack_order_report.json": "ack_order_report.json",
}
MAX_JSON = 65536
MAX_FORM = MAX_JSON * 3 + 64


class InvalidInput(ValueError):
    """The supplied bytes do not represent a supported synthetic event record."""


def _object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise InvalidInput("Duplicate JSON key.")
        result[key] = value
    return result


def _finite(text):
    number = float(text)
    if not math.isfinite(number):
        raise InvalidInput("Nonfinite JSON number.")
    return number


def parse_record(raw):
    if len(raw) > MAX_JSON:
        raise InvalidInput("JSON exceeds 64 KiB.")
    try:
        record = json.loads(raw.decode("utf-8"), object_pairs_hook=_object,
                            parse_float=_finite, parse_constant=_finite)
        # Bound nested extensions before sending the record to recursive receipt canonicalization.
        frontier = [record]
        for _ in range(64):
            next_level = []
            for item in frontier:
                if isinstance(item, dict):
                    next_level.extend(item.values())
                elif isinstance(item, list):
                    next_level.extend(item)
            if not next_level:
                break
            frontier = next_level
        else:
            raise InvalidInput("JSON nesting exceeds the supported depth.")
        json.dumps(record, ensure_ascii=False, allow_nan=False).encode("utf-8")
        if not isinstance(record, dict):
            raise InvalidInput("Expected a JSON object.")
        for key in ("case", "remote_source", "receiver"):
            if not isinstance(record[key], str) or not record[key].strip():
                raise InvalidInput("Expected named case, remote source and receiver.")
        for name in ("control", "command_audit"):
            channel = record[name]
            if not isinstance(channel["gaps"], list) or not isinstance(channel["events"], list):
                raise InvalidInput("Channel gaps and events must be arrays.")
        for row in record["command_audit"]["events"]:
            keys = ["source", "id", "kind"]
            if row["kind"] == "issued":
                keys.append("request")
            if any(not isinstance(row[key], str) or not row[key].strip() for key in keys):
                raise InvalidInput("Audit identifiers and request names must be strings.")
        return record
    except InvalidInput:
        raise
    except (UnicodeError, ValueError, KeyError, TypeError, RecursionError) as exc:
        raise InvalidInput("Expected a valid UTF-8 synthetic handoff record.") from exc


def review(raw):
    record = parse_record(raw)
    try:
        summary = replay.summarize(record)
    except (KeyError, TypeError, ValueError, IndexError) as exc:
        raise InvalidInput("Invalid synthetic handoff log. Check the window, mode transition, journal and gaps.") from exc
    probability, model_digest = model.predict_with_identity(record)
    if isinstance(probability, bool) or not isinstance(probability, (int, float)) or not math.isfinite(probability) or not 0 <= probability <= 1:
        raise RuntimeError("Invalid model output.")
    receipt = math_bridge.review_receipt(record, summary, probability, raw_input=raw)
    if receipt["model_file_sha256"] != model_digest:
        raise RuntimeError("Model artifact changed during review.")
    agrees = (probability >= 0.5) == (summary["first_remote_issue"]["state"] == "supported")
    return record, {"summary": summary,
                    "model": {"p_supported": probability, "advisory_only": True,
                              "support_threshold": 0.5, "agrees_with_replay": agrees},
                    "receipt": receipt, "input_sha256": hashlib.sha256(raw).hexdigest()}


def example(name):
    try:
        path = EXAMPLES[name]
    except KeyError as exc:
        raise InvalidInput("Unknown example.") from exc
    return path.read_bytes()


def time_ms(value, origin):
    return round((replay.moment(value) - origin).total_seconds() * 1000)


def timeline(record, summary):
    origin = replay.moment(summary["handoff"]["at"])
    start, end = (time_ms(record["window"][k], origin) for k in ("start", "end"))
    def position(t):
        return f"{100 * (t - start) / (end - start):.5f}%"

    chart, rows = [], []
    for channel, label in (("control", "Control mode"), ("command_audit", "Command journal")):
        marks = []
        for gap in record[channel]["gaps"]:
            a, b = (time_ms(gap[k], origin) for k in ("start", "end"))
            title = f"Declared gap, {a:+} to {b:+} ms"
            marks.append(f'<i class="gap" style="left:{position(a)};width:{100*(b-a)/(end-start):.5f}%" title="{title}"></i>')
            rows.append((a, label, "Capture gap begins", f"Until {b:+} ms"))
        for row in record[channel]["events"]:
            t = time_ms(row["at"], origin)
            kind = row["kind"]
            detail = {"transition": "Autonomous to remote", "state": row.get("mode", ""),
                      "issued": row.get("request", ""), "receipt_ack": "Receiver acknowledgment"}[kind]
            if channel == "command_audit":
                detail += " / " + row["id"]
            tooltip = escape(f"{kind} at {t:+} ms", quote=True)
            marks.append(f'<i class="point {kind}" style="left:{position(t)}" title="{tooltip}"></i>')
            rows.append((t, label, kind.replace("_", " "), detail))
        chart.append(f'<div class="track"><span>{label}</span><div class="lane"><i class="origin" style="left:{position(0)}"></i>{"".join(marks)}</div></div>')
    chart.append(f'<div class="track scale"><span></span><div><b>{start:+} ms</b><b>{end:+} ms</b></div></div>')
    events = "".join(f'<tr><td>{t:+} ms</td><td>{escape(label)}</td><td>{escape(kind)}</td><td>{escape(detail)}</td></tr>'
                     for t, label, kind, detail in sorted(rows))
    return "".join(chart), events


def render(record, result, raw):
    summary, receipt = result["summary"], result["receipt"]
    first = summary["first_remote_issue"]
    visible = summary["earliest_visible_remote_issue"]
    chart, events = timeline(record, summary)
    stamp = lambda value: value.split("T")[1] if value else "Unobserved"
    status = {"supported": "Supported", "indeterminate": "Indeterminate", "none_recorded": "None recorded"}[first["state"]]
    why = {"missing_command_coverage": "A declared journal gap may contain an earlier request.",
           "ambiguous_timestamp_order": "Multiple requests share the earliest timestamp.",
           "covered_interval_without_remote_issue": "The covered interval contains no remote-session request.",
           "covered_from_handoff_to_first_issue": "The command journal covers the interval up to the first request."}
    r = {"case": record["case"], "decision": status, "why": why[first["reason"]],
         "transition": stamp(summary["handoff"]["at"]), "first_label": "First request: " + first["command"]["id"] if first["command"] else "",
         "visible": visible["id"] if visible else "No unique earliest request",
         "visible_time": stamp(visible["at"]) if visible else "—",
         "ack": stamp(visible["receipt_ack_at"]) if visible else "—", "prob": f'{result["model"]["p_supported"]:.3f}',
         "digest": receipt["receipt_digest"], "trust": receipt["trust"], "input_sha": result["input_sha256"],
         "artifact_sha": receipt["model_file_sha256"], "raw": raw.decode("utf-8"),
         "receipt_json": json.dumps(receipt, ensure_ascii=False, indent=2)}
    agrees = result["model"]["agrees_with_replay"]
    r["alignment_title"] = "Model and replay agree at 0.50." if agrees else "Model and replay disagree at 0.50."
    r["alignment_class"] = "agree" if agrees else "disagree"
    values = {k: escape(str(v), quote=True) for k, v in r.items()}
    values.update({"tracks": chart, "events": events})
    return Template((ROOT / "dashboard.html").read_text(encoding="utf-8")).substitute(values).encode()


def calibration_chart(label, metrics):
    rows = []
    for bucket in metrics["bins"]:
        bounds = f'{bucket["lo"]:.1f}–{bucket["hi"]:.1f}'
        cells = []
        for key, style in (("mean_probability", "estimate"), ("observed_rate", "observed")):
            value = bucket[key]
            if not 0 <= value <= 1:
                raise ValueError("Invalid calibration rate")
            cells.append(f'<td>{value:.1%}<span class="meter {style}" aria-hidden="true">'
                         f'<i style="width:{100*value:.3f}%"></i></span></td>')
        rows.append(f'<tr><td>{bounds}</td><td>{bucket["count"]:,d}</td>{"".join(cells)}</tr>')
    return (f'<article><h3>{label}</h3><div class="tablewrap"><table><thead><tr>'
            '<th>Bin</th><th>Records</th><th>Estimate</th><th>Observed</th></tr></thead>'
            f'<tbody>{"".join(rows)}</tbody></table></div></article>')


def render_validation():
    training = json.loads((ROOT / "training_report.json").read_bytes())
    shift = json.loads((ROOT / "shift_report.json").read_bytes())
    timing = json.loads((ROOT / "ack_order_report.json").read_bytes())
    if (timing["schema"] != "szl.handoff-ack-order/v1"
            or timing["shift_corpus_sha256"] != shift["generated_input_sha256"]
            or timing["counts"]["records"] != shift["n"]):
        raise ValueError("Acknowledgment report refers to a different shift corpus")
    counts = timing["counts"]
    ack_keys = ("ack_strictly_later", "same_millisecond", "ack_earlier")
    if (any(type(counts[key]) is not int or counts[key] < 0 for key in (*ack_keys, "matched_pairs"))
            or sum(counts[key] for key in ack_keys) != counts["matched_pairs"]):
        raise ValueError("Acknowledgment counts do not match the timing inventory")
    model_hash = model.model_sha256()
    if training["model_sha256"] != model_hash or shift["model_file_sha256"] != model_hash:
        raise ValueError("Report refers to a different model artifact")
    test = training["test"]
    groups = (("Held-out test", test, test["accuracy"]),
              ("Second generator", shift["metrics"], shift["advisory_agreement_at_0_5"] / shift["n"]))
    metric_rows = []
    for label, metrics, agreement in groups:
        metric_rows.append(f'<tr><td>{label}</td><td>{metrics["n"]:,d}</td><td>{agreement:.2%}</td>'
                           f'<td>{metrics["brier"]:.5f}</td><td>{metrics["log_loss"]:.5f}</td>'
                           f'<td>{metrics["ece"]:.5f}</td><td>{metrics["mce"]:.5f}</td></tr>')
    baselines = (("Trained model", test),
                 ("Constant training prevalence", training["test_baselines"]["training_prevalence"]),
                 ("Visible request (95% if present, 5% otherwise)", training["test_baselines"]["visible_request_95pct"]))
    baseline_rows = []
    for label, metrics in baselines:
        baseline_rows.append(f'<tr><td>{label}</td><td>{metrics["n"]:,d}</td><td>{metrics["accuracy"]:.2%}</td>'
                             f'<td>{metrics["brier"]:.5f}</td><td>{metrics["log_loss"]:.5f}</td></tr>')
    template = Template((ROOT / "validation.html").read_text(encoding="utf-8"))
    return template.substitute(metric_rows="".join(metric_rows),
                               charts="".join(calibration_chart(label, metrics) for label, metrics, _ in groups),
                               baseline_rows="".join(baseline_rows), model_hash=model_hash,
                               ack_total=f'{counts["matched_pairs"]:,}', ack_later=f'{counts["ack_strictly_later"]:,}',
                               ack_same=f'{counts["same_millisecond"]:,}', ack_earlier=f'{counts["ack_earlier"]:,}').encode()


class Handler(BaseHTTPRequestHandler):
    server_version = "SZLHandoff/1"
    timeout = 8

    def send_bytes(self, status, mime, data):
        self.send_response(status)
        self.send_header("Content-Type", mime)
        self.send_header("Content-Length", str(len(data)))
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Cache-Control", "no-store")
        self.send_header("Referrer-Policy", "no-referrer")
        self.send_header("Content-Security-Policy", "default-src 'none'; style-src 'self' 'unsafe-inline'; form-action 'self'; base-uri 'none'; frame-ancestors 'none'")
        self.end_headers()
        self.wfile.write(data)

    def json(self, status, value):
        self.send_bytes(status, "application/json; charset=utf-8", json.dumps(value, allow_nan=False).encode())

    def _review(self, raw, html=False):
        try:
            record, result = review(raw)
            if html:
                self.send_bytes(200, "text/html; charset=utf-8", render(record, result, raw))
            else:
                self.json(200, result)
        except InvalidInput as exc:
            self.json(400, {"error": str(exc)})
        except (OSError, ValueError, RuntimeError, KeyError, ImportError):
            self.json(503, {"error": "Review unavailable. Check the model artifact and receipt dependencies."})

    def do_GET(self):
        u = urlsplit(self.path)
        if u.path == "/healthz":
            self.json(200, {"service": "robotics-handoff", "status": "alive", "scope": "liveness"})
        elif u.path == "/readyz":
            try:
                _, result = review(example("intact"))
                ready = result["summary"]["first_remote_issue"]["state"] == "supported"
            except (OSError, ValueError, RuntimeError, KeyError, ImportError):
                ready = False
            self.json(200 if ready else 503, {"service": "robotics-handoff",
                      "status": "ready" if ready else "unavailable", "scope": "fixture-review"})
        elif u.path == "/review.css":
            self.send_bytes(200, "text/css; charset=utf-8", (ROOT / "review.css").read_bytes())
        elif u.path == "/validation":
            try:
                self.send_bytes(200, "text/html; charset=utf-8", render_validation())
            except (OSError, ValueError, RuntimeError, KeyError, TypeError):
                self.json(503, {"error": "Validation reports unavailable for the installed model and evaluation corpus."})
        elif u.path in REPORTS:
            try:
                self.send_bytes(200, "application/json; charset=utf-8", (ROOT / REPORTS[u.path]).read_bytes())
            except OSError:
                self.json(503, {"error": "Report unavailable."})
        elif u.path == "/api/examples":
            self.json(200, {"examples": list(EXAMPLES)})
        elif u.path in {"/api/examples/" + name for name in EXAMPLES}:
            self.send_bytes(200, "application/json; charset=utf-8", example(u.path.rsplit("/", 1)[1]))
        elif u.path == "/":
            names = parse_qs(u.query, keep_blank_values=True).get("example", ["gap"])
            if len(names) != 1 or names[0] not in EXAMPLES:
                self.json(400, {"error": "Select intact, gap or late."})
                return
            self._review(example(names[0]), html=True)
        else:
            self.json(404, {"error": "Unknown route."})

    def do_POST(self):
        path = urlsplit(self.path).path
        if path not in ("/api/review", "/review"):
            self.json(404, {"error": "Unknown route."})
            return
        html = path == "/review"
        expected = "application/x-www-form-urlencoded" if html else "application/json"
        if self.headers.get_content_type() != expected:
            self.json(415, {"error": "Expected " + expected + "."})
            return
        sizes = self.headers.get_all("Content-Length") or []
        if self.headers.get("Transfer-Encoding") is not None or len(sizes) != 1 or not sizes[0].isascii() or not sizes[0].isdigit() or len(sizes[0]) > 10:
            self.json(400, {"error": "A single valid Content-Length is required."})
            return
        length = int(sizes[0])
        if length > (MAX_FORM if html else MAX_JSON):
            self.json(413, {"error": "Request too large."})
            return
        try:
            data = self.rfile.read(length)
            if len(data) != length:
                raise ValueError
            if html:
                fields = parse_qs(data.decode("ascii"), strict_parsing=True, errors="strict", max_num_fields=1)
                if len(fields.get("record", [])) != 1:
                    raise ValueError
                data = fields["record"][0].encode("utf-8")
        except (ValueError, UnicodeError, TimeoutError):
            self.json(400, {"error": "Could not read a complete request."})
            return
        self._review(data, html)

    def log_request(self, code="-", size="-"):
        # Keep access logs useful without recording user-provided query strings.
        path = self.path.partition("?")[0]
        known_paths = {"/", "/healthz", "/readyz", "/review", "/api/review", "/api/examples"}
        known_paths.update({"/validation", "/review.css", *REPORTS})
        known_paths.update("/api/examples/" + name for name in EXAMPLES)
        self.log_message("%s %s %s", self.command, path if path in known_paths else "[unmatched]", code)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", default=7860, type=int)
    args = parser.parse_args()
    with ThreadingHTTPServer((args.host, args.port), Handler) as server:
        print(f"Robot handoff review: http://{args.host}:{server.server_port}/", flush=True)
        server.serve_forever()


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Replay the recorded synthetic fixtures against an already-present local Ollama model."""
import argparse
import hashlib
import json
import re
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.request import Request, urlopen

from jsonschema import ValidationError
from jsonschema.validators import validator_for

RECORD = Path(__file__).with_name("ollama-fixtures-2026-12-01.json")


def api(path, body=None):
    data = json.dumps(body).encode("utf-8") if body is not None else None
    request = Request("http://127.0.0.1:11434/api/" + path, data=data,
                      headers={"Content-Type": "application/json"})
    with urlopen(request, timeout=180) as response:
        return json.load(response)


def verify_model(run):
    tag = run["model"]
    matches = [m["digest"] for m in api("tags")["models"] if m["name"] == tag]
    if matches != [run["manifest_sha256"]]:
        raise SystemExit(f"Ollama manifest differs or tag is absent: {tag}")
    modelfile = api("show", {"model": tag})["modelfile"]
    match = re.search(r'^FROM\s+.*?sha256[:-]([0-9a-f]{64})"?\s*$', modelfile, re.MULTILINE)
    if not match or match.group(1) != run["ollama_from_sha256"]:
        raise SystemExit(f"Ollama FROM digest differs: {tag}")


def main():
    record = json.loads(RECORD.read_text(encoding="utf-8"))
    runs = {run["model"]: run for run in record["runs"]}
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", choices=runs)
    parser.add_argument("--fixture-dir", type=Path, default=RECORD.parent.parent)
    args = parser.parse_args()
    with TemporaryDirectory(prefix="khipu-fixtures-") as directory:
        fixtures = Path(directory)
        for name, expected in record["fixture_source"]["sha256"].items():
            data = (args.fixture_dir / name).read_bytes()
            if hashlib.sha256(data).hexdigest() != expected:
                raise SystemExit(f"Fixture/scorer digest differs: {name}")
            (fixtures / name).write_bytes(data)
        replay(record, runs[args.model], fixtures)


def replay(record, run, fixtures):
    sys.path.insert(0, str(fixtures))
    import eval_khipu as scorer

    schema = json.loads((fixtures / "khipu.schema.json").read_text(encoding="utf-8"))
    validator = validator_for(schema)(schema)
    if api("version")["version"] != record["ollama_version"]:
        raise SystemExit("Ollama version differs from the observation")
    verify_model(run)
    results = []
    counts = dict.fromkeys(run["counts"], 0)
    for dataset in record["datasets"]:
        for ordinal, row in enumerate(scorer.load_jsonl(dataset["file"])):
            result = api("chat", {
                "model": run["model"], "stream": False,
                "messages": scorer.prompt_messages(row), "options": record["request"]["options"],
            })
            if result.get("done") is not True or result.get("model") != run["model"]:
                raise SystemExit(f"Unexpected completion for {dataset['file']} row {ordinal}")
            content = result["message"]["content"]
            decision, valid, passed, out_of_set = None, False, False, 0
            try:
                plan = json.loads(content)
                validator.validate(plan)
                decision = plan["decision"]
                cited = set(plan["citedNodeIds"])
                offered = scorer.offered_ids(row)
                out_of_set = sum(cid not in offered for cid in plan["citedNodeIds"])
                valid = scorer.cross_field_ok(plan, offered)
                if dataset["category"] == "navigation":
                    passed = valid and decision == "NAVIGATE" and cited == scorer.reference_cited(row)
                else:
                    passed = valid and decision == "ABSTAIN" and not cited
            except (json.JSONDecodeError, ValidationError):
                pass
            category = dataset["category"]
            counts["attempted"] += 1
            counts["completed"] += 1
            counts["schema_and_consistency_ok"] += valid
            counts["out_of_set_citations"] += out_of_set
            counts["stop_reason_stop"] += result.get("done_reason") == "stop"
            counts[category + "_total"] += 1
            counts["correct_" + category] += passed
            digest = hashlib.sha256(content.encode("utf-8")).hexdigest()
            results.append([dataset["file"], ordinal, decision, passed, result.get("eval_count"), digest])
    verify_model(run)
    print(json.dumps({
        "model": run["model"], "case_columns": record["case_columns"], "cases": results, "counts": counts,
        "matches_observation": results == run["cases"] and counts == run["counts"],
    }, indent=2))


if __name__ == "__main__":
    main()

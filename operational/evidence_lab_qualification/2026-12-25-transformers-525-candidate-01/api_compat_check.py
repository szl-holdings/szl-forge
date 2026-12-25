"""CPU-safe import + API compatibility evidence for qualification candidate-01.

Exercises the exact import surface the evidence lab calls
(operational/external_retrieval_lab.py, external_retrieval_reader.py,
frontier.py) under the candidate pins. No model loads, no network,
no CUDA: CPU-only import path, torch intentionally absent.
"""
import importlib
import json
import platform
import sys

pinned = {
    "transformers": "5.25.0",
    "huggingface_hub": "2.4.0",
    "tokenizers": "0.23.3",
    "kernels": "0.19.3",
    "safetensors": "0.8.0",
    "hf_xet": "1.8.2",
    "httpx2": "2.18.2",
    "httpx": "0.28.1",
}

result = {"python": sys.version.split()[0], "platform": platform.platform(),
          "torch_present": None, "pinned": {}, "lab_api_imports": {}, "status": None}
try:
    import torch  # noqa: F401
    result["torch_present"] = True
except ImportError:
    result["torch_present"] = False

for module, expected in pinned.items():
    try:
        mod = importlib.import_module(module)
        from importlib.metadata import version
        actual = version(module.replace("_", "-"))
        result["pinned"][module] = {"expected": expected, "actual": actual,
                                    "match": actual == expected}
    except Exception as exc:  # noqa: BLE001
        result["pinned"][module] = {"expected": expected, "error": repr(exc)}

lab_imports = [
    ("transformers.AutoTokenizer", "from transformers import AutoTokenizer"),
    ("transformers.AutoModel", "from transformers import AutoModel"),
    ("transformers.AutoModelForQuestionAnswering",
     "from transformers import AutoModelForQuestionAnswering"),
    ("huggingface_hub.snapshot_download", "from huggingface_hub import snapshot_download"),
    ("fastapi.FastAPI", "from fastapi import FastAPI"),
    ("fastapi.testclient.TestClient", "from fastapi.testclient import TestClient"),
]
for name, stmt in lab_imports:
    try:
        exec(stmt, {})  # noqa: S102
        result["lab_api_imports"][name] = "OK"
    except Exception as exc:  # noqa: BLE001
        result["lab_api_imports"][name] = repr(exc)

pins_ok = all(v.get("match") for v in result["pinned"].values())
apis_ok = all(v == "OK" for v in result["lab_api_imports"].values())
result["status"] = "PASS" if (pins_ok and apis_ok and result["torch_present"] is False) else "FAIL"
print(json.dumps(result, indent=2, sort_keys=True))
raise SystemExit(0 if result["status"] == "PASS" else 1)

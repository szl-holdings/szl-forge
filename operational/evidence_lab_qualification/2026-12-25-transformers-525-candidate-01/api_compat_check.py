"""Check the candidate's import surface without loading weights or accessing a device."""

import argparse
import importlib
import importlib.metadata
import importlib.util
import json
from pathlib import Path
import platform
import sys


def check_torch(mode):
    try:
        installed = importlib.metadata.version("torch")
    except importlib.metadata.PackageNotFoundError:
        installed = None
    visible = importlib.util.find_spec("torch") is not None
    result = {"mode": mode, "distribution": installed, "importable_spec": visible}
    if mode == "absent":
        result["match"] = installed is None and not visible
        return result

    expected = "2.11.0+cpu"
    result["expected"] = expected
    result["match"] = False
    if installed == expected and visible:
        try:
            import torch

            result.update(version=str(torch.__version__), cuda=torch.version.cuda, hip=torch.version.hip)
            result["match"] = (
                result["version"] == expected and result["cuda"] is None and result["hip"] is None
            )
        except Exception as exc:
            result["error"] = repr(exc)
    return result


def expected_pins():
    pins = {"hf_xet": "1.8.2", "httpx2": "2.18.2"}
    path = Path(__file__).with_name("requirements-candidate.txt")
    for line in path.read_text(encoding="utf-8").splitlines():
        requirement = line.partition("#")[0].strip()
        if requirement:
            name, version = requirement.split("==")
            pins[name.replace("-", "_")] = version
    return pins


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--torch-mode", choices=("absent", "cpu"), default="absent")
    mode = parser.parse_args().torch_mode
    torch_check = check_torch(mode)
    pins = {}
    for module, expected in expected_pins().items():
        record = {"expected": expected}
        try:
            importlib.import_module(module)
            actual = importlib.metadata.version(module.replace("_", "-"))
            record.update(actual=actual, match=actual == expected)
        except Exception as exc:
            record.update(error=repr(exc), match=False)
        pins[module] = record

    apis = {}
    for name in (
        "transformers.AutoTokenizer", "transformers.AutoModel",
        "transformers.AutoModelForQuestionAnswering", "huggingface_hub.snapshot_download",
        "fastapi.FastAPI", "fastapi.testclient.TestClient",
    ):
        module, attribute = name.rsplit(".", 1)
        try:
            getattr(importlib.import_module(module), attribute)
            apis[name] = "OK"
        except Exception as exc:
            apis[name] = repr(exc)

    passed = torch_check["match"] and all(pin["match"] for pin in pins.values()) and all(
        value == "OK" for value in apis.values()
    )
    result = {
        "python": platform.python_version(), "platform": platform.platform(),
        "torch_present": torch_check["importable_spec"], "torch": torch_check,
        "pinned": pins, "lab_api_imports": apis, "status": "PASS" if passed else "FAIL",
    }
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0 if passed else 1


if __name__ == "__main__":
    sys.exit(main())

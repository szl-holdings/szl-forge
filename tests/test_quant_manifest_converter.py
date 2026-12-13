"""The published quant manifest identifies its converter without binding a host."""
from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import pytest


ROOT = Path(__file__).resolve().parents[1]
KIT = ROOT / "tools" / "estate_payload" / "kit"
SPEC = importlib.util.spec_from_file_location("export_gguf", KIT / "export_gguf.py")
export_gguf = importlib.util.module_from_spec(SPEC)
sys.path.insert(0, str(KIT))
SPEC.loader.exec_module(export_gguf)


def test_converter_record_keeps_only_filename_and_revision(monkeypatch, tmp_path):
    monkeypatch.setattr(export_gguf, "run", lambda cmd, cwd=None: (0, "f" * 40 + "\n"))
    record = export_gguf.converter_record(tmp_path)
    assert record == {"path": "convert_hf_to_gguf.py", "git_rev": "f" * 40}
    assert str(tmp_path) not in repr(record)
    assert ":" not in record["path"] and "/" not in record["path"]


def test_converter_record_reports_unavailable_revision_without_a_path(monkeypatch, tmp_path):
    monkeypatch.setattr(export_gguf, "run", lambda cmd, cwd=None: (1, "not a repository"))
    record = export_gguf.converter_record(tmp_path)
    assert record["git_rev"] is None
    assert record["path"] == "convert_hf_to_gguf.py"


@pytest.mark.parametrize("host", ["C:\\Users\\someone\\llama.cpp", "/home/someone/llama.cpp"])
def test_converter_record_never_emits_the_supplied_directory(monkeypatch, host):
    monkeypatch.setattr(export_gguf, "run", lambda cmd, cwd=None: (0, "a" * 40))
    record = export_gguf.converter_record(Path(host))
    assert str(host) not in repr(record)
    assert record["path"] == "convert_hf_to_gguf.py"

#!/usr/bin/env python3
"""SOURCE-ONLY, OFFLINE structural verifier for the a11oy mini r2 GGUF pair.

This module never trains, downloads, imports ML frameworks, changes the
filesystem, starts subprocesses, or loads model contents. A STRUCTURAL_ONLY
result describes a bounded set of directory entries only: it is not byte-
integrity validation, release approval, production approval, or a quality
judgement.
"""
from __future__ import annotations

import argparse
import itertools
import json
import stat
import sys
from pathlib import Path

MAX_ENTRIES = 256
ENTRY_SCAN_LIMIT = MAX_ENTRIES + 1
MODEL_NAME = "Qwen3.5-0.8B"
UNSLOTH = (f"{MODEL_NAME}.Q4_K_M.gguf", f"{MODEL_NAME}.BF16-mmproj.gguf")
CANONICAL = ("a11oy-mini-r2-Q4_K_M.gguf", "a11oy-mini-r2-BF16-mmproj.gguf")
EXPECTED = frozenset(UNSLOTH + CANONICAL)
AUXILIARY_MODEFILE = "Modelfile.a11oy-r2.gguf"
FLAGS = {
    "production_approved": False,
    "publication_eligible": False,
    "external_effect": "NONE",
    "semantic_evaluation": "UNAVAILABLE",
}


def _result(state: str, **extra: object) -> dict:
    return {"state": state, **extra, **FLAGS}


def _hold(reason: str, observed: list[str] | None = None) -> dict:
    extra: dict[str, object] = {"reason": reason}
    if observed is not None:
        extra["observed_filenames"] = sorted(observed[:MAX_ENTRIES])
    return _result("HOLD", **extra)


def verify(model_dir, gguf_dir=None) -> dict:
    """Inspect, without modifying, a local GGUF pair and return a safe dict."""
    try:
        model = Path(model_dir)
        if model.is_symlink() or not model.is_dir():
            return _hold("INVALID_MODEL_DIRECTORY")
        expected = Path(str(model) + "_gguf")
        directory = expected if gguf_dir is None else Path(gguf_dir)
        if directory.is_symlink() or not directory.is_dir():
            return _hold("INVALID_DIRECTORY")
        if directory.resolve(strict=True) != expected.resolve(strict=True):
            return _hold("OUTPUT_DIR_OUT_OF_SCOPE")

        entries = list(itertools.islice(directory.iterdir(), ENTRY_SCAN_LIMIT))
        observed = sorted(entry.name for entry in entries[:MAX_ENTRIES])
        if len(entries) > MAX_ENTRIES:
            return _hold("TOO_MANY_ENTRIES", observed)

        regular: dict[str, Path] = {}
        auxiliary: Path | None = None
        for entry in entries:
            if entry.is_symlink():
                return _hold("SYMLINK_ENTRY", observed)
            if entry.is_dir():
                continue
            if entry.suffix.lower() == ".gguf":
                if entry.name == AUXILIARY_MODEFILE:
                    if not stat.S_ISREG(entry.lstat().st_mode):
                        return _hold("NOT_REGULAR_FILE", observed)
                    auxiliary = entry
                    continue
                if entry.name not in EXPECTED:
                    return _hold("UNKNOWN_GGUF", observed)
                if not stat.S_ISREG(entry.lstat().st_mode):
                    return _hold("NOT_REGULAR_FILE", observed)
                regular[entry.name] = entry

        present_unsloth = [name for name in UNSLOTH if name in regular]
        present_canonical = [name for name in CANONICAL if name in regular]
        if present_unsloth and present_canonical:
            return _hold("AMBIGUOUS_BOTH_FAMILIES", observed)
        if not present_unsloth and not present_canonical:
            return _hold("MISSING_PAIR", observed)

        family = "UNSLOTH" if present_unsloth else "CANONICAL"
        names = UNSLOTH if family == "UNSLOTH" else CANONICAL
        present = present_unsloth if family == "UNSLOTH" else present_canonical
        if len(present) == 1 and present[0].endswith("mmproj.gguf"):
            return _hold("PROJECTOR_ONLY", observed)
        if len(present) != 2:
            return _hold("MISSING_PROJECTOR", observed)

        auxiliary_files = []
        if auxiliary is not None:
            if family != "CANONICAL":
                return _hold("AUXILIARY_NOT_CANONICAL", observed)
            auxiliary_size = auxiliary.stat().st_size
            if not 1 <= auxiliary_size <= 4096:
                return _hold("AUXILIARY_SIZE_UNSUPPORTED", observed)
            auxiliary_files = [
                {"filename": AUXILIARY_MODEFILE, "size": auxiliary_size}
            ]

        sizes = {}
        for name in names:
            size = regular[name].stat().st_size
            if size <= 0:
                return _hold("EMPTY_FILE", observed)
            sizes[name] = size
        files = [
            {"filename": name, "path": str(regular[name]), "size": sizes[name]}
            for name in sorted(names)
        ]
        return _result(
            "STRUCTURAL_ONLY",
            pair_kind=family,
            filenames=sorted(names),
            observed_filenames=observed,
            files=files,
            auxiliary_files=auxiliary_files,
        )
    except (OSError, ValueError, TypeError):
        return _hold("INVALID_DIRECTORY")


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", required=True)
    parser.add_argument("--gguf-dir")
    args = parser.parse_args(argv)
    result = verify(args.model_dir, args.gguf_dir)
    print(json.dumps(result, sort_keys=True, separators=(",", ":")))
    return 0 if result["state"] == "STRUCTURAL_ONLY" else 2


if __name__ == "__main__":
    sys.exit(main())

# SPDX-License-Identifier: Apache-2.0
"""Bounded CPU check for a single root PEFT adapter, with no tensor allocation."""
import hashlib
import json
import re
import struct


MAX_HEADER = 8 * 1024 * 1024
MAX_BYTES = 1024 ** 3


def unique(pairs):
    value = dict(pairs)
    if len(value) != len(pairs):
        raise ValueError("duplicate header key")
    return value


def invalid(value):
    raise ValueError("invalid JSON number")


def audit_extents(header, expected_bytes, header_bytes):
    """Check that the tensor spans cover the entire declared data region."""
    if not isinstance(header, dict) or not header:
        raise ValueError("header must be a non-empty dict")
    if type(expected_bytes) is not int or type(header_bytes) is not int or expected_bytes < 0 or header_bytes < 0:
        raise ValueError("sizes must be non-negative exact integers")
    body = expected_bytes - 8 - header_bytes
    if body < 0:
        raise ValueError("body size is negative")
    sizes = {"F32": 4, "F16": 2, "BF16": 2}
    spans = []
    for key, ent in header.items():
        if key == "__metadata__":
            if not isinstance(ent, dict) or not all(isinstance(k, str) and isinstance(v, str) for k, v in ent.items()):
                raise ValueError("bad metadata")
            continue
        if not isinstance(key, str) or not key.strip():
            raise ValueError("bad name")
        if not isinstance(ent, dict):
            raise ValueError("tensor entry must be a dict")
        shape = ent.get("shape")
        dtype = ent.get("dtype")
        offs = ent.get("data_offsets")
        if not isinstance(shape, list) or not 1 <= len(shape) <= 8:
            raise ValueError("bad shape")
        for d in shape:
            if type(d) is not int or not 0 < d <= body:
                raise ValueError("bad shape dim")
        if not isinstance(dtype, str) or dtype not in sizes:
            raise ValueError("bad dtype")
        if not isinstance(offs, list) or len(offs) != 2:
            raise ValueError("bad data_offsets")
        s, e = offs
        if type(s) is not int or type(e) is not int or not 0 <= s < e <= body:
            raise ValueError("bad data_offsets")
        n = 1
        for d in shape:
            n *= d
        if e - s != n * sizes[dtype]:
            raise ValueError("extent length mismatch")
        spans.append((s, e))
    if not spans:
        raise ValueError("no tensors")
    spans.sort()
    pos = 0
    for s, e in spans:
        if s != pos:
            raise ValueError("gap, overlap, or ordering issue")
        pos = e
    if pos != body:
        raise ValueError("trailing bytes")
    return len(spans)


def verify_stream(stream, expected_bytes, expected_sha256):
    """Verify length, digest and structural coverage together. Never call torch."""
    if type(expected_bytes) is not int or not 10 < expected_bytes <= MAX_BYTES:
        raise ValueError("unsupported adapter size")
    if not isinstance(expected_sha256, str) or not re.fullmatch("[a-f0-9]{64}", expected_sha256):
        raise ValueError("invalid adapter digest")
    h = hashlib.sha256()
    prefix = stream.read(8)
    if len(prefix) != 8:
        raise ValueError("missing safetensors prefix")
    size = struct.unpack("<Q", prefix)[0]
    if not 1 < size <= MAX_HEADER or size + 8 >= expected_bytes:
        raise ValueError("invalid safetensors header length")
    raw = stream.read(size)
    if len(raw) != size or not raw.startswith(b"{"):
        raise ValueError("invalid safetensors header")
    decoder = json.JSONDecoder(object_pairs_hook=unique, parse_constant=invalid)
    text = raw.decode("utf-8")
    header, end = decoder.raw_decode(text)
    if text[end:].strip(" "):
        raise ValueError("unexpected header padding")
    tensors = audit_extents(header, expected_bytes, size)
    h.update(prefix)
    h.update(raw)
    seen = 8 + size
    while seen < expected_bytes:
        data = stream.read(min(expected_bytes - seen, 1024 * 1024))
        if not data:
            raise ValueError("truncated adapter")
        seen += len(data)
        h.update(data)
    if stream.read(1):
        raise ValueError("surplus adapter bytes")
    if h.hexdigest() != expected_sha256:
        raise ValueError("adapter digest mismatch")
    return {"bytes": seen, "sha256": h.hexdigest(), "tensors": tensors}

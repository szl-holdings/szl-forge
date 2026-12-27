"""Seal only the three private writer receipts for the designated owner.

The runner receives a public encryption certificate. The decryption key stays
with the owner. Never open a raw inventory or print receipt contents.
"""

import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile


def openssl(*args, data=b""):
    return subprocess.run(
        ["openssl", *args], input=data, capture_output=True, check=True, timeout=15
    ).stdout


def seal(directory, phase, pem, expected):
    if phase not in ("preflight", "apply", "final"):
        raise ValueError("unknown receipt phase")
    if not re.fullmatch("[0-9a-f]{64}", expected):
        raise ValueError("certificate fingerprint required")
    if "PRIVATE KEY" in pem or pem.count("BEGIN CERTIFICATE") != 1:
        raise ValueError("one public certificate required")
    cert = openssl("x509", "-outform", "DER", data=pem.encode("ascii"))
    if hashlib.sha256(cert).hexdigest() != expected:
        raise ValueError("unexpected certificate")
    openssl("x509", "-inform", "DER", "-checkend", "86400", "-noout", data=cert)
    source = directory / f"hf-visibility-{phase}-receipt.json"
    data = source.read_bytes()
    if not data or len(data) > 4_000_000:
        raise ValueError("invalid receipt size")
    record = json.loads(data)
    if record.get("phase") != ("VERIFY" if phase == "final" else phase.upper()):
        raise ValueError("unexpected receipt phase")
    if record.get("status") not in ("PASS", "FAIL"):
        raise ValueError("invalid receipt status")
    # Canonicalize the parsed certificate so additional PEM objects are ignored.
    with tempfile.TemporaryDirectory() as scratch:
        recipient = Path(scratch) / "recipient.pem"
        recipient.write_bytes(openssl("x509", "-inform", "DER", data=cert))
        encrypted = openssl(
            "cms", "-encrypt", "-binary", "-outform", "DER", "-aes-256-gcm",
            "-recip", str(recipient), "-keyopt", "rsa_padding_mode:oaep",
            "-keyopt", "rsa_oaep_md:sha256", data=data,
        )
    if not encrypted:
        raise ValueError("receipt encryption failed")
    target = directory / f"hf-visibility-{phase}.cms"
    with target.open("xb") as output:
        output.write(encrypted)
    print(json.dumps({"phase": phase, "sealed_sha256": hashlib.sha256(encrypted).hexdigest()}))
    return target


if __name__ == "__main__":
    try:
        seal(Path(os.environ["RUNNER_TEMP"]), sys.argv[1],
             os.environ["RECEIPT_CERT_PEM"], os.environ["RECEIPT_CERT_SHA256"])
    except Exception:
        raise SystemExit("visibility receipt could not be sealed") from None

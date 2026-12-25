"""Reproduce the submission's public practice results on a pinned hosted T4."""

import argparse
from hashlib import file_digest
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import NamedTemporaryFile
from zipfile import ZIP_DEFLATED, ZipFile


ROOT = Path(__file__).resolve().parents[1]
MANIFEST = "benchmark-source-manifest.json"


def digest(path):
    with path.open("rb") as handle:
        return file_digest(handle, "sha256").hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--kit", type=Path, required=True, help="Original participant kit ZIP")
    parser.add_argument("--evidence-dir", type=Path, required=True, help="New directory outside the checkout")
    args = parser.parse_args()
    kit = args.kit.resolve(strict=True)
    evidence = args.evidence_dir.resolve()
    if evidence.is_relative_to(ROOT):
        parser.error("--evidence-dir must be outside the checkout")

    manifest = json.loads((ROOT / MANIFEST).read_text(encoding="utf-8"))
    for name, expected in manifest["sha256"].items():
        source = (ROOT / name).resolve()
        if not source.is_relative_to(ROOT) or digest(source) != expected:
            raise ValueError(f"Source checksum mismatch: {name}")

    evidence.mkdir()
    snapshot = evidence / "source.zip"
    with ZipFile(snapshot, "x", compression=ZIP_DEFLATED) as archive:
        archive.write(ROOT / MANIFEST, MANIFEST)
        for name in manifest["sha256"]:
            archive.write(ROOT / name, name)

    run = evidence / "public"
    subprocess.run(
        [sys.executable, "-B", "-m", "benchmarks.compare_public", "--mode", "public",
         "--kit", str(kit), "--snapshot", str(snapshot), "--out", str(run)],
        cwd=ROOT, check=True,
    )
    completion = json.loads((run / "completion.json").read_text(encoding="utf-8"))
    practice = run / "practice.json"
    if (completion["status"] not in {"all_public_guards_passed", "public_guard_failed"}
            or digest(practice) != completion["artifact_sha256"]["practice.json"]):
        raise ValueError("The benchmark did not produce a verified complete practice result.")

    destination = ROOT / "results/practice.json"
    destination.parent.mkdir(exist_ok=True)
    with NamedTemporaryFile(dir=destination.parent, suffix=".tmp", delete=False) as handle:
        pending = Path(handle.name)
        handle.write(practice.read_bytes())
    try:
        os.replace(pending, destination)
    finally:
        pending.unlink(missing_ok=True)


if __name__ == "__main__":
    main()

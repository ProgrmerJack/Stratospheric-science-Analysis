"""Small, explicit run records for manuscript-revision calculations."""
from __future__ import annotations

import hashlib
import importlib.metadata
import json
from pathlib import Path
import shlex
import sys
from datetime import datetime, timezone


def write_run_record(path: Path, inputs: list[Path], *, seed: int | None,
                     specification: str) -> None:
    versions = {}
    for name in ("numpy", "pandas", "scipy", "statsmodels", "scikit-learn", "netCDF4"):
        try:
            versions[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            versions[name] = None
    hashes = {}
    for source in inputs:
        with source.open("rb") as stream:
            hashes[str(source.resolve())] = hashlib.file_digest(stream, "sha256").hexdigest()
    record = {"utc": datetime.now(timezone.utc).isoformat(), "python": sys.version,
              "command": shlex.join([sys.executable, *sys.argv]), "cwd": str(Path.cwd()),
              "seed": seed, "packages": versions, "inputs_sha256": hashes,
              "specification": specification}
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")

"""Create, fill and publish a new version of the Zenodo archive through the Zenodo REST API.

The token and API base URL are read from .env (ZENODO_API_TOKEN, ZENODO_API_URL) and never printed.
Archive layout (same as v11): scripts.zip holds the git-tracked files under scripts/ at HEAD;
outputs.zip holds every file under outputs/ except __pycache__; README.md and requirements.txt
are the repository files; the Data_*.zip files are carried over unchanged from the previous version.

Steps, run from the repository root, each checked before the next:
  python scripts/zenodo_new_version.py build OUTDIR             # write scripts.zip and outputs.zip
  python scripts/zenodo_new_version.py draft PREVIOUS_RECORD_ID # new-version draft; prints its id and reserved DOI
  python scripts/zenodo_new_version.py upload DRAFT_ID FILE...  # replace same-named files in the draft
  python scripts/zenodo_new_version.py set-version DRAFT_ID v12 # version label and today's publication date
  python scripts/zenodo_new_version.py show DRAFT_ID            # metadata and file checksums
  python scripts/zenodo_new_version.py publish DRAFT_ID         # irreversible
"""
from __future__ import annotations

import datetime as dt
import hashlib
import json
import re
import subprocess
import sys
import urllib.error
import urllib.request
import zipfile
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parents[1]


def config() -> tuple[str, str]:
    env = {}
    for line in (BASE_DIR / ".env").read_text().splitlines():
        match = re.match(r"\s*([A-Za-z_][A-Za-z0-9_]*)\s*=\s*(.*?)\s*$", line)
        if match:
            env[match.group(1)] = match.group(2).strip("\"'")
    return env["ZENODO_API_URL"].rstrip("/"), env["ZENODO_API_TOKEN"]


def request(method: str, url: str, data: bytes | None = None, content_type: str = "application/json") -> dict:
    _, token = config()
    req = urllib.request.Request(url, data=data, method=method,
                                 headers={"Authorization": f"Bearer {token}", "Content-Type": content_type})
    try:
        with urllib.request.urlopen(req, timeout=3600) as response:
            body = response.read()
    except urllib.error.HTTPError as error:
        raise SystemExit(f"{method} {url} -> HTTP {error.code}: {error.read()[:500]!r}")
    return json.loads(body) if body else {}


def md5(path: Path) -> str:
    digest = hashlib.md5()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def build(outdir: str) -> None:
    out = Path(outdir)
    out.mkdir(parents=True, exist_ok=True)
    tracked = subprocess.run(["git", "ls-files", "scripts"], cwd=BASE_DIR, check=True,
                             capture_output=True, text=True).stdout.split()
    dirty = subprocess.run(["git", "status", "--porcelain", "scripts"], cwd=BASE_DIR, check=True,
                           capture_output=True, text=True).stdout.strip()
    if dirty:
        raise SystemExit(f"scripts/ has uncommitted changes; commit first so the archive matches HEAD:\n{dirty}")
    outputs = sorted(p for p in (BASE_DIR / "outputs").rglob("*") if p.is_file() and "__pycache__" not in p.parts)
    for name, files in (("scripts.zip", [BASE_DIR / f for f in sorted(tracked)]), ("outputs.zip", outputs)):
        with zipfile.ZipFile(out / name, "w", compression=zipfile.ZIP_DEFLATED, allowZip64=True) as archive:
            for path in files:
                archive.write(path, path.relative_to(BASE_DIR).as_posix())
        print(f"{out / name}: {len(files)} files, {(out / name).stat().st_size} bytes, md5 {md5(out / name)}")


def draft(previous_id: str) -> None:
    api, _ = config()
    created = request("POST", f"{api}/{previous_id}/actions/newversion")
    latest = created["links"]["latest_draft"]
    record = request("GET", latest)
    print(f"draft id {record['id']}; reserved DOI {record['metadata']['prereserve_doi']['doi']}")


def upload(draft_id: str, files: list[str]) -> None:
    api, _ = config()
    record = request("GET", f"{api}/{draft_id}")
    if record["submitted"] and record["state"] == "done":
        raise SystemExit("record is already published")
    existing = {f["filename"]: f for f in record["files"]}
    bucket = record["links"]["bucket"]
    for name in files:
        path = Path(name)
        if path.name in existing:
            request("DELETE", existing[path.name]["links"]["self"])
        with path.open("rb") as handle:
            result = request("PUT", f"{bucket}/{path.name}", data=handle.read(), content_type="application/octet-stream")
        local = md5(path)
        remote = result.get("checksum", "").removeprefix("md5:")
        if remote != local:
            raise SystemExit(f"checksum mismatch for {path.name}: local {local}, Zenodo {remote}")
        print(f"uploaded {path.name} ({path.stat().st_size} bytes, md5 {local} verified)")


def set_version(draft_id: str, version: str) -> None:
    api, _ = config()
    metadata = request("GET", f"{api}/{draft_id}")["metadata"]
    metadata["version"] = version
    metadata["publication_date"] = dt.date.today().isoformat()
    metadata.pop("doi", None)
    request("PUT", f"{api}/{draft_id}", data=json.dumps({"metadata": metadata}).encode())
    print(f"draft {draft_id}: version {version}, publication date {metadata['publication_date']}")


def show(draft_id: str) -> None:
    api, _ = config()
    record = request("GET", f"{api}/{draft_id}")
    meta = record["metadata"]
    print(f"state {record['state']}, submitted {record['submitted']}, version {meta.get('version')}, "
          f"date {meta.get('publication_date')}, DOI {meta.get('prereserve_doi', {}).get('doi')}")
    for f in record["files"]:
        print(f"  {f['filename']}  {f['filesize']}  {f['checksum']}")


def publish(draft_id: str) -> None:
    api, _ = config()
    record = request("POST", f"{api}/{draft_id}/actions/publish")
    print(f"published {record['doi']} ({record['links'].get('record_html') or record['links'].get('html')})")


if __name__ == "__main__":
    command, *args = sys.argv[1:] or ["help"]
    actions = {"build": lambda: build(args[0]), "draft": lambda: draft(args[0]),
               "upload": lambda: upload(args[0], args[1:]), "set-version": lambda: set_version(args[0], args[1]),
               "show": lambda: show(args[0]), "publish": lambda: publish(args[0])}
    if command not in actions:
        raise SystemExit(__doc__)
    actions[command]()

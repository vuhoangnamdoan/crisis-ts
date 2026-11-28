"""Downloads with retries and a manifest (URL, size, sha256, date) so every raw file is traceable."""

from __future__ import annotations

import hashlib
import json
import time
from datetime import datetime, timezone
from pathlib import Path

import requests

from ..store import PKG_DIR

RAW_DIR = PKG_DIR / "raw"
USER_AGENT = "geoalign-research/0.1"      # generic; no personal data


def file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


class Manifest:
    def __init__(self, path: Path = RAW_DIR / "MANIFEST.json"):
        self.path = Path(path)
        self.entries = json.loads(self.path.read_text()) if self.path.exists() else {}

    def record(self, rel: str, url: str, path: Path, **extra) -> None:
        self.entries[rel] = {"url": url, "bytes": path.stat().st_size, "sha256": file_sha256(path),
                             "downloaded_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                             **extra}
        self.save()

    def save(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text(json.dumps(self.entries, indent=2, sort_keys=True))


def fetch(url: str, dest: Path, manifest: Manifest | None = None, force: bool = False,
          retries: int = 3, timeout_s: float = 120, **extra) -> Path:
    """Download ``url`` to ``dest`` (skipped if present unless ``force``). Atomic via a .part file."""
    dest = Path(dest)
    if dest.exists() and not force:
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    for attempt in range(retries + 1):
        try:
            with requests.get(url, stream=True, timeout=timeout_s,
                              headers={"User-Agent": USER_AGENT}) as r:
                r.raise_for_status()
                with open(tmp, "wb") as fh:
                    for chunk in r.iter_content(1 << 20):
                        fh.write(chunk)
            tmp.replace(dest)
            break
        except requests.RequestException:
            if attempt == retries:
                raise
            time.sleep(2 ** (attempt + 1))
    if manifest is not None:
        manifest.record(str(dest.relative_to(RAW_DIR)) if dest.is_relative_to(RAW_DIR) else str(dest),
                        url, dest, **extra)
    return dest

"""Image pinning: every image a reference app pulls must be addressed by digest, so a
re-run next month (or on another cluster) pulls the same bits. `lint` fails CI on any
tag-only reference; `pin` resolves tags to digests with `docker buildx imagetools`."""

from __future__ import annotations

import re
import subprocess
from pathlib import Path

IMAGE_RE = re.compile(
    r"""(?P<lead>(?:^\s*-?\s*image:\s*|^FROM\s+(?:--platform=\S+\s+)?))["']?(?P<ref>[\w./:@-]+)["']?""",
    re.M,
)
# Images built inside this repo; pinned by the CI build output, not by a registry digest.
LOCAL_PREFIXES = ("dockside-sim",)
SCAN_GLOBS = ("deploy/**/*.yaml", "deploy/**/*.yml", "docker-compose*.yml", "Dockerfile*")


def find_images(root: Path) -> list[tuple[Path, int, str]]:
    out = []
    for g in SCAN_GLOBS:
        for p in sorted(root.glob(g)):
            text = p.read_text(encoding="utf-8")
            for m in IMAGE_RE.finditer(text):
                ref = m.group("ref")
                if ref.startswith("$") or ref.lower() == "scratch":
                    continue
                out.append((p, text.count("\n", 0, m.start()) + 1, ref))
    return out


def unpinned(root: Path) -> list[tuple[Path, int, str]]:
    return [
        (p, ln, ref) for p, ln, ref in find_images(root)
        if "@sha256:" not in ref and not ref.startswith(LOCAL_PREFIXES)
    ]


def resolve_digest(ref: str) -> str:
    out = subprocess.run(
        ["docker", "buildx", "imagetools", "inspect", ref],
        capture_output=True, text=True, check=True, timeout=120,
    ).stdout
    m = re.search(r"^Digest:\s+(sha256:[0-9a-f]{64})", out, re.M)
    if not m:
        raise RuntimeError(f"no digest in imagetools output for {ref}")
    return m.group(1)


def pin(root: Path, dry_run: bool = False) -> list[str]:
    changes = []
    for path, _, ref in unpinned(root):
        new = f"{ref}@{resolve_digest(ref)}"
        changes.append(f"{path}: {ref} -> {new}")
        if not dry_run:
            path.write_text(path.read_text(encoding="utf-8").replace(ref, new, 1), encoding="utf-8")
    return changes

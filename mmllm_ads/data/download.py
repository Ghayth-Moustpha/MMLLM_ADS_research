"""Download the thesis datasets into .data/ (git-ignored).

Usage (from repo root):
    python -m mmllm_ads.data.download --list
    python -m mmllm_ads.data.download --check            # verify every source is reachable, no download
    python -m mmllm_ads.data.download --all              # gtsrb + bddx + drivelm
    python -m mmllm_ads.data.download gtsrb bddx
    python -m mmllm_ads.data.download drivelm-official   # gated, needs HF_TOKEN

Downloads resume after interruption (Ctrl-C and rerun). Finished items are marked
with a `.done/<file>` stamp and skipped on reruns. With --no-extract, archives are
not stamped, so a later normal run extracts them without downloading again.

HF token lookup order: --token, $HF_TOKEN, .env (HF_TOKEN=...), `hf auth login` cache.
"""

from __future__ import annotations

import argparse
import hashlib
import os
import shutil
import sys
import tarfile
import zipfile
from pathlib import Path

import requests
from tqdm import tqdm

from .registry import DATASETS, DEFAULT_SET, Dataset, RemoteFile

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_ROOT = REPO_ROOT / ".data"
CHUNK = 1 << 20


# --------------------------------------------------------------------------- token
def resolve_token(cli_token: str | None) -> str | None:
    if cli_token:
        return cli_token
    for var in ("HF_TOKEN", "HUGGING_FACE_HUB_TOKEN"):
        if os.environ.get(var):
            return os.environ[var]
    env_file = REPO_ROOT / ".env"
    if env_file.exists():
        for line in env_file.read_text().splitlines():
            key, _, val = line.partition("=")
            if key.strip() in ("HF_TOKEN", "HUGGING_FACE_HUB_TOKEN") and val.strip():
                return val.strip().strip("'\"")
    try:
        from huggingface_hub import get_token

        return get_token()
    except Exception:
        return None


# --------------------------------------------------------------------------- helpers
def human(n: float) -> str:
    for unit in ("B", "KB", "MB", "GB", "TB"):
        if n < 1024:
            return f"{n:.1f}{unit}"
        n /= 1024
    return f"{n:.1f}PB"


def md5sum(path: Path) -> str:
    h = hashlib.md5()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(CHUNK), b""):
            h.update(chunk)
    return h.hexdigest()


def safe_extract(archive: Path, dest: Path) -> None:
    dest = dest.resolve()
    if archive.suffix == ".zip":
        with zipfile.ZipFile(archive) as zf:
            for member in zf.namelist():
                target = (dest / member).resolve()
                if not str(target).startswith(str(dest)):
                    raise RuntimeError(f"Unsafe path in {archive.name}: {member}")
            zf.extractall(dest)
    elif archive.suffix in (".tar", ".gz", ".tgz"):
        with tarfile.open(archive) as tf:
            if sys.version_info >= (3, 12):
                tf.extractall(dest, filter="data")
            else:
                for m in tf.getmembers():
                    target = (dest / m.name).resolve()
                    if not str(target).startswith(str(dest)) or m.issym() or m.islnk():
                        raise RuntimeError(f"Unsafe member in {archive.name}: {m.name}")
                tf.extractall(dest)
    else:
        raise ValueError(f"Don't know how to extract {archive}")


# --------------------------------------------------------------------------- download backends
def http_download(rf: RemoteFile, out: Path) -> None:
    """Resumable HTTP download with Range requests."""
    part = out.with_suffix(out.suffix + ".part")
    pos = part.stat().st_size if part.exists() else 0
    headers = {"Range": f"bytes={pos}-"} if pos else {}
    with requests.get(rf.url, headers=headers, stream=True, timeout=60) as r:
        if r.status_code == 416:  # already complete
            pass
        else:
            r.raise_for_status()
            if pos and r.status_code != 206:  # server ignored Range -> restart
                pos = 0
            total = pos + int(r.headers.get("content-length", 0)) or rf.size
            with part.open("ab" if pos else "wb") as f, tqdm(
                total=total, initial=pos, unit="B", unit_scale=True, desc=rf.filename
            ) as bar:
                for chunk in r.iter_content(CHUNK):
                    f.write(chunk)
                    bar.update(len(chunk))
    if rf.verify_size and rf.size and part.stat().st_size != rf.size:
        bad = part.stat().st_size
        part.unlink()
        raise RuntimeError(f"size mismatch for {rf.filename}: {bad} != {rf.size} bytes (rerun to retry)")
    if rf.filename.endswith(".json"):
        import json

        json.loads(part.read_text())  # truncated / HTML error page -> raises
    if rf.md5:
        got = md5sum(part)
        if got != rf.md5:
            part.unlink()
            raise RuntimeError(f"md5 mismatch for {rf.filename}: {got} != {rf.md5}")
    part.rename(out)


def hf_download(ds: Dataset, rf: RemoteFile, dest: Path, token: str | None) -> Path:
    from huggingface_hub import hf_hub_download
    from huggingface_hub.utils import GatedRepoError, RepositoryNotFoundError

    try:
        # Resumable; LFS sha256 is verified by huggingface_hub.
        return Path(
            hf_hub_download(
                repo_id=ds.hf_repo,
                repo_type="dataset",
                filename=rf.filename,
                revision=ds.hf_revision,
                local_dir=dest,
                token=token,
            )
        )
    except (GatedRepoError, RepositoryNotFoundError) as e:
        raise SystemExit(
            f"\n[{ds.name}] Access denied to {ds.hf_repo}.\n"
            f"  1) Accept the terms at https://huggingface.co/datasets/{ds.hf_repo}\n"
            f"  2) Provide a token: export HF_TOKEN=hf_xxx  (or put it in .env)\n"
            f"  ({type(e).__name__})"
        ) from None


# --------------------------------------------------------------------------- per dataset
def download_dataset(ds: Dataset, root: Path, token: str | None, extract: bool, keep: bool) -> None:
    dest = root / ds.name
    stamps = dest / ".done"
    stamps.mkdir(parents=True, exist_ok=True)
    print(f"\n=== {ds.name}  ({ds.level})  {human(ds.total_size)} -> {dest}")
    if ds.gated and not token:
        raise SystemExit(f"[{ds.name}] is gated: set HF_TOKEN (see .env.example).")

    free = shutil.disk_usage(root).free
    if free < ds.total_size * (2 if extract else 1):
        print(f"  ! warning: only {human(free)} free; need ~{human(ds.total_size * 2)} incl. extraction")

    for rf in ds.files:
        stamp = stamps / rf.filename
        if stamp.exists():
            print(f"  ✓ {rf.filename} already done, skipping")
            continue
        out = dest / rf.filename
        if not out.exists():
            print(f"  ↓ {rf.filename} ({human(rf.size)})")
            if rf.url:
                http_download(rf, out)
            else:
                out = hf_download(ds, rf, dest, token)
        if extract and rf.extract:
            print(f"  ⇲ extracting {rf.filename}")
            safe_extract(out, dest)
            if not keep:
                out.unlink()
        if extract or not rf.extract:
            stamp.touch()  # a packed archive is not 'done': a later run extracts it
    if extract:
        print(f"  ✔ {ds.name} ready in {dest}")
    else:
        print(f"  ✔ {ds.name} downloaded (archives not extracted) in {dest}")


def check_dataset(ds: Dataset, token: str | None) -> bool:
    """HEAD every file: confirms reachability/auth without downloading."""
    ok = True
    print(f"\n=== {ds.name}  ({ds.level})")
    for rf in ds.files:
        if rf.url:
            url, headers = rf.url, {}
        else:
            url = f"https://huggingface.co/datasets/{ds.hf_repo}/resolve/{ds.hf_revision}/{rf.filename}"
            headers = {"Authorization": f"Bearer {token}"} if token else {}
        try:
            r = requests.head(url, headers=headers, allow_redirects=True, timeout=30)
            good = r.status_code == 200
            # x-linked-size = real LFS size on HF; raw GitHub serves gzip-compressed length
            size = int(r.headers.get("x-linked-size") or 0) if good else 0
        except requests.RequestException as e:
            good, size = False, 0
            r = type("R", (), {"status_code": str(e)})
        ok &= good
        mark = "✓" if good else "✗"
        extra = "" if good else ("  (gated: needs HF_TOKEN + accepted terms)" if ds.gated else "")
        print(f"  {mark} {r.status_code} {rf.filename:32s} {human(size or rf.size):>9s}{extra}")
    return ok


# --------------------------------------------------------------------------- CLI
def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("datasets", nargs="*", help=f"any of: {', '.join(DATASETS)}")
    p.add_argument("--all", action="store_true", help=f"download {', '.join(DEFAULT_SET)}")
    p.add_argument("--list", action="store_true", help="list datasets and exit")
    p.add_argument("--check", action="store_true", help="check sources are reachable; no download")
    p.add_argument("--root", type=Path, default=Path(os.environ.get("MMLLM_ADS_DATA", DEFAULT_ROOT)))
    p.add_argument("--token", help="HF token (else $HF_TOKEN / .env / hf login)")
    p.add_argument("--no-extract", action="store_true", help="keep archives packed")
    p.add_argument("--keep-archives", action="store_true", help="don't delete archives after extraction")
    a = p.parse_args(argv)

    if a.list:
        for ds in DATASETS.values():
            tag = " [gated]" if ds.gated else ""
            src = ds.hf_repo and f"hf://datasets/{ds.hf_repo}" or "http"
            print(f"{ds.name:18s} {human(ds.total_size):>9s}  {ds.level}{tag}\n{'':18s} {src}\n{'':18s} {ds.description}\n")
        return 0

    names = list(DEFAULT_SET) if a.all else a.datasets
    token = resolve_token(a.token)
    if a.check and not names:  # all datasets; gated ones only when a token is available
        names = [k for k, d in DATASETS.items() if token or not d.gated]
        skipped = [k for k, d in DATASETS.items() if d.gated and not token]
        if skipped:
            print(f"(skipping gated {', '.join(skipped)}: no HF token; pass it by name to check anyway)")
    if not names:
        p.print_help()
        return 1
    unknown = [n for n in names if n not in DATASETS]
    if unknown:
        p.error(f"unknown dataset(s): {unknown}; choose from {list(DATASETS)}")

    if a.check:
        results = [check_dataset(DATASETS[n], token) for n in names]
        return 0 if all(results) else 2

    a.root.mkdir(parents=True, exist_ok=True)
    for n in names:
        download_dataset(DATASETS[n], a.root, token, not a.no_extract, a.keep_archives)
    return 0


if __name__ == "__main__":
    sys.exit(main())

"""Download the public test sets once, from their official sources, into a local folder.

Only ``git`` (for the two git repositories) and the standard library are used. The OEIS repository holds about
400,000 files: it is cloned without file contents, and only the sampled sequences are then checked out, so the
download stays small while the sample is exactly the one a full clone would give.
"""

from __future__ import annotations

import hashlib
import os
import shutil
import subprocess
import tarfile
import urllib.request

from . import gsm8k, lm, oeis

SOURCES = {
    "oeis": {"repo": "https://github.com/oeis/oeisdata", "licence": "CC BY-SA 4.0 (OEIS Foundation)"},
    "arc": {"repo": "https://github.com/fchollet/ARC-AGI", "licence": "Apache 2.0"},
    "babi": {"url": "https://dl.fbaipublicfiles.com/babi/tasks_1-20_v1-2.tar.gz",
             "licence": "see https://research.facebook.com/downloads/babi/"},
    "lm": {"repo": lm.REPO, "licence": "public domain (Project Gutenberg texts, licence header and footer removed)"},
    "gsm8k": {"repo": gsm8k.REPO, "licence": "MIT (OpenAI)"},
}
DEFAULT_DIR = os.path.join(os.path.expanduser("~"), ".genesis", "bench")


def _git(*args: str, cwd=None, timeout: int = 1800) -> str:
    out = subprocess.run(["git", *args], cwd=cwd, capture_output=True, text=True, timeout=timeout)
    if out.returncode != 0:
        raise RuntimeError(f"git {' '.join(args[:2])} failed: {out.stderr.strip()[-400:]}")
    return out.stdout


def fetch_arc(root: str) -> dict:
    dest = os.path.join(root, "ARC-AGI")
    if not os.path.isdir(os.path.join(dest, ".git")):
        _git("clone", "--depth", "1", SOURCES["arc"]["repo"], dest)
    return {"path": dest, "commit": _git("-C", dest, "rev-parse", "HEAD").strip()}


def fetch_oeis(root: str, n: int = 500, seed: int = 2026) -> dict:
    dest = os.path.join(root, "oeisdata")
    if not os.path.isdir(os.path.join(dest, ".git")):
        _git("clone", "--depth", "1", "--filter=blob:none", "--sparse", SOURCES["oeis"]["repo"], dest)
    sample = oeis.sample_ids(oeis.list_sequences(dest), n, seed)
    listing = os.path.join(dest, ".git", "genesis-sample.txt")
    with open(listing, "w") as fh:
        fh.write("".join(f"/{p}\n" for p in sample))
    with open(listing) as fh:
        out = subprocess.run(["git", "-C", dest, "sparse-checkout", "set", "--no-cone", "--stdin"], stdin=fh,
                             capture_output=True, text=True, timeout=3600)
    if out.returncode != 0:
        raise RuntimeError(f"git sparse-checkout failed: {out.stderr.strip()[-400:]}")
    return {"path": dest, "commit": _git("-C", dest, "rev-parse", "HEAD").strip(), "sampled": len(sample),
            "seed": seed}


def fetch_babi(root: str, url: str = SOURCES["babi"]["url"], archive: str = None) -> dict:
    dest = os.path.join(root, "babi")
    os.makedirs(dest, exist_ok=True)
    path = archive or os.path.join(dest, "tasks_1-20_v1-2.tar.gz")
    if archive is None and not os.path.exists(path):
        tmp = path + ".part"
        with urllib.request.urlopen(url, timeout=120) as resp, open(tmp, "wb") as fh:
            shutil.copyfileobj(resp, fh)
        os.replace(tmp, path)
    with open(path, "rb") as fh:
        digest = hashlib.sha256(fh.read()).hexdigest()
    with tarfile.open(path) as tar:
        base = os.path.realpath(dest)
        for m in tar.getmembers():  # refuse links and paths that leave the folder
            target = os.path.realpath(os.path.join(dest, m.name))
            if not (m.isfile() or m.isdir()) or not target.startswith(base + os.sep):
                raise RuntimeError(f"unsafe entry in the bAbI archive: {m.name}")
        if hasattr(tarfile, "data_filter"):
            tar.extractall(dest, filter="data")
        else:
            tar.extractall(dest)
    return {"path": os.path.join(dest, "tasks_1-20_v1-2"), "archive_sha256": digest}


def fetch_lm(root: str) -> dict:
    """The French novels (scored books and training-only books), one shallow clone each; the commit measured is
    recorded next to the one found."""
    dest = os.path.join(root, "gutenberg-fr")
    os.makedirs(dest, exist_ok=True)
    books = {}
    for repo, _, measured in lm.BOOKS + lm.EXTRA_BOOKS:
        path = os.path.join(dest, repo)
        if not os.path.isdir(os.path.join(path, ".git")):
            _git("clone", "--depth", "1", lm.REPO.format(repo), path)
        commit = _git("-C", path, "rev-parse", "--short=7", "HEAD").strip()
        books[repo] = {"commit": commit, "same_as_measured": commit == measured}
    return {"path": dest, "books": books}


def fetch_gsm8k(root: str) -> dict:
    dest = os.path.join(root, "grade-school-math")
    if not os.path.isdir(os.path.join(dest, ".git")):
        _git("clone", "--depth", "1", SOURCES["gsm8k"]["repo"], dest)
    return {"path": dest, "commit": _git("-C", dest, "rev-parse", "HEAD").strip()}


def fetch(root: str = DEFAULT_DIR, suites=("oeis", "arc", "babi", "lm", "gsm8k"), oeis_n: int = 500, seed: int = 2026,
          babi_archive: str = None) -> dict:
    os.makedirs(root, exist_ok=True)
    done = {}
    for s in suites:
        try:
            if s == "oeis":
                done[s] = fetch_oeis(root, oeis_n, seed)
            elif s == "arc":
                done[s] = fetch_arc(root)
            elif s == "babi":
                done[s] = fetch_babi(root, archive=babi_archive)
            elif s == "lm":
                done[s] = fetch_lm(root)
            elif s == "gsm8k":
                done[s] = fetch_gsm8k(root)
        except (OSError, RuntimeError, subprocess.SubprocessError) as exc:
            done[s] = {"error": str(exc)}
    return done

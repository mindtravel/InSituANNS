#!/usr/bin/env python3
"""Format a bounded set of repository files.

This helper is intentionally file-list based. It does not format the whole
repository unless the caller explicitly passes those files.
"""

from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
from pathlib import Path

CPP_EXTS = {
    ".c", ".cc", ".cpp", ".cxx",
    ".cu", ".cuh",
    ".h", ".hh", ".hpp", ".hxx",
}
CMAKE_NAMES = {"CMakeLists.txt"}
CMAKE_EXTS = {".cmake"}
TEXT_EXTS = CPP_EXTS | CMAKE_EXTS | {
    ".py", ".sh", ".md", ".txt", ".json", ".yaml", ".yml",
}


def run_git_names(args: list[str]) -> list[Path]:
    proc = subprocess.run(
        ["git", *args],
        check=False,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    if proc.returncode != 0:
        raise SystemExit(proc.stderr.strip() or f"git {' '.join(args)} failed")
    return [Path(line) for line in proc.stdout.splitlines() if line.strip()]


def normalize_text(data: bytes) -> bytes | None:
    try:
        text = data.decode("utf-8")
    except UnicodeDecodeError:
        return None
    lines = text.splitlines()
    if not lines:
        return b""
    normalized = "\n".join(line.rstrip() for line in lines) + "\n"
    return normalized.encode("utf-8")


def is_text_candidate(path: Path) -> bool:
    return path.name in CMAKE_NAMES or path.suffix in TEXT_EXTS


def is_cpp_candidate(path: Path) -> bool:
    return path.suffix in CPP_EXTS


def is_cmake_candidate(path: Path) -> bool:
    return path.name in CMAKE_NAMES or path.suffix in CMAKE_EXTS


def clang_format(path: Path, check: bool) -> bool:
    tool = shutil.which("clang-format")
    if not tool or not is_cpp_candidate(path):
        return False
    original = path.read_bytes()
    if check:
        proc = subprocess.run([tool, str(path)], check=False, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        if proc.returncode != 0:
            raise SystemExit(proc.stderr.decode("utf-8", "replace"))
        return proc.stdout != original
    subprocess.run([tool, "-i", str(path)], check=True)
    return path.read_bytes() != original


def cmake_format(path: Path, check: bool) -> bool:
    tool = shutil.which("cmake-format")
    if not tool or not is_cmake_candidate(path):
        return False
    original = path.read_bytes()
    if check:
        proc = subprocess.run([tool, str(path)], check=False, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        if proc.returncode != 0:
            raise SystemExit(proc.stderr.decode("utf-8", "replace"))
        return proc.stdout != original
    subprocess.run([tool, "-i", str(path)], check=True)
    return path.read_bytes() != original


def normalize_file(path: Path, check: bool) -> bool:
    if not is_text_candidate(path):
        return False
    original = path.read_bytes()
    normalized = normalize_text(original)
    if normalized is None or normalized == original:
        return False
    if not check:
        path.write_bytes(normalized)
    return True


def existing_files(paths: list[Path]) -> list[Path]:
    out: list[Path] = []
    seen: set[Path] = set()
    for path in paths:
        p = Path(path)
        if p in seen or not p.is_file():
            continue
        seen.add(p)
        out.append(p)
    return out


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("files", nargs="*", type=Path, help="files to format")
    parser.add_argument("--staged", action="store_true", help="format staged files")
    parser.add_argument("--changed", action="store_true", help="format modified files versus HEAD")
    parser.add_argument("--all", action="store_true", help="format all tracked files")
    parser.add_argument("--check", action="store_true", help="report files that would change")
    args = parser.parse_args()

    paths: list[Path] = list(args.files)
    if args.all:
        paths.extend(run_git_names(["ls-files"]))
    if args.staged:
        paths.extend(run_git_names(["diff", "--cached", "--name-only", "--diff-filter=ACMR"]))
    if args.changed:
        paths.extend(run_git_names(["diff", "--name-only", "--diff-filter=ACMR"]))
    paths = existing_files(paths)

    changed: list[Path] = []
    for path in paths:
        touched = False
        touched |= clang_format(path, args.check)
        touched |= cmake_format(path, args.check)
        touched |= normalize_file(path, args.check)
        if touched:
            changed.append(path)

    if changed:
        for path in changed:
            print(path)
        return 1 if args.check else 0
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

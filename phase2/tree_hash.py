"""Hash every regular source file under a verl package tree.

Usage: tree_hash.py <root>
"""

import hashlib
import os
import sys
from pathlib import Path


def file_hash(path):
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def entries(root):
    root = Path(root).resolve()
    if not root.is_dir():
        raise ValueError(f"not a directory: {root}")
    files = []
    for directory, subdirs, names in os.walk(root, followlinks=False):
        subdirs[:] = [name for name in subdirs if name != "__pycache__"]
        for name in names:
            if name.endswith(".pyc"):
                continue
            path = Path(directory) / name
            if path.is_symlink() or not path.is_file():
                continue
            files.append((path.relative_to(root).as_posix(), path))
    for relative, path in sorted(files):
        yield relative, file_hash(path)


def tree_hash(root):
    digest = hashlib.sha256()
    count = 0
    for relative, sha in entries(root):
        digest.update(f"{sha}  {relative}\n".encode())
        count += 1
    return digest.hexdigest(), count


if __name__ == "__main__":
    if len(sys.argv) != 2:
        raise SystemExit("usage: tree_hash.py <root>")
    sha, count = tree_hash(sys.argv[1])
    print(sha, count)

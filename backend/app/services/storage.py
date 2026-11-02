"""File store for uploaded résumés.

`LocalFileStore` writes to a directory (a Docker volume shared by api and worker). The
architecture names MinIO as the file store with encryption at rest; an S3 implementation of
`FileStore` needs an S3 client library, which is pending approval (docs/parsing.md).
"""

import os
from pathlib import Path
from typing import Protocol

LOCAL_SCHEME = "local://"


class FileStore(Protocol):
    # True only for a store that encrypts files at rest. Original résumés are never served for
    # download from a store that does not (docs/architecture.md, decision A2).
    encrypted_at_rest: bool

    def save(self, key: str, data: bytes) -> str: ...
    def read(self, uri: str) -> bytes: ...
    def delete(self, uri: str) -> None: ...


class LocalFileStore:
    encrypted_at_rest = False  # plain files on a volume, mode 0600

    def __init__(self, root: str | Path) -> None:
        self.root = Path(root).resolve()

    def _path(self, uri: str) -> Path:
        if not uri.startswith(LOCAL_SCHEME):
            raise ValueError("not a local file URI")
        path = (self.root / uri.removeprefix(LOCAL_SCHEME)).resolve()
        if not path.is_relative_to(self.root):
            raise ValueError("file URI escapes the store")
        return path

    def save(self, key: str, data: bytes) -> str:
        uri = LOCAL_SCHEME + key
        path = self._path(uri)
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".part")
        # 0600: readable only by the service user.
        fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
        with os.fdopen(fd, "wb") as fh:
            fh.write(data)
        tmp.replace(path)
        return uri

    def read(self, uri: str) -> bytes:
        return self._path(uri).read_bytes()

    def delete(self, uri: str) -> None:
        self._path(uri).unlink(missing_ok=True)

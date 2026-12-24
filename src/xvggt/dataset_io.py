"""Bounded retries for individual reads from the dataset mounts."""

import errno
from functools import wraps
from pathlib import Path
import sys
import time

import numpy as np


_DELAYS = (2, 4, 8, 16, 30, 60)
_TRANSIENT_ERRORS = {errno.ENOENT, errno.ESTALE, errno.EIO, errno.ETIMEDOUT}


def retry_dataset_read(read):
    """Reopen the same path on transient filesystem errors, including during lazy reads."""
    @wraps(read)
    def wrapped(path: Path, *args, **kwargs):
        retries = 0
        while True:
            try:
                return read(path, *args, **kwargs)
            except OSError as exc:
                if exc.errno not in _TRANSIENT_ERRORS and not isinstance(exc, FileNotFoundError):
                    raise
                if retries == len(_DELAYS):
                    raise
                delay = _DELAYS[retries]
                retries += 1
                print(f"Dataset read failed for {path}: {exc}. Retry {retries}/{len(_DELAYS)} in {delay}s.",
                      file=sys.stderr, flush=True)
                time.sleep(delay)

    return wrapped


@retry_dataset_read
def read_npz(path: Path, *keys: str) -> tuple[np.ndarray, ...]:
    with np.load(path, allow_pickle=False) as archive:
        return tuple(archive[key] for key in keys)

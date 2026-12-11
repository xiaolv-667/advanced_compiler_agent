"""Compilation support shared by the Conv2d baseline and optimized kernels."""

import hashlib
from pathlib import Path


def csrc_include(name):
    path = Path(__file__).resolve().parent / name
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    return ["-include", str(path), f"-DTILEOPS_CONV2D_CSRC_SHA256={digest}"]

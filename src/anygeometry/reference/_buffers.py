"""Zero-copy buffer views for the raw Python kernel references."""
import numpy as np


def double_buffer(value, name, writable=False):
    """Match DoubleBuffer.acquire, including borrowed memoryview inputs and outputs."""
    view = memoryview(value)
    if view.itemsize != 8 or view.format not in ("d", "<d", "=d"):
        raise TypeError(f"{name} must be a float64 buffer")
    if not view.c_contiguous or (writable and view.readonly):
        raise ValueError(f"{name} must be a C-contiguous{' and writable' if writable else ''} float64 buffer")
    array = np.frombuffer(view, dtype=np.float64).reshape(view.shape)
    if not array.flags.aligned:
        raise ValueError(f"{name} must be an aligned float64 buffer")
    return array

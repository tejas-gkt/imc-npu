"""Pack feature maps into global-buffer words and back."""
import numpy as np


def pack(t, x):
    """(H, W, C) int8 -> 64-bit words including the zero border."""
    full = np.zeros((t.h + 2 * t.pad, t.w + 2 * t.pad, t.cw * 8), np.int64)
    full[t.pad:t.pad + t.h, t.pad:t.pad + t.w, :t.c] = x
    b = (full.reshape(-1, 8) & 255).astype(np.uint64)
    return (b << (np.arange(8, dtype=np.uint64) * np.uint64(8))).sum(1, dtype=np.uint64)


def unpack(t, words):
    b = np.asarray(words, np.uint64)[:, None] >> (np.arange(8, dtype=np.uint64) * np.uint64(8)) & np.uint64(255)
    full = b.astype(np.uint8).astype(np.int8).reshape(t.h + 2 * t.pad, t.w + 2 * t.pad, -1).astype(np.int64)
    return full[t.pad:t.pad + t.h, t.pad:t.pad + t.w, :t.c]

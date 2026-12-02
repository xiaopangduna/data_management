"""SHA-256 and DCT pHash used by dataset import and content matching."""

from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.fftpack import dct

PHASH_ALGORITHM = "phash-dct-64-v1"
SHA256_CHUNK_SIZE = 1024 * 1024


def compute_sha256_hex(file_path: Path) -> str:
    """Hash file bytes with SHA-256.

    Args:
        file_path: Path to the image file.

    Returns:
        Lowercase hex digest.
    """
    digest = hashlib.sha256()
    with file_path.open("rb") as handle:
        while True:
            chunk = handle.read(SHA256_CHUNK_SIZE)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def phash_hex_from_image(image: Image.Image) -> str:
    """Return a 64-bit DCT pHash for an already opened image.

    Grayscale -> 32x32 Lanczos -> unnormalized 2D DCT-II -> top-left
    8x8 coefficients (including DC) -> threshold at their median.
    Bits are packed in row-major order into 16 lowercase hex characters.
    """
    gray = image.convert("L").resize((32, 32), Image.Resampling.LANCZOS)
    pixels = np.asarray(gray, dtype=float)
    low_frequency = dct(dct(pixels, axis=0), axis=1)[:8, :8]
    bits = low_frequency > np.median(low_frequency)
    value = 0
    for bit in bits.flat:
        value = (value << 1) | int(bit)
    return f"{value:016x}"


def compute_phash_hex(file_path: Path) -> str:
    """Return a 64-bit DCT pHash, matching ImageHash's default phash."""
    with Image.open(file_path) as image:
        return phash_hex_from_image(image)

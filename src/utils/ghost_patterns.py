import numpy as np

def get_hadamard_matrix(img_pixels, bucket_size):
    """First ``bucket_size`` rows of the natural-order (Sylvester) Hadamard matrix.

    Args:
        img_pixels (int): number of image pixels (width * height), a power of two.
        bucket_size (int): number of measurements.

    Returns:
        numpy.ndarray: float32 array of shape ``(bucket_size, img_pixels)``.

    Raises:
        ValueError: if ``img_pixels`` is not a power of two; cutting columns off a larger Hadamard
            matrix would give non-orthogonal rows.
    """
    if not isinstance(img_pixels, (int, np.integer)) or img_pixels <= 0:
        raise ValueError(f"img_pixels must be a positive integer, got {img_pixels!r}")
    if not isinstance(bucket_size, (int, np.integer)) or not 1 <= bucket_size <= img_pixels:
        raise ValueError(
            f"bucket_size must satisfy 1 <= bucket_size <= img_pixels; got "
            f"bucket_size={bucket_size!r}, img_pixels={img_pixels!r}"
        )

    # the Sylvester construction needs a power of two
    n = 2 ** int(np.ceil(np.log2(img_pixels)))
    if n != img_pixels:
        raise ValueError(
            f"img_pixels={img_pixels} is not a power of two. Column-truncating a "
            f"{n}x{n} Hadamard matrix to {img_pixels} columns returns NON-orthogonal "
            f"rows (Phi @ Phi.T != N*I), an invalid single-pixel measurement operator. "
            f"Use a pixel count that is a power of two (e.g. 128*128 = 16384)."
        )

    # Sylvester entries are (-1)^popcount(row & column). Only the requested rows are built; the full
    # matrix would take 1 GiB at N=16384.
    columns = np.arange(img_pixels, dtype=np.uint32)
    patterns = np.empty((bucket_size, img_pixels), dtype=np.float32)
    for row in range(bucket_size):
        masked = np.bitwise_and(columns, np.uint32(row))
        masked ^= masked >> np.uint32(16)
        masked ^= masked >> np.uint32(8)
        masked ^= masked >> np.uint32(4)
        parity = (np.right_shift(np.uint32(0x6996), masked & np.uint32(0xF)) & 1)
        patterns[row] = 1.0 - 2.0 * parity.astype(np.float32)
    return patterns

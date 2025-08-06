import numpy as np
from typing import Tuple, List

def create_patches(image: np.ndarray, 
                   patch_size: Tuple[int, int], 
                   stride: Tuple[int, int] = None, 
                   return_positions: bool = True) -> Tuple[np.ndarray, List[Tuple[int, int]]]:
    """
    Splits a 2D or 3D image into patches.

    Args:
        image: Input image of shape (H, W) or (H, W, C)
        patch_size: (patch_height, patch_width)
        stride: (stride_y, stride_x), defaults to patch_size (non-overlapping)
        return_positions: Whether to return (row, col) positions of each patch

    Returns:
        patches: NumPy array of shape (N, ph, pw[, C])
        positions: List of (i, j) top-left corner indices for each patch
    """
    if image.ndim not in (2, 3):
        raise ValueError("Image must be 2D (H, W) or 3D (H, W, C)")

    H, W = image.shape[:2]
    ph, pw = patch_size
    sy, sx = stride if stride is not None else patch_size

    patches = []
    positions = []

    for i in range(0, H - ph + 1, sy):
        for j in range(0, W - pw + 1, sx):
            patch = image[i:i+ph, j:j+pw] if image.ndim == 2 else image[i:i+ph, j:j+pw, :]
            patches.append(patch)
            if return_positions:
                positions.append((i, j))

    patches = np.stack(patches)

    return (patches, positions) if return_positions else (patches,)

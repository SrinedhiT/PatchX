import numpy as np
import torch
from .patch import Patch
from .utils import calc_min_padding
from typing import Tuple, Union, Optional, List, Any
import warnings

#To compute patches from image
class PatchCompute:
    def __init__(self,
                 patch_len: Tuple[int, int],
                 stride: Tuple[int, int] = None,
                 return_position: bool = True,
                 auto_padding: bool = True):
        
        self.patch_len = patch_len
        self.stride = stride or patch_len
        self.return_position = return_position
        self.auto_padding = auto_padding

    def create_patches(self, img: Union[np.ndarray, torch.Tensor]) -> Tuple[Union[np.ndarray, torch.Tensor], Optional[np.ndarray]]:
        if isinstance(img, np.ndarray):
            return self.create_patches_np(img)
        elif isinstance(img, torch.Tensor):
            return self.create_patches_torch(img)
        else:
            raise TypeError('Wrong input type: Input must either be numpy array or pytorch tensor.')
    
    #numpy ver:
    def create_patches_np(self, img: np.ndarray) -> Tuple[np.ndarray, List[Tuple[int, int]]]:
        """Splits a 2D or 3D image into patches.
        Args:
        image: Input is an image of shape (H, W) or (H, W, C)
        patch_len: required patch lens (patch_height, patch_width)
        stride: (stride_y, stride_x), default to patch_len (for no overlap)
        return_positions: To return/not return (row, col) positions of each patch
        auto_padding: To add/not add automatic padding in case of issues with lengths/sizes
        
        Returns:
        patches: NumPy array of shape (N, ph, pw[, C])
        positions: Numpy array of (i, j) top-left corner indices for each patch
        """
        if img.ndim not in (2, 3):
            raise ValueError("Image must be 2D (H, W) or 3D (H, W, C)")
            
        H, W = img.shape[:2]
        ph, pw = self.patch_len
        sy, sx = self.stride if self.stride is not None else self.patch_len
            
        pad_h, pad_w = calc_min_padding((H, W), self.patch_len, (sy, sx))
        if pad_h > 0 or pad_w > 0:
            if not self.auto_padding:
                raise ValueError(
                    f"Image shape {H}x{W} not compatible with patch_len {self.patch_len} and stride {(sy, sx)}. "
                    f"Set auto_padding=True to enable automatic padding."
                    )
            else:
                warnings.warn(f"Auto-padding image by (bottom: {pad_h}, right: {pad_w})")
                img = np.pad(img, ((0, pad_h), (0, pad_w)) + ((0, 0),) if img.ndim == 3 else ((0, pad_h), (0, pad_w)),
                             mode="constant",
                             constant_values=0,
                             )
                H, W = img.shape[:2]
            
        patches = []
        positions = []

        for i in range(0, H - ph + 1, sy):
            for j in range(0, W - pw + 1, sx):
                patch = img[i:i+ph, j:j+pw] if img.ndim == 2 else img[i:i+ph, j:j+pw, :]
                patches.append(patch)
                if self.return_position:
                    positions.append((i, j))
        patches = np.stack(patches)
        positions = np.array(positions, dtype=np.int32) if self.return_position else None
        return (patches, positions) if self.return_position else (patches,)
    
    #Function to get the patches as objects
    def create_patches_as_objects(
        self, img: Union[np.ndarray, torch.Tensor]
    ) -> List[Patch]:
        patches, positions = self.create_patches(img)
        if positions is None:
            raise ValueError("return_position must be True to use this method")

        return [
            Patch(data=patches[i], position=tuple(positions[i]), index=i)
            for i in range(len(patches))
        ]

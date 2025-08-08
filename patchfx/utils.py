import numpy as np
from typing import Tuple

def calc_min_padding(img_shape: Tuple[int, int], 
                     patch_len: Tuple[int, int], 
                     stride: Tuple[int, int]) -> Tuple[int, int]:
    "Computes the minimum amount of padding required(for image to be able to be divided into patches with no leftover parts)."
    """
    Args:
        img_shape: (height, width) of the input image
        patch_len: (patch_height, patch_width)
        stride: (vertical_stride, horizontal_stride)

    Returns:
        (pading_h, padding_w): amount to pad bottom and right sides
    """
    img_height, img_width = img_shape
    patch_height, patch_width = patch_len
    stride_h, stride_w = stride

    assert all(x > 0 for x in (img_height, img_width, patch_height, patch_width, stride_h, stride_w)), "All dimensions must be positive"

    padding_h = (stride_h - (img_height - patch_height) % stride_h) % stride_h
    padding_w = (stride_w - (img_width - patch_width) % stride_w) % stride_w

    return padding_h, padding_w
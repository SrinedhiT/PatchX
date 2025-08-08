import numpy as np
import sys
import os
import pytest
#import sys
from patchfx import PatchCompute, Patch

def test_patchify_basic():
    img = np.zeros((32,32))
    pc = PatchCompute(patch_len=(16, 16), stride=(16, 16), return_position=True)
    patches, positions = pc.create_patches(img)
    assert patches.shape == (4, 16, 16)
    assert positions.shape == (4, 2)
    expected_positions = [(0, 0), (0, 16), (16, 0), (16, 16)]
    assert [tuple(p) for p in positions.tolist()] == expected_positions

def test_numpy_auto_padding():
    img = np.zeros((30, 30))
    pc = PatchCompute(patch_len=(16, 16), stride=(16, 16), auto_padding=True, return_position=True)
    patches, positions = pc.create_patches(img)

    assert patches.shape == (4, 16, 16)  # Padded to (32, 32)
    assert positions.shape == (4, 2)

def test_numpy_error_without_padding():
    img = np.zeros((30, 30))
    pc = PatchCompute(patch_len=(16, 16), stride=(16, 16), auto_padding=False)

    with pytest.raises(ValueError):
        pc.create_patches(img)

def test_patch_objects():
    img = np.zeros((32, 32))
    pc = PatchCompute(patch_len=(16, 16), return_position=True)
    patch_objs = pc.create_patches_as_objects(img)

    assert isinstance(patch_objs[0], Patch)
    assert patch_objs[0].data.shape == (16, 16)
    assert patch_objs[0].position == (0, 0)
    assert patch_objs[0].index == 0
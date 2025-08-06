import numpy as np
import sys
import os
#import sys
#print("\n[DEBUG] sys.path =", sys.path)
#sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from patchfx.core import create_patches
#from core import create_patches


def test_patchify_basic():
    img = np.zeros((32, 32))
    patches, positions = create_patches(img, patch_size=(16, 16))
    assert patches.shape == (4, 16, 16)
    assert positions == [(0, 0), (0, 16), (16, 0), (16, 16)]

def test_patchify_with_channels():
    img = np.zeros((32, 32, 3))
    patches, positions = create_patches(img, patch_size=(16, 16))
    assert patches.shape == (4, 16, 16, 3)


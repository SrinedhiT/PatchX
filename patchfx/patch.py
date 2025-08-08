from dataclasses import dataclass
from typing import Tuple, Union
import numpy as np
import torch


#Patch class
@dataclass
class Patch:
    data: Union[np.ndarray, torch.Tensor]
    position: Tuple[int, int]
    index: int = -1

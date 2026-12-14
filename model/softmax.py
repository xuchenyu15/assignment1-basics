from torch import Tensor
import torch
import math
from jaxtyping import Float

class Softmax:
    def __init__(self):
        return 

    def softmax(self, x: Float[Tensor, " ..."], dimension: int):
        max_values, _ = x.max(dim = dimension, keepdim = True)
        normed = x - max_values
        normed_exp = torch.exp(normed)
        normed_exp_sum = normed_exp.sum(dim = dimension, keepdim = True)
        softmax = normed_exp / normed_exp_sum
        return softmax

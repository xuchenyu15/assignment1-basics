from torch import Tensor
import torch
import math
from jaxtyping import Float

class MathRunner:
    @staticmethod
    def softmax(x: Float[Tensor, " ..."], dimension: int):
        max_values, _ = x.max(dim = dimension, keepdim = True)
        normed = x - max_values
        normed_exp = torch.exp(normed)
        normed_exp_sum = normed_exp.sum(dim = dimension, keepdim = True)
        softmax = normed_exp / normed_exp_sum
        return softmax

    @staticmethod
    def scaledDocProductAttention(
        self, 
        keys: Float[Tensor, "batch_size ... seq_len d_k"],
        queries: Float[Tensor, "batch_size ... seq_len d_k"],
        values: Float[Tensor, "batch_size ... seq_len d_v"]
    ):
        return 

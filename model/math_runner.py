from torch import Tensor
import torch
import math
from jaxtyping import Float, Bool
from einops import rearrange, einsum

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
        queries: Float[Tensor, "batch_size ... queries d_k"],
        keys: Float[Tensor, "batch_size ... keys d_k"],
        values: Float[Tensor, "batch_size ... keys d_v"], 
        mask: Bool[Tensor, "queries keys"] | None = None
    ):
        d_k = keys.shape[-1]
        pre_softmax = einsum(queries, keys, "batch_size ... queries d_k, batch_size ... keys d_k -> batch_size ... queries keys") / math.sqrt(d_k)
        if mask is not None and mask.numel() > 0:
            pre_softmax = pre_softmax.masked_fill(~mask, float("-inf"))
        activation = MathRunner.softmax(pre_softmax, -1)
        attention = einsum(activation, values, "batch_size ... queries keys, batch_size ... keys d_v -> batch_size ... queries d_v")
        return attention
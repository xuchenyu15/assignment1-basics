import torch.nn as nn
import torch.nn.functional as F
import torch
import math
from jaxtyping import Bool, Float, Int
from torch import Tensor
from einops import rearrange, einsum
from .linear_module import LinearModule as LM

class RotaryPositionalEmbedding(nn.Module): 
    def __init__(
        self, 
        theta: float, 
        d_k: int, 
        max_seq_len: int, 
        device = None
    ):
        self.validate(d_k, theta, max_seq_len)
        super().__init__()
        self.theta = theta
        self.d_k = d_k
        self.max_seq_len = max_seq_len
        self.device = device
        self.register_buffer(
            "rotations", 
            self.init_rotations(),
            persistent = False
        )
        return

    def validate(self, d_k, theta, max_seq_len):
        if d_k <= 0 or d_k %2 != 0:
            raise ValueError
        if theta <= 0:
            raise ValueError
        if max_seq_len <= 0:
            raise ValueError
        return

    def init_rotations(self):
        d = self.d_k
        rotations = []
        for i in range(0, self.max_seq_len):
            rotation = torch.zeros((d, d), device = self.device)
            for k in range(1, d//2 + 1):
                left_up = 2 * (k - 1)
                angle = i / (self.theta ** (left_up / self.d_k))
                rotation[left_up][left_up] = math.cos(angle)
                rotation[left_up][left_up + 1] = - math.sin(angle)
                rotation[left_up + 1][left_up] = math.sin(angle)
                rotation[left_up + 1][left_up + 1] = math.cos(angle)
            rotations.append(rotation)
        return torch.stack(rotations)
    
    def forward(
        self, 
        x: Float[Tensor, " ... sequence_length d_k"], 
        token_positions: Int[Tensor, " ... sequence_length"]
    ) -> torch.Tensor:
        # type check 
        if self.rotations.device != x.device or self.rotations.dtype != x.dtype:
            raise ValueError("Rotations and input must have matching device and dtype")
        if token_positions.device != x.device:
            raise ValueError("Positions and input must be on the same device")
        if token_positions.dtype != torch.long:
            raise ValueError("Positions must have dtype torch.int64")
        if token_positions.numel() > 0:
            if token_positions.min().item() < 0:
                raise ValueError("Token positions must be nonnegative")
            if token_positions.max().item() >= self.max_seq_len:
                raise ValueError("Token position exceeds max_seq_len")
        if x.shape[-1] != self.d_k:
            raise ValueError("x must have last dimension of d_k")
        """
        x:                   (batch, sequence, d_k)
        token_positions:     (batch, sequence)
        self.rotations:      (max_sequence_length, d_k, d_k)
        selected rotations:  (batch, sequence, d_k, d_k)
        output:              (batch, sequence, d_k)
        """
        """
        In q'i = Ri qi:
        qi is treated as a column vector of dimension (d_in, 1), 
        so Ri has to be of dimension (d_out, d_in),
        and it results in: (d_out, d_in) x (d_in, 1) -> (d_out, 1)
        """
        selected_rotations = self.rotations[token_positions]
        output = einsum(selected_rotations, x, "... d_out d_in, ... d_in -> ... d_out")
        return output
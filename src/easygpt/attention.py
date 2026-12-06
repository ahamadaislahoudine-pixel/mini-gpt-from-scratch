"""Causal multi-head self-attention, with rotary position embeddings (RoPE).

Docs: docs/part1/attention.md (causal_mask, scaled_dot_product_attention,
MultiHeadSelfAttention) and docs/part1/rope.md (RotaryPositionalEmbedding).
"""

import math

import torch
from torch import Tensor, nn

from easygpt.functional import softmax
from easygpt.layers import Linear


def causal_mask(seq_len: int, device=None) -> Tensor:
    """Boolean mask of shape ``(seq_len, seq_len)``.

    Entry ``(i, j)`` is ``True`` when query ``i`` may attend to key ``j``,
    that is when ``j <= i``.
    """
    # Matrice triangulaire inférieure : la requête i voit les clés j <= i (pas le futur)
    return torch.tril(torch.ones(seq_len, seq_len, dtype=torch.bool, device=device))


def scaled_dot_product_attention(
    q: Tensor, k: Tensor, v: Tensor, mask: Tensor | None = None
) -> Tensor:
    """``softmax(q k^T / sqrt(d_k)) v`` with an optional boolean mask.

    Args:
        q: queries, shape ``(..., n_queries, d_k)``.
        k: keys, shape ``(..., n_keys, d_k)``.
        v: values, shape ``(..., n_keys, d_v)``.
        mask: optional boolean tensor broadcastable to
            ``(..., n_queries, n_keys)``. ``True`` means "may attend",
            ``False`` means the attention probability must be exactly 0.

    Returns:
        Tensor of shape ``(..., n_queries, d_v)``.
    """
    d_k = q.shape[-1]
    # Scores de similarité requête/clé, divisés par sqrt(d_k) pour garder une variance ~1
    scores = q @ k.transpose(-2, -1) / math.sqrt(d_k)
    if mask is not None:
        # Positions interdites : score -inf, donc probabilité exactement 0 après softmax
        scores = scores.masked_fill(~mask, float("-inf"))
    weights = softmax(scores, dim=-1)
    # Chaque requête reçoit une moyenne pondérée des valeurs
    return weights @ v


class RotaryPositionalEmbedding(nn.Module):
    """Rotary position embedding (RoPE).

    The pair of coordinates ``(x[2k], x[2k+1])`` of a vector at position ``i``
    is rotated by the angle ``i * theta^(-2k / d_k)``, for ``k = 0..d_k/2-1``.
    This layer has no learnable parameter: ``cos`` and ``sin`` tables of shape
    ``(max_seq_len, d_k // 2)`` are precomputed and stored as (non-persistent)
    buffers named ``self.cos`` and ``self.sin``.
    """

    def __init__(self, theta: float, d_k: int, max_seq_len: int, device=None):
        super().__init__()
        if d_k % 2 != 0:
            raise ValueError(f"RoPE needs an even dimension, got d_k={d_k}")
        self.theta = theta
        self.d_k = d_k
        self.max_seq_len = max_seq_len
        # Fréquences theta^(-2k/d_k) pour k = 0..d_k/2-1
        inv_freq = theta ** (-torch.arange(0, d_k, 2, dtype=torch.float32, device=device) / d_k)
        positions = torch.arange(max_seq_len, dtype=torch.float32, device=device)
        angles = positions[:, None] * inv_freq[None, :]          # (max_seq_len, d_k/2)
        # Tables précalculées, non sauvegardées dans les checkpoints (persistent=False)
        self.register_buffer("cos", torch.cos(angles), persistent=False)
        self.register_buffer("sin", torch.sin(angles), persistent=False)

    def forward(self, x: Tensor, token_positions: Tensor | None = None) -> Tensor:
        """Rotate ``x`` of shape ``(..., seq_len, d_k)``.

        Args:
            x: input tensor; any number of leading batch dimensions.
            token_positions: integer positions of shape ``(seq_len,)`` (or any
                shape broadcastable to ``x.shape[:-1]``). Defaults to
                ``0, 1, ..., seq_len - 1``.

        Returns:
            Tensor with the same shape as ``x``.
        """
        if token_positions is None:
            token_positions = torch.arange(x.shape[-2], device=x.device)
        cos = self.cos[token_positions]                          # (..., seq_len, d_k/2)
        sin = self.sin[token_positions]
        x_pair = x[..., 0::2]                                     # coordonnées 2k
        x_impair = x[..., 1::2]                                   # coordonnées 2k+1
        # Rotation de chaque couple (x_2k, x_2k+1) d'un angle qui dépend de la position
        rot_pair = x_pair * cos - x_impair * sin
        rot_impair = x_pair * sin + x_impair * cos
        # On ré-entrelace les deux moitiés : (r0, r1, r2, r3, ...)
        return torch.stack((rot_pair, rot_impair), dim=-1).flatten(-2).to(x.dtype)


class MultiHeadSelfAttention(nn.Module):
    """Causal multi-head self-attention.

    Sub-modules (names matter for loading weights), all
    ``Linear(d_model, d_model)``: ``self.q_proj``, ``self.k_proj``,
    ``self.v_proj`` and ``self.output_proj``.

    Each head has dimension ``d_head = d_model // num_heads``. If ``rope`` is
    given, it is applied to queries and keys (not values) of every head.
    """

    def __init__(
        self,
        d_model: int,
        num_heads: int,
        rope: RotaryPositionalEmbedding | None = None,
        device=None,
        dtype=None,
    ):
        super().__init__()
        if d_model % num_heads != 0:
            raise ValueError("d_model must be divisible by num_heads")
        self.d_model = d_model
        self.num_heads = num_heads
        self.d_head = d_model // num_heads
        self.rope = rope
        self.q_proj = Linear(d_model, d_model, device=device, dtype=dtype)
        self.k_proj = Linear(d_model, d_model, device=device, dtype=dtype)
        self.v_proj = Linear(d_model, d_model, device=device, dtype=dtype)
        self.output_proj = Linear(d_model, d_model, device=device, dtype=dtype)

    def forward(self, x: Tensor, token_positions: Tensor | None = None) -> Tensor:
        """Map ``(batch, seq_len, d_model)`` to ``(batch, seq_len, d_model)``."""
        *batch, seq_len, _ = x.shape

        def separer_tetes(t):
            # (..., T, d_model) -> (..., num_heads, T, d_head)
            return t.view(*batch, seq_len, self.num_heads, self.d_head).transpose(-3, -2)

        q = separer_tetes(self.q_proj(x))
        k = separer_tetes(self.k_proj(x))
        v = separer_tetes(self.v_proj(x))
        if self.rope is not None:
            # RoPE s'applique aux requêtes et aux clés de chaque tête (pas aux valeurs)
            q = self.rope(q, token_positions)
            k = self.rope(k, token_positions)
        mask = causal_mask(seq_len, device=x.device)
        out = scaled_dot_product_attention(q, k, v, mask)        # (..., H, T, d_head)
        # On recolle les têtes : (..., H, T, d_head) -> (..., T, d_model)
        out = out.transpose(-3, -2).contiguous().view(*batch, seq_len, self.d_model)
        return self.output_proj(out)

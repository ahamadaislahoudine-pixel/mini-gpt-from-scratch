"""Stateless building blocks: softmax, cross-entropy and SiLU.

Docs: docs/part1/bigram.md (softmax, cross_entropy) and
docs/part1/transformer.md (silu).
"""

import torch
from torch import Tensor


def softmax(x: Tensor, dim: int = -1) -> Tensor:
    """Numerically stable softmax along dimension ``dim``.

    Args:
        x: tensor of any shape.
        dim: the dimension along which the output sums to one.

    Returns:
        A tensor with the same shape as ``x``, non-negative, whose slices along
        ``dim`` sum to 1.
    """
    # Stabilité numérique : on soustrait le maximum avant l'exponentielle
    # (ça ne change pas le résultat car softmax(x - c) = softmax(x)).
    x_max = x.max(dim=dim, keepdim=True).values
    exp_x = torch.exp(x - x_max)
    return exp_x / exp_x.sum(dim=dim, keepdim=True)


def cross_entropy(logits: Tensor, targets: Tensor) -> Tensor:
    """Average cross-entropy between ``logits`` and integer ``targets``.

    Args:
        logits: tensor of shape ``(..., vocab_size)`` of unnormalized scores.
        targets: integer tensor of shape ``(...)`` with values in
            ``[0, vocab_size)``.

    Returns:
        A scalar tensor: the mean over all leading positions of
        ``-log softmax(logits)[target]``.
    """
    # -log softmax(logits)[cible] = logsumexp(logits) - logits[cible]
    # logsumexp calculé de façon stable : m + log(sum(exp(logits - m)))
    m = logits.max(dim=-1, keepdim=True).values
    log_sum_exp = m.squeeze(-1) + torch.log(torch.exp(logits - m).sum(dim=-1))
    # Logit de la bonne classe pour chaque position
    logit_cible = logits.gather(-1, targets.unsqueeze(-1)).squeeze(-1)
    # Moyenne sur toutes les positions (batch et séquence)
    return (log_sum_exp - logit_cible).mean()


def silu(x: Tensor) -> Tensor:
    """SiLU (a.k.a. Swish) activation ``x * sigmoid(x)``, elementwise."""
    # SiLU(x) = x * sigmoïde(x)
    return x * torch.sigmoid(x)

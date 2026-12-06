"""Decoding: temperature, top-p (nucleus) sampling and autoregressive generation.

Docs: docs/part1/sampling.md
"""

import torch
from torch import Tensor, nn

from easygpt.functional import softmax


def top_p_filter(probs: Tensor, top_p: float) -> Tensor:
    """Keep the smallest set of most likely tokens whose total mass is ``>= top_p``.

    Args:
        probs: probabilities of shape ``(..., vocab_size)`` (rows sum to 1).
        top_p: threshold in ``(0, 1]``.

    Returns:
        A tensor with the same shape as ``probs`` where the probabilities
        outside the "nucleus" are set to 0 and the remaining ones are
        renormalized to sum to 1. The most likely token is always kept.
    """
    # On trie les probabilités par ordre décroissant
    probs_triees, indices = torch.sort(probs, dim=-1, descending=True)
    cumul = torch.cumsum(probs_triees, dim=-1)
    # On garde un token si la masse des tokens PLUS probables que lui est < top_p :
    # c'est le plus petit ensemble de masse >= top_p (et le premier est toujours gardé)
    garder = (cumul - probs_triees) < top_p
    garder[..., 0] = True
    probs_triees = probs_triees * garder
    # On remet chaque probabilité à sa place d'origine puis on renormalise
    filtrees = torch.zeros_like(probs).scatter(-1, indices, probs_triees)
    return filtrees / filtrees.sum(dim=-1, keepdim=True)


def sample_next_token(
    logits: Tensor,
    temperature: float = 1.0,
    top_p: float = 1.0,
    generator: torch.Generator | None = None,
) -> Tensor:
    """Sample one token id per row of ``logits``.

    Args:
        logits: shape ``(batch, vocab_size)``.
        temperature: ``0`` means greedy decoding (argmax); otherwise logits are
            divided by ``temperature`` before the softmax.
        top_p: nucleus threshold; ``1.0`` disables the filter.
        generator: optional ``torch.Generator`` for reproducibility.

    Returns:
        A ``torch.long`` tensor of shape ``(batch,)``.
    """
    if temperature == 0:
        # Décodage glouton : toujours le token le plus probable
        return logits.argmax(dim=-1)
    # Température < 1 : distribution plus piquée ; > 1 : plus plate
    probs = softmax(logits / temperature, dim=-1)
    if top_p < 1.0:
        probs = top_p_filter(probs, top_p)
    return torch.multinomial(probs, num_samples=1, generator=generator).squeeze(-1)


@torch.no_grad()
def generate(
    model: nn.Module,
    prompt_ids: list[int],
    max_new_tokens: int,
    context_length: int,
    temperature: float = 1.0,
    top_p: float = 1.0,
    eos_id: int | None = None,
    generator: torch.Generator | None = None,
) -> list[int]:
    """Autoregressively extend ``prompt_ids`` with at most ``max_new_tokens`` tokens.

    At each step the model only sees the last ``context_length`` tokens, the
    next token is drawn with :func:`sample_next_token` from the logits of the
    *last* position and appended to the sequence. Generation stops early if
    ``eos_id`` is produced (it is included in the output).

    Returns:
        The list of *new* token ids (the prompt is not included).
    """
    device = next(model.parameters()).device
    ids = list(prompt_ids)
    nouveaux = []
    for _ in range(max_new_tokens):
        # Le modèle ne voit que les context_length derniers tokens
        contexte = torch.tensor(ids[-context_length:], dtype=torch.long, device=device)[None, :]
        logits = model(contexte)[:, -1, :]          # logits de la DERNIÈRE position
        suivant = sample_next_token(logits, temperature, top_p, generator).item()
        ids.append(suivant)
        nouveaux.append(suivant)
        if eos_id is not None and suivant == eos_id:
            break
    return nouveaux

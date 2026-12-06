"""Character-level tokenizer and random batches of training sequences.

Docs: docs/part1/data.md
"""

import numpy as np
import torch
from torch import Tensor


class CharTokenizer:
    """Map each distinct character of a text to an integer id.

    The vocabulary is the *sorted* list of distinct characters of the text
    given to the constructor: ``self.chars[i]`` is the character with id ``i``.
    """

    def __init__(self, text: str):
        # Vocabulaire = caractères distincts du texte, triés (l'ordre est donc reproductible)
        self.chars = sorted(set(text))
        # Tables de correspondance caractère -> id et id -> caractère
        self.stoi = {c: i for i, c in enumerate(self.chars)}
        self.itos = {i: c for i, c in enumerate(self.chars)}

    @property
    def vocab_size(self) -> int:
        return len(self.chars)

    def encode(self, text: str) -> list[int]:
        """Return the list of ids of the characters of ``text``."""
        # Un caractère = un token : on remplace chaque caractère par son id
        return [self.stoi[c] for c in text]

    def decode(self, ids: list[int]) -> str:
        """Inverse of :meth:`encode`."""
        # Opération inverse : on recolle les caractères correspondant aux ids
        return "".join(self.itos[i] for i in ids)

    # -- serialization (given) ----------------------------------------------
    def to_dict(self) -> dict:
        return {"type": "char", "chars": "".join(self.chars)}

    @classmethod
    def from_dict(cls, d: dict) -> "CharTokenizer":
        return cls(d["chars"])


def get_batch(
    data: np.ndarray,
    batch_size: int,
    context_length: int,
    device: str | torch.device = "cpu",
    generator: torch.Generator | None = None,
) -> tuple[Tensor, Tensor]:
    """Sample ``batch_size`` random windows of the token sequence ``data``.

    Args:
        data: 1D integer array of token ids (possibly a ``np.memmap``).
        batch_size: number of sequences ``B``.
        context_length: length ``T`` of each sequence.
        device: device of the returned tensors.
        generator: optional ``torch.Generator`` used to draw the start
            positions (for reproducibility).

    Returns:
        ``(x, y)``, two ``torch.long`` tensors of shape ``(B, T)`` such that
        ``x[b] = data[s : s + T]`` and ``y[b] = data[s + 1 : s + T + 1]`` for a
        start position ``s`` drawn uniformly among all valid positions.
    """
    # Une fenêtre commençant en s utilise data[s : s + T + 1] (entrée + cible
    # décalée d'un cran), donc s doit vérifier s + T + 1 <= len(data).
    n_starts = len(data) - context_length
    starts = torch.randint(0, n_starts, (batch_size,), generator=generator)
    # x = les T tokens de la fenêtre, y = les mêmes décalés d'une position :
    # à chaque position, le modèle doit prédire le token suivant.
    x = torch.stack([torch.from_numpy(data[s : s + context_length].astype(np.int64)) for s in starts.tolist()])
    y = torch.stack([torch.from_numpy(data[s + 1 : s + 1 + context_length].astype(np.int64)) for s in starts.tolist()])
    return x.to(device), y.to(device)

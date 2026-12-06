"""Trace la courbe d'apprentissage à partir du journal d'entraînement.

Utilisation :
    uv run easygpt train --preset shakespeare | tee runs/shakespeare.log
    uv run python scripts/courbe_apprentissage.py runs/shakespeare.log figures/shakespeare.png
"""

import re
import sys
from pathlib import Path

import matplotlib.pyplot as plt

journal, sortie = Path(sys.argv[1]), Path(sys.argv[2])
texte = journal.read_text(encoding="utf-8")

# Lignes "step N | train loss X" et "step N | val loss X" écrites par easygpt train
train = [(int(s), float(l)) for s, l in re.findall(r"step\s+(\d+) \| train loss ([\d.]+)", texte)]
val = [(int(s), float(l)) for s, l in re.findall(r"step\s+(\d+) \| val loss ([\d.]+)", texte)]

plt.figure(figsize=(7, 4))
plt.plot(*zip(*train), label="perte d'entraînement", alpha=0.7)
plt.plot(*zip(*val), "o-", label="perte de validation")
plt.xlabel("Itération")
plt.ylabel("Entropie croisée")
plt.title(f"Courbe d'apprentissage ({journal.stem})")
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()
sortie.parent.mkdir(parents=True, exist_ok=True)
plt.savefig(sortie, dpi=120)
print(f"Figure enregistrée dans {sortie}")

# Un petit GPT codé de zéro en PyTorch 🤖

J'ai codé moi-même, pièce par pièce, un **modèle de langage moderne de type Llama** : tokenizer, attention, Transformer, optimiseur, boucle d'entraînement et génération de texte. Je n'ai utilisé **aucune couche toute faite** de PyTorch : ni `nn.Linear`, ni `nn.functional`, ni `torch.optim.AdamW`.

Le projet suit le cours **[easygpt](https://svaiter.github.io/easygpt/)** de Samuel Vaiter (inspiré de Stanford CS336 et de nanoGPT). Le cours fournit les signatures des fonctions et les tests ; **toutes les implémentations sont les miennes**, et les **160 tests passent**.

![Courbe d'apprentissage TinyStories](figures/tinystories.png)

## 🧠 Ce que j'ai implémenté

| Étape | Composants | Fichier |
|---|---|---|
| Tokenisation par caractères | `CharTokenizer`, `get_batch` | `data.py` |
| Modèle bigramme | `softmax`, `cross_entropy` (stables numériquement), `Linear`, `Embedding`, `BigramLM` | `functional.py`, `layers.py`, `model.py` |
| Auto-attention | masque causal, attention à produit scalaire, attention multi-têtes | `attention.py` |
| Positions | **RoPE** (rotary position embeddings) | `attention.py` |
| Transformer | `silu`, **RMSNorm**, **SwiGLU**, bloc pré-normalisé, modèle complet | `layers.py`, `model.py` |
| Optimisation | **AdamW**, taux d'apprentissage avec échauffement + cosinus, écrêtage du gradient | `optim.py` |
| Entraînement | checkpoints, évaluation, boucle d'entraînement | `train.py` |
| Génération | température, **top-p** (nucleus sampling), génération autorégressive | `generate.py` |
| Tokenizer BPE | entraînement **byte-level BPE** (version naïve et version rapide), encodage / décodage | `bpe.py` |

**Architecture** : décodeur Transformer comme Llama, Qwen ou Mistral (RMSNorm en pré-normalisation, RoPE, SwiGLU, pas de biais), entraîné avec AdamW.

## ✅ Résultats

### Partie I : Shakespeare, un token par caractère
- Modèle de **870 000 paramètres** (4 couches, 4 têtes, d_model = 128), entraîné sur 1 Mo de textes de Shakespeare.
- **2 000 itérations en quelques minutes sur un CPU** de portable.
- Perte de validation : **4,77 → 1,49** (perplexité 4,45 caractères, contre 65 pour un tirage au hasard).

Texte généré à partir de « ROMEO: » :
```
ROMEO:
The more is wisely dead to expect,
And get the recompense of the enemy.

KING HENRY VI:
How now, that's your ways and come are forth
And fair sorrow with the city is here.

PETRUCHIO:
Why, I cannot speak thee, in my knees, nor say,
I see the flesh will be confess in such body.
```
Le modèle a appris l'orthographe, la mise en forme d'une pièce (noms des personnages, vers) et un vocabulaire shakespearien, uniquement à partir de caractères.

### Partie II : TinyStories, avec mon propre tokenizer BPE
- **Tokenizer BPE byte-level** de 2 048 tokens, entraîné en **1,8 seconde** sur 10 millions de caractères grâce à ma version rapide de l'algorithme (mise à jour incrémentale des paires). Il compresse le texte à **3,69 octets par token**.
- Corpus encodé : **10,8 millions de tokens** pour l'entraînement et **1,1 million** pour la validation.
- Modèle de **2,6 millions de paramètres** (4 couches, 6 têtes, d_model = 192), entraîné **4 000 itérations en moins de 9 minutes sur le CPU d'un MacBook Air**.
- Perte de validation : **3,06 → 1,96** (perplexité **7,1** sur un vocabulaire de 2 048 tokens).

Histoire générée à partir de « Once upon a time » :
```
Once upon a time, there was a very happy place. It was a little girl named Lily.
She loved to eat lemons. One day, she found a very mug. It was a tiny, soft,
copper pin and put it in her bag. Lily thought it was fun to have a good idea.
She asked her friend, the little girl, to help her. The friend was a little
mouse who could talk. The mouse said, "You are very kind and kind. I am a kind girl."
Lily and the mouse became friends. They played together every day.
And they lived happily ever after.
<|endoftext|>
```
Le modèle produit des phrases grammaticales, garde les personnages d'une phrase à l'autre et termine l'histoire de lui-même avec le token spécial `<|endoftext|>`. La cohérence globale reste limitée, ce qui est normal pour un modèle de cette taille.

| Partie I : Shakespeare | Partie II : TinyStories |
|---|---|
| ![Shakespeare](figures/shakespeare.png) | ![TinyStories](figures/tinystories.png) |

## ▶️ Reproduire

Avec [uv](https://docs.astral.sh/uv/) :

```bash
uv sync
uv run pytest                                   # 160 tests
uv run easygpt download shakespeare
uv run easygpt train --preset shakespeare | tee runs/shakespeare.log
uv run easygpt generate checkpoints/shakespeare.pt --prompt "ROMEO:"
uv run python scripts/courbe_apprentissage.py runs/shakespeare.log figures/shakespeare.png
```

Partie II :
```bash
uv run easygpt download tinystories
uv run easygpt tokenize --vocab-size 2048        # entraîne le BPE et encode le corpus
uv run easygpt train --preset tinystories | tee runs/tinystories.log
uv run easygpt generate checkpoints/tinystories.pt --prompt "Once upon a time"
```

## 📁 Structure

```
├── src/easygpt/     # le code du modèle (mes implémentations)
├── tests/           # tests fournis par le cours
├── scripts/         # courbe d'apprentissage
├── figures/         # figures du README
└── docs/            # pages du cours
```

## 📚 Références

- Cours [easygpt](https://github.com/svaiter/easygpt) de Samuel Vaiter, d'après [Stanford CS336](https://stanford-cs336.github.io/) et [nanoGPT](https://github.com/karpathy/nanoGPT).
- Vaswani et al. (2017), *Attention is all you need* ; Su et al. (2021), *RoFormer* ; Zhang & Sennrich (2019), *RMSNorm* ; Shazeer (2020), *GLU variants* ; Loshchilov & Hutter (2019), *AdamW* ; Sennrich et al. (2016), *BPE* ; Touvron et al. (2023), *LLaMA*.

## 👤 Auteur

**Islahoudine Ahamada** — Master Mathématiques appliquées, Université Côte d'Azur
[LinkedIn](https://www.linkedin.com/in/ahamada-islahoudine-979ab328a/)

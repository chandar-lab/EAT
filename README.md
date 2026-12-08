# Should We Attend More or Less? Modulating Attention for Fairness

[![COLM 2024](https://img.shields.io/badge/COLM%202024-paper-blue)](https://arxiv.org/abs/2305.13088) [![arXiv](https://img.shields.io/badge/arXiv-2305.13088-b31b1b.svg)](https://arxiv.org/abs/2305.13088) [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/chandar-lab/EAT/blob/main/EAT_reproducibility.ipynb) [![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

Official code for **[Should We Attend More or Less? Modulating Attention for Fairness](https://arxiv.org/abs/2305.13088)** (COLM 2024)
by Abdelrahman Zayed, Gonçalo Mordido, Samira Shabanian, and Sarath Chandar.

**TL;DR:** Bias can be mitigated by making the model attend to a wider or narrower context. We study how the entropy of the attention distribution relates to performance and fairness, and propose a method that modulates attention weights after training and before inference — cheaper than pre-processing or in-processing approaches.

<p align="center"><img src="eat_colm24.png" width="420"></p>

## Getting started

### Option 1 — Google Colab (recommended)

Click **Open in Colab** above. The notebook [`EAT_reproducibility.ipynb`](EAT_reproducibility.ipynb) covers setup, data preprocessing, and the paper's experiments. Enable a GPU runtime first.

### Option 2 — Run locally

Tested with Python 3.12. Use a GPU for real runs: even 1 epoch on the full Twitter data takes a long time on CPU.

```bash
git clone https://github.com/chandar-lab/EAT.git
cd EAT
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# Pre-processed data: main.py extracts ./bias_datasets.zip into ./data at the start of every run
curl -L -O https://github.com/chandar-lab/EAT/releases/download/v1.0-artifacts/bias_datasets.zip

# main.py loads models/tokenizers from ./saved_models (for RoBERTa use roberta-base with RobertaForSequenceClassification / RobertaTokenizer)
python -c "
from transformers import BertForSequenceClassification, BertTokenizer
BertForSequenceClassification.from_pretrained('bert-base-cased').save_pretrained('saved_models/cached_models/bert-base-cased')
BertTokenizer.from_pretrained('bert-base-cased').save_pretrained('saved_models/cached_tokenizers/bert-base-cased')
"
```

Fine-tune a model, then apply attention temperature scaling (the paper's method) with β = 0.5:

```bash
python main.py --dataset Twitter --classifier_model bert-base-cased --seed 1 --num_epochs 15 --intraprocessing_method temperature_scaling --reg_coeff 0.5
```

Results are written to `output/` and logged to wandb (offline unless `--use_wandb True`). Baseline fine-tuning without attention modulation (see [`scripts/sample.sh`](scripts/sample.sh)):

```bash
python main.py --dataset Jigsaw --batch_size 64 --num_epochs 10 --classifier_model bert-base-cased
```

Jigsaw is large (about 1.4M comments) and needs a high-RAM machine; start with Twitter.

The data pre-processing steps in the notebook also need `gender_bender`. Its spaCy 2 pin does not build on Python 3.12, so install it like this:

```bash
pip install spacy gender-guesser EbookLib termcolor titlecase
pip install --no-deps gender-bender==0.1.3
```

## Data

| File | Description |
|---|---|
| [`bias_datasets.zip`](https://github.com/chandar-lab/EAT/releases/download/v1.0-artifacts/bias_datasets.zip) | Pre-processed bias datasets — lets you skip preprocessing (692 MB) |
| [`raw_datasets.zip`](https://github.com/chandar-lab/EAT/releases/download/v1.0-artifacts/raw_datasets.zip) | Raw datasets — expand into `data/` (299 MB) |

The notebook downloads `bias_datasets.zip` automatically. All files are in the [v1.0-artifacts release](https://github.com/chandar-lab/EAT/releases/tag/v1.0-artifacts).

## Citation

```bibtex
@inproceedings{zayed2024should,
  title     = {Should We Attend More or Less? Modulating Attention for Fairness},
  author    = {Zayed, Abdelrahman and Mordido, Gon{\c{c}}alo and Shabanian, Samira and Chandar, Sarath},
  booktitle = {First Conference on Language Modeling},
  year      = {2024}
}
```

## Contact

Questions or issues? Please [open an issue](https://github.com/chandar-lab/EAT/issues) or email [Abdelrahman Zayed](https://abdelrahmanzayed.github.io) (abdel.zayed.1@gmail.com).

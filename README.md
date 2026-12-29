# Latent Concept Model (LCM): Code & Frozen Binary Codebook

Reference implementation and frozen sparse binary concept codebook accompanying **Part I: *Towards Understanding Language Models from First Principles: Latent Concepts and Representation Geometry***.

- **Interactive Blog Post (Part I):** https://carl-allen.github.io/latent_structure_part1.html
- **Frozen `Qwen3-4B` Binary Codebook (Hugging Face):** https://huggingface.co/datasets/carl-allen/qwen3-4b-lcm-codebook

![Curated Binary Word Barcodes from Qwen3-4B](assets/blog_fig_curated_barcodes.png)

## Overview

Under the **Latent Concept Model**, calibrated next-word softmax prediction forces a language model's boundary representations $(W, C)$ to encode a compressed linear projection of a sparse binary word-to-concept codebook $P \in \{0, 1\}^{K \times V_w}$ and conditional concept log-odds $L \in \mathbb{R}^{K \times N}$:

$$\mathring{W}^\top C \;\approx\; \mathring{P}^\top L + \mathring{b}\mathbf{1}^\top.$$

Using only frozen pretrained output weights $W$ and unlabeled text contexts (zero labels, zero neural autoencoders), Algorithm 1 recovers a **99.90%-sparse binary codebook** on `Qwen3-4B-Base` (**16.4 active bits/word** across **16,269 learned concepts** and **31,588 standalone whole words**) that:

- stays within **6.4% of continuous perplexity** (`0.062` nats KL, **14.7×** lower KL than a matched random sparse binary hash; **99.5% top-5 agreement**);
- transfers linearly across **11 open-weights models (370M–72B: Transformers, MoE, pure RNN, selective SSM)** at **96.5%–99.0% median AUROC**; and
- supports **zero-training output-layer lexical suppression**, **zero-shot cross-architecture model stitching**, and **zero-shot cross-model transfer of linear safety probes** (beating 100-shot target probes across all 7 tested pairs with zero target labels and achieving a **>4× label reduction** as a warm-start).

## 30-Second Quickstart

```bash
pip install -e .
# Download frozen codebook from Hugging Face (or point --codebook-dir to local copy):
# huggingface-cli download carl-allen/qwen3-4b-lcm-codebook --repo-type dataset --local-dir ./codebook
python scripts/quickstart_inspect.py --codebook-dir ./codebook
```

This verifies the exact showcased unsupervised concept atoms from Part I (`#8080` Royalty, `#9140` Female, `#13751` Male, `#10440` Pet/Animal, `#9862` Plural, `#10540` British English, `#1667`/`#1307` Sentiment) and runs binary word algebra directly in $P$.

## Repository Structure

```text
latent-concept-model/
├── lcm/
│   ├── codebook.py   # BinaryCodebook loader, atom lookup, binary word algebra, static P/W bridges
│   └── recover.py    # Reference implementation of Algorithm 1 (Stage 1 alternating min + Stage 2 KL)
├── scripts/
│   └── quickstart_inspect.py
└── assets/
    └── blog_fig_curated_barcodes.png
```

## Citation

```bibtex
@misc{allen2026latentconcepts1,
  author       = {Allen, Carl},
  title        = {Towards Understanding Language Models from First Principles: Latent Concepts and Representation Geometry (Part I)},
  year         = {2026},
  howpublished = {\url{https://carl-allen.github.io/latent_structure_part1.html}}
}
```

## License

Code is released under the [MIT License](LICENSE). The frozen codebook weights and figures are released under CC-BY-4.0.

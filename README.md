<div align="center">

# HEART: Hyperspherical Embedding Alignment via Kent-Representation Traversal in Diffusion Models

**NeurIPS 2026**

[Arani Roy](https://araniroy06.github.io)<sup>\*</sup> · Shristi Das Biswas<sup>\*</sup> · [Kaushik Roy](https://engineering.purdue.edu/NRL)

Purdue University &nbsp;·&nbsp; <sup>\*</sup>Equal contribution

[![arXiv](https://img.shields.io/badge/arXiv-2605.07973-b31b1b.svg)](https://arxiv.org/abs/2605.07973)
[![NeurIPS 2026](https://img.shields.io/badge/NeurIPS-2026-4b44ce.svg)](https://neurips.cc/virtual/2026/poster/156063)
[![License](https://img.shields.io/badge/License-Apache_2.0-green.svg)](LICENSE)
![Python 3.8](https://img.shields.io/badge/python-3.8-3776ab.svg)
![PyTorch 2.4](https://img.shields.io/badge/PyTorch-2.4-ee4c2c.svg)

</div>

<p align="center">
  <img src="assets/figures/paper_challenging.png" width="95%">
</p>
<p align="center"><em>Training-free control in text-embedding space: style transfer, object removal, large subject changes, and editing one person in a scene with two.</em></p>

## News

- **[2026-12]** Code and demo notebooks released.
- **[2026-09]** HEART is accepted to **NeurIPS 2026**.
- **[2026-05]** Paper on [arXiv](https://arxiv.org/abs/2605.07973).

## Overview

Text-to-image diffusion models can generate visually stunning images, yet controlling *what* appears and *how* it appears remains surprisingly difficult when working only in the text-conditioning space. Changing a subject or adjusting an attribute often alters the background or distorts details, because most text-based editing methods treat the embedding space as Euclidean and apply linear shifts.

We find that text-encoder representations lie on a hypersphere, where concepts are not linear directions but anisotropic distributions, better captured by **Kent distributions**. **HEART** performs Kent-aware geodesic transformations directly on this hypersphere:

- **HEART-S (subject control)** swaps the subject, e.g. cat → dog, while keeping the layout and background.
- **HEART-A (attribute control)** is a continuous slider for an attribute of the subject, e.g. age, smile, hair, or the age of a car.

HEART needs **no fine-tuning, no inversion and no optimization**, and works across **SD1.5, SDXL, SD3-medium and FLUX.1-schnell**.

<p align="center">
  <img src="assets/figures/method_heart_s.png" width="90%">
</p>
<p align="center"><em><b>HEART-S.</b> Estimate Kent anchors for the source and target concepts, split the subject token into a concept-aligned part and a residual, and move only the concept-aligned part geodesically to the target anchor.</em></p>

<p align="center">
  <img src="assets/figures/method_heart_a.png" width="90%">
</p>
<p align="center"><em><b>HEART-A.</b> Estimate anchors for the two attribute states inside the concept's Kent distribution, project their difference onto the tangent space to get the edit direction, and move the token geodesically along it.</em></p>

## Results

**Subject control** (generated with this repository's notebooks)

<p align="center">
  <img src="assets/figures/gallery_subject.jpg" width="95%">
</p>

**Attribute control** (scale 0 is the unedited image, 1 is the setting used in the paper)

<p align="center">
  <img src="assets/figures/gallery_attribute.jpg" width="95%">
</p>

<details>
<summary><b>Figures from the paper</b></summary>

<p align="center"><img src="assets/figures/paper_subject.png" width="90%"></p>
<p align="center"><img src="assets/figures/paper_attribute.png" width="90%"></p>
<p align="center"><img src="assets/figures/paper_cross_arch_subject.png" width="90%"></p>
<p align="center"><img src="assets/figures/paper_cross_arch_attribute.png" width="90%"></p>

</details>

## Installation

```bash
git clone https://github.com/araniroy06/HEART.git
cd HEART
conda create -n heart python=3.8 -y
conda activate heart
pip install torch==2.4.1 --index-url https://download.pytorch.org/whl/cu121
pip install -r requirements.txt
```

Tested with Python 3.8.20, PyTorch 2.4.1 (CUDA 12.1), diffusers 0.30.3 and transformers 4.44.1. Exact versions are pinned in `requirements.txt`; pick the PyTorch wheel that matches your CUDA version.

### Models

Download the checkpoints in diffusers format and pass the local folder to the editors.

| Backbone | Hugging Face checkpoint | Text encoders | dtype | Resolution | Steps (HEART-S / HEART-A) |
|---|---|---|---|---|---|
| SD1.5 | [stable-diffusion-v1-5/stable-diffusion-v1-5](https://huggingface.co/stable-diffusion-v1-5/stable-diffusion-v1-5) | CLIP-L | fp32 | 512 | 50 / 30 |
| SDXL | [stabilityai/stable-diffusion-xl-base-1.0](https://huggingface.co/stabilityai/stable-diffusion-xl-base-1.0) | CLIP-L + OpenCLIP-G | fp16 | 1024 | 50 / 30 |
| SD3-medium | [stabilityai/stable-diffusion-3-medium-diffusers](https://huggingface.co/stabilityai/stable-diffusion-3-medium-diffusers) | CLIP-L + CLIP-G + T5-XXL | fp16 | 1024 | 28 / 28 |
| FLUX.1-schnell | [black-forest-labs/FLUX.1-schnell](https://huggingface.co/black-forest-labs/FLUX.1-schnell) | CLIP-L + T5-XXL | bf16 | 1024 | 4 / 4 |
| FLUX.1-dev | [black-forest-labs/FLUX.1-dev](https://huggingface.co/black-forest-labs/FLUX.1-dev) | CLIP-L + T5-XXL | bf16 | 1024 | 28 / – |

```bash
huggingface-cli download stabilityai/stable-diffusion-xl-base-1.0 --local-dir /path/to/sdxl-base-1.0
```

SD3-medium and FLUX.1-dev are gated: accept their licenses on Hugging Face first. FLUX.1-dev is supported for HEART-S only and was not part of the paper's evaluation.

## Quick start

Open one of the two notebooks, load a model once, then type a prompt and what to change.

- [`notebooks/subject_control_demo.ipynb`](notebooks/subject_control_demo.ipynb): HEART-S
- [`notebooks/attribute_control_demo.ipynb`](notebooks/attribute_control_demo.ipynb): HEART-A

## Repository layout

```
heart/
  subject.py          SubjectEditor: HEART-S in a few lines of Python
  attribute.py        AttributeEditor: HEART-A in a few lines of Python
  configs.py          per-backbone settings used in the paper
  heart_s.py          HEART-S implementation (also a CLI)
  heart_a.py          HEART-A implementation (also a CLI)
  attribute_pools.py  contrastive prompt pools for each attribute
notebooks/
  subject_control_demo.ipynb
  attribute_control_demo.ipynb
assets/
  figures/            figures used in this README
  results/            images saved by the notebooks
```

## Citation

If you find HEART useful, please cite:

```bibtex
@article{roy2026heart,
  title={HEART: Hyperspherical Embedding Alignment via Kent-Representation Traversal in Diffusion Models},
  author={Roy, Arani and Biswas, Shristi Das and Roy, Kaushik},
  journal={arXiv preprint arXiv:2605.07973},
  year={2026}
}
```

## Acknowledgements

This code is built on [🤗 diffusers](https://github.com/huggingface/diffusers). We compare against [SEGA](https://github.com/ml-research/semantic-image-editing), [LEDITS++](https://github.com/ml-research/ledits_pp), [Concept Sliders](https://github.com/rohitgandikota/sliders), [Text Slider](https://github.com/aiiu-lab/TextSlider) and [Attribute Control](https://github.com/CompVis/attribute-control), and thank their authors for releasing code and weights.

## License

This project is released under the [Apache License 2.0](LICENSE).

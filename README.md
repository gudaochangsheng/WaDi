<div align="center">

<h1 align="center">WaDi: Weight Direction-aware Distillation for Few-step Visual Generation</h1>

<h3 align="center">Weight direction matters more than weight norm — a parameter-efficient adapter (LoRaD) for few-step image &amp; video distillation</h3>

<p align="center">
  <a href="https://gudaochangsheng.github.io/"><b>Lei Wang</b></a><sup>1</sup>,
  <a href="https://gudaochangsheng.github.io/WaDi-Page/"><b>Dong Xiang</b></a><sup>1</sup>,
  <a href="https://sen-mao.github.io/"><b>Senmao Li</b></a><sup>1</sup>,
  <a href="https://gudaochangsheng.github.io/WaDi-Page/"><b>Yunlong Xi</b></a><sup>1</sup>,
  <a href="https://gudaochangsheng.github.io/WaDi-Page/"><b>Yudong Zhu</b></a><sup>1</sup>,
  <a href="https://scholar.google.com/citations?user=huWpVyEAAAAJ&hl=en"><b>Mingming Cheng</b></a><sup>1</sup>,
  <a href="https://scholar.google.com.hk/citations?user=6CIDtZQAAAAJ&hl=en"><b>Jian Yang</b></a><sup>1,2†</sup>,
  <a href="https://yaxingwang.github.io/"><b>Yaxing Wang</b></a><sup>1,3†</sup>
</p>

<p align="center">
  <sup>1</sup>PCA Lab, VCIP, College of Computer Science, Nankai University &nbsp;
  <sup>2</sup>Nanjing University &nbsp;
  <sup>3</sup>Shenzhen Futian, NKIARI &nbsp;&nbsp; † Corresponding authors
</p>

<p align="center">
  <a href="https://arxiv.org/abs/2612.12549"><img src="https://img.shields.io/badge/arXiv-2612.12549-b31b1b?style=flat-square" alt="arXiv"></a>
  <a href="https://arxiv.org/abs/2603.08258"><img src="https://img.shields.io/badge/CVPR%202026-Paper-blue?style=flat-square" alt="CVPR 2026"></a>
  <a href="https://gudaochangsheng.github.io/WaDi-Page/"><img src="https://img.shields.io/badge/Project-Page-2ea44f?style=flat-square" alt="Project Page"></a>
  <a href="https://github.com/gudaochangsheng/WaDi"><img src="https://img.shields.io/badge/Code-GitHub-black?style=flat-square&logo=github" alt="Code"></a>
  <a href="./README_CVPR.md"><img src="https://img.shields.io/badge/CVPR-version-8A2BE2?style=flat-square" alt="CVPR version"></a>
  <img src="https://visitor-badge.laobi.icu/badge?page_id=gudaochangsheng/WaDi" alt="Visitors">
</p>

</div>

-----

**WaDi** is a weight direction-aware distillation framework for **few-step visual generation**. It is built on a simple but effective insight: in diffusion distillation, **changes in weight direction are far larger and more important than changes in weight norm**. We propose **LoRaD** (**Lo**w-rank **Ra**tation of weight **D**irection), a parameter-efficient adapter that models structured directional changes with learnable low-rank rotation matrices, and integrate it into Variational Score Distillation (VSD).

The conference version (CVPR 2026) covers one-step image synthesis. This journal version extends WaDi to **few-step video generation**, including **causal asymmetric** distillation and **joint audio-video** distillation, evaluated on Wan2.1 (VBench) and MiniMax-H3 (VideoGen-Eval).

<img width="100%" alt="overview" src="./abstract.png?v=1202" />

## Table of Contents

- [📰 What's New](#-whats-new)
- [🔥 Highlights](#-highlights)
- [🧠 Method](#-method)
- [✨ Qualitative Results](#-qualitative-results)
  - [Image](#image)
  - [Video](#video)
- [📈 Quantitative Results](#-quantitative-results)
  - [Image](#image-1)
  - [Video](#video-1)
- [📦 Model Zoo](#-model-zoo)
- [🚀 Quick Start](#-quick-start)
  - [Installation](#installation)
  - [Download Checkpoints](#download-checkpoints)
  - [Inference](#inference)
- [📚 Citation](#-citation)
- [🙏 Acknowledgements](#-acknowledgements)

-----

## 📰 What's New

- **[2026]** 🔥 **Journal version (TPAMI): WaDi is extended from one-step image synthesis to few-step video generation** — adding **causal asymmetric** distillation and **joint audio-video** distillation, with new VBench (Wan2.1) and VideoGen-Eval (MiniMax-H3) benchmarks. Image & video weights and inference code are released.
- **[May 23, 2026]** The conference version was published in **CVPR 2026 (Main Conference), Denver, Colorado**.

## 🔥 Highlights

- **A simple but effective insight:** in few-step diffusion distillation, **weight direction matters much more than weight norm** (image: ~22× direction/norm change ratio; Wan2.1 / MiniMax-H3 video: ~10–25×).
- **LoRaD** — a parameter-efficient adapter that rotates pretrained weight directions via learnable low-rank angles, with a structured (low-rank) directional change.
- **WaDi** — a weight direction-aware distillation framework built on **VSD**, generalizing from one-step images to **K-step video**, **causal asymmetric** distillation (block-causal attention + KV cache), and **joint audio-video** distillation.
- **State-of-the-art** Total Score on both Wan2.1 (VBench) and MiniMax-H3 (VideoGen-Eval), while training only **~10%** (image U-Net/DiT) and **3.3%** (MiniMax-H3) of the original parameters.

## 🧠 Method

<div align="center">
  <img src="./method.png?v=1202" alt="WaDi method" width="90%" />
  <br>
  <em>Left: architecture of the LoRaD module, which rotates pretrained weight directions using learnable low-rank rotation angles. Right: overview of the WaDi framework.</em>
</div>

## ✨ Qualitative Results

### Image

<div align="center">
  <b>Qualitative comparison with existing one-step image distillation methods.</b>
  <br>
  <img src="./results-vis.png?v=1202" alt="WaDi image qualitative results" width="90%" />
</div>

### Video

<div align="center">
  <b>Qualitative comparison on Wan2.1 (four-step video generation) — Bidirectional.</b>
  <br>
  <img src="./results-vis-video-bidir.png?v=1202" alt="WaDi Wan2.1 bidirectional qualitative results" width="90%" />
</div>

<div align="center">
  <b>Qualitative comparison on Wan2.1 (four-step video generation) — Causal.</b>
  <br>
  <img src="./results-vis-video-causal.png?v=1202" alt="WaDi Wan2.1 causal qualitative results" width="90%" />
</div>

<div align="center">
  <b>Qualitative comparison on MiniMax-H3 (joint audio-video, four-step).</b>
  <br>
  <img src="./results-vis-video.png?v=1202" alt="WaDi MiniMax-H3 qualitative results" width="90%" />
</div>

## 📈 Quantitative Results

### Image

<p align="center">
  <img src="./results-tab.png?v=1202" alt="WaDi image quantitative results (COCO 2014/2017)" style="width: 90%;" />
</p>

### Video

<p align="center">
  <img src="./table2.png?v=1202" alt="WaDi Wan2.1 quantitative results (VBench bidirectional / causal)" style="width: 90%;" />
</p>

<p align="center">
  <img src="./table3.png?v=1202" alt="WaDi MiniMax-H3 quantitative results (VideoGen-Eval)" style="width: 90%;" />
</p>

## 📦 Model Zoo

| Model | Modality | Architecture | Hugging Face | ModelScope |
|-------|----------|--------------|--------------|------------|
| WaDi-SD2.1 | Image | U-Net | [HF](https://huggingface.co/gudaochangsheng/WaDi/blob/main/rotated_unet-sdv2-1.safetensors) | [MS](https://modelscope.cn/models/gudaochangsheng98/WaDi/file/view/master/rotated_unet-sdv2-1.safetensors?status=2) |
| WaDi-SD1.5 | Image | U-Net | [HF](https://huggingface.co/gudaochangsheng/WaDi/blob/main/rotated_unet-sdv1-5.safetensors) | [MS](https://modelscope.cn/models/gudaochangsheng98/WaDi/file/view/master/rotated_unet-sdv1-5.safetensors?status=2) |
| WaDi-PixArt | Image | DiT | [HF](https://huggingface.co/gudaochangsheng/WaDi/blob/main/rotated_transformer.safetensors) | [MS](https://modelscope.cn/models/gudaochangsheng98/WaDi/file/view/master/rotated_transformer.safetensors?status=2) |
| WaDi-Wan2.1 (bidirectional) | Video | DiT | [HF](https://huggingface.co/gudaochangsheng/WaDi/blob/main/rotated_wan21-t2v-1.3b-it2000.safetensors) | ⏳ Coming soon |
| WaDi-Wan2.1 (causal) | Video | DiT | [HF](https://huggingface.co/gudaochangsheng/WaDi/blob/main/rotated_wan21-t2v-1.3b-causal-14Bteacher-it3000.safetensors) | ⏳ Coming soon |
| WaDi-MiniMax-H3 (audio-video) | Video+Audio | DiT | [HF](https://huggingface.co/gudaochangsheng/WaDi/tree/main/MiniMax-H3/FL2VA/transformer) | ⏳ Coming soon |

## 🚀 Quick Start

### Installation

```bash
git clone https://github.com/gudaochangsheng/WaDi.git
cd WaDi

conda create -n wadi python=3.8 -y
conda activate wadi
pip install -r requirements.txt
```

### Download Checkpoints

```bash
# Image models (Hugging Face)
hf download gudaochangsheng/WaDi rotated_unet-sdv2-1.safetensors --local-dir checkpoints
hf download gudaochangsheng/WaDi rotated_unet-sdv1-5.safetensors --local-dir checkpoints
hf download gudaochangsheng/WaDi rotated_transformer.safetensors   --local-dir checkpoints

# Video models — links coming soon
```

### Inference

```bash
# Image — Stable Diffusion models
python infer_sd_model.py

# Image — PixArt-alpha
python infer_pixart.py

# Video (Wan2.1 / MiniMax-H3) — inference code coming soon
```

## 📚 Citation

If you find **WaDi** useful, please consider giving this repository a **star** ⭐ and citing our papers.

```bibtex
@article{wang2026wadi_tpami,
  title   = {WaDi: Weight Direction-aware Distillation for Few-step Visual Generation},
  author  = {Wang, Lei and Xiang, Dong and Li, Senmao and Xi, Yunlong and Zhu, Yudong and Cheng, Ming-Ming and Wang, Yaxing and Yang, Jian},
  journal = {arXiv preprint arXiv:2612.12549},
  year    = {2026}
}

@inproceedings{wang2026wadi,
  title     = {WaDi: Weight Direction-aware Distillation for One-step Image Synthesis},
  author    = {Wang, Lei and Cheng, Yang and Li, Senmao and Wu, Ge and Wang, Yaxing and Yang, Jian},
  booktitle = {Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR)},
  pages     = {5574--5584},
  year      = {2026}
}
```

## 🙏 Acknowledgements

This project is built upon [Diffusers](https://github.com/huggingface/diffusers).
We also sincerely acknowledge the inspiring prior work: [TiUE](https://github.com/sen-mao/Loopfree) and [SwiftBrush](https://github.com/VinAIResearch/SwiftBrush).

## 📮 Contact

If you have any questions, please feel free to contact: `scitop1998@gmail.com`
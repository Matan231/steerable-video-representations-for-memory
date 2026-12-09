# Steerable Video Representations for Memory

![RGB pipeline from the presentation](docs/rgb-pipeline.png)

## Latency

| Operation | Median | p95 |
| --- | ---: | ---: |
| Video to latent | 1.00 s | 8.37 s |
| Video to QA answer | 1.64 s | 8.99 s |

Measured on 12 clips after 3 warmups on an RTX A6000. QA includes RGB decoding and answer generation. Model loading took 18.92 s in the benchmark.

## System

| Component | Configuration |
| --- | --- |
| Encoder | GenCeption 1.3B with Wan UMT5-XXL question conditioning |
| QA reader | Qwen3-VL-8B |
| Input | 17 sampled frames at 128 × 192 |
| Adapter | Rank-16 LoRA, 47.19 MB |
| Output | 60 KiB BF16 latent per clip and question |
| GPU | RTX A6000 (48 GB), 43.4 GiB peak with QA |
| Base model downloads | 14.8 GB for the encoder, 32.3 GB with the QA reader |

[Handoff archive and setup](https://github.com/Matan231/steerable-video-representations-for-memory/releases/download/v0.1.0/steerable-video-representations-for-memory.tar.gz) · [Presentation (PDF)](https://github.com/Matan231/steerable-video-representations-for-memory/blob/main/docs/steerable-video-representations.pdf)

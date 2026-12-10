# Steerable Video Representations for Memory

![RGB pipeline from the presentation](docs/rgb-pipeline.png)

## RGB output latency

| Operation | Median | p95 |
| --- | ---: | ---: |
| Video to latent | 1.00 s | 8.37 s |
| Video to QA answer | 1.64 s | 8.99 s |

Measured on 12 clips after 3 warmups on an RTX A6000. QA includes RGB decoding and answer generation. Model loading took 18.92 s in the benchmark.

## RGB output system

| Component | Configuration |
| --- | --- |
| Encoder | GenCeption 1.3B with Wan UMT5-XXL question conditioning |
| QA reader | Qwen3-VL-8B |
| Input | 17 sampled frames at 128 × 192 |
| Adapter | Rank-16 LoRA, 47.19 MB |
| Output | 60 KiB BF16 latent per clip and question |
| GPU | RTX A6000 (48 GB), 43.4 GiB peak with QA |
| Base model downloads | 14.8 GB for the encoder, 32.3 GB with the QA reader |


## Latent masking

33 frames at 128 × 192, 47.42 MB adapter with a soft mean mask weight of 0.50.

| Operation | Median | p95 |
| --- | ---: | ---: |
| Video to mask | 0.29 s | 5.67 s |
| Mask to decoded RGB | 0.064 s | 0.065 s |

Measured on 12 clips after 3 warmups on an L40S. Peak GPU memory was 27.4 GiB for masking and decoding.

```bash
./setup.sh masking
./run.sh mask-demo
```

The demo writes three side-by-side comparison videos to `outputs/masking/`. To also run QA, use `./setup.sh qa` and `./run.sh mask-demo --qa`.

[Handoff archive and setup](https://github.com/Matan231/steerable-video-representations-for-memory/releases/download/v0.2.1/steerable-video-representations-for-memory.tar.gz) · [Presentation (PDF)](https://github.com/Matan231/steerable-video-representations-for-memory/blob/main/docs/steerable-video-representations.pdf)

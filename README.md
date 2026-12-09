# Question-conditioned video representations

This release runs the trained residual RGB adapter. Given a clip and a question, GenCeption produces a compact, question-conditioned video latent. The QA demo decodes that latent back to RGB and gives it to Qwen3-VL-8B. It also runs the same Qwen reader on the original RGB clip for comparison.

## Quick start

Download `question-conditioned-video-v0.1.0.tar.gz` from the release and extract it. The archive already contains the trained adapter.

```bash
tar -xzf question-conditioned-video-v0.1.0.tar.gz
cd star200-residual-rgb
./setup.sh qa
./run.sh demo --check
```

The setup needs Linux x86-64, an NVIDIA CUDA-capable GPU and driver, Git, [uv](https://docs.astral.sh/uv/getting-started/installation/), and internet access for the initial download. It creates a Python 3.13 environment and downloads pinned public model weights and three validation clips. Allow at least 45 GB free for the full setup, including the environment and caches. The full pipeline was tested on a 48 GB RTX A6000.

The demo prints the question, answer choices, target, and original/adapter predictions for each clip. `--check` exits with a nonzero status if either prediction differs from the saved reference for any clip. The three examples include a correct baseline, a correction by the adapter, and a common failure. Setup regenerates the clips from source. All 12 adapter predictions matched the archived results, and two original-RGB predictions differed. The demo checks the predictions for the regenerated clips. Both historical baseline predictions are recorded in the demo manifest.

To run the 12-clip benchmark subset or submit the quick demo to Slurm after setup:

```bash
.venv/bin/python setup_assets.py clips --demo-set benchmark
./run.sh demo --set benchmark --check
sbatch demo.sbatch
```

Pass your site's partition and account flags to `sbatch` if required. Run the setup from the directory you submit the job from.

## Encode a clip or run QA

For a standalone encoder installation, use `./setup.sh encoder`. It skips the Qwen weights and validation clips. The example below assumes the quick demo clips have been downloaded, or you can substitute your own clip and question.

```bash
./run.sh encode \
  --video assets/clips/4YL07.mp4 \
  --question 'Which object did the person take after they watched at the picture?' \
  --output outputs/4YL07.safetensors
```

The output has one tensor named `video_latent`. To ask a multiple-choice question through the full RGB QA pipeline, pass four `--choice` arguments in A–D order:

```bash
./run.sh qa \
  --video assets/clips/4YL07.mp4 \
  --question 'Which object did the person take after they watched at the picture?' \
  --choice 'The cup/glass/bottle.' --choice 'The phone/camera.' \
  --choice 'The pillow.' --choice 'The bag.'
```

## Model and latency

| Item | Configuration or measurement |
| --- | --- |
| Video encoder | GenCeption 1.3B, 17 frames at 128 × 192 |
| Conditioning | Question embedded with Wan2.1 UMT5-XXL |
| Trained weights | FP32 rank-16 LoRA, alpha 16, 11.8M parameters, 47.19 MB |
| Latent | `z + 0.1 × DiT(z, question)`, BF16, shape `[1, 16, 5, 16, 24]` |
| Latent tensor payload | 60 KiB per clip and question |
| Downloaded weights | About 14.8 GB for the encoder and 32.3 GB with the QA reader |
| Video to latent | 1.00 s median, 8.37 s p95 |
| Video to answer | 1.64 s median, 8.99 s p95 |
| Full pipeline GPU memory | 43.4 GiB sampled peak |

Latency was measured with both models loaded on one RTX A6000, on 12 held-out STAR clips after warmup. The video-to-answer measurement includes decoding the residual latent to RGB and generating the answer. It excludes the extra comparison run on original RGB. Video reads contributed most of the tail latency. The first run also incurs model loading and JAX compilation. See [benchmark.json](benchmark.json) for the per-stage measurements.

The experimental 100-example STAR validation run scored 61% with the adapter and 56% with Qwen on the original RGB input. The three-clip demo verifies reproducibility and the 12-clip subset is for timing. See [demo_cases.json](demo_cases.json) for the exact clips and trims.

## Presentation

[Steerable Video Representations for Memory (PDF)](docs/steerable-video-representations.pdf)

![RGB experiment pipeline from slide 9](docs/rgb-pipeline.png)

## Dependency sources

- [GenCeption code and checkpoint](https://github.com/google-deepmind/representations4d). The base weights are obtained from the upstream storage bucket and verified using [upstream_assets.json](upstream_assets.json).
- [Wan2.1 code](https://github.com/Wan-Video/Wan2.1) and [text encoder weights](https://huggingface.co/Wan-AI/Wan2.1-T2V-1.3B).
- [Qwen3-VL-8B-Instruct](https://huggingface.co/Qwen/Qwen3-VL-8B-Instruct).
- [STAR](https://bobbywu.com/STAR/) questions on [Charades](https://prior.allenai.org/projects/charades) videos. Setup downloads the required entries from the pinned Ai2 dataset archive and verifies the raw source hashes. The release archive contains the demo manifest and fetches clips during setup.

The setup pins source revisions in [setup_assets.py](setup_assets.py) and Python packages in [requirements.txt](requirements.txt) and [setup.sh](setup.sh). The adapter checksum is in [adapter.json](adapter.json).

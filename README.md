# Steerable Video Representations for Memory

[Download the handoff](https://github.com/Matan231/steerable-video-representations-for-memory/releases/download/v0.1.0/steerable-video-representations-for-memory.tar.gz) · [Presentation (PDF)](docs/steerable-video-representations.pdf) · [RGB pipeline (PNG)](docs/rgb-pipeline.png)

## Run the 12-clip demo

Requires Linux x86-64, an NVIDIA GPU, Git, [uv](https://docs.astral.sh/uv/getting-started/installation/), and 45 GB of free disk space. Tested on a 48 GB RTX A6000.

```bash
tar -xzf steerable-video-representations-for-memory.tar.gz
cd steerable-video-representations-for-memory
./setup.sh qa
.venv/bin/python setup_assets.py clips --demo-set benchmark
./run.sh demo --set benchmark --check
```

For a quick check, run `./run.sh demo --check` after setup. The same check can run with `sbatch demo.sbatch`.

For the encoder or QA command options, run `./run.sh encode --help` or `./run.sh qa --help`. Use `./setup.sh encoder` to install the encoder alone.

## Technical details

The adapter is 47.19 MB and the BF16 latent payload is 60 KiB per clip and question. On the RTX A6000, warm median latency was 1.00 s to encode and 1.64 s to answer. [Benchmark details](benchmark.json)

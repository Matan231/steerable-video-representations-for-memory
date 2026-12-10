"""Render the learned latent mask and optionally run video QA."""
import argparse
from functools import partial
import json
from pathlib import Path
from time import perf_counter

import jax
import jax.numpy as jnp
from flax import nnx
import mediapy as media
import numpy as np
from PIL import Image, ImageDraw, ImageFont
import torch

from demo import ASSETS, ROOT, Encoder, Reader, configure
from mask_features import encode_features


def project_visibility(scores, keep):
    """Project every mask into [0, 1] at the trained mean visibility."""
    flat = scores.astype(jnp.float32).reshape(scores.shape[0], -1)
    low = jnp.min(flat, axis=1, keepdims=True) - 1
    high = jnp.max(flat, axis=1, keepdims=True)

    def step(_, bounds):
        lo, hi = bounds
        mid = (lo + hi) / 2
        mass = jnp.mean(jnp.clip(flat - mid, 0, 1), axis=1, keepdims=True)
        return jnp.where(mass > keep, mid, lo), jnp.where(mass > keep, hi, mid)

    low, high = jax.lax.fori_loop(0, 48, step, (low, high))
    return jnp.clip(flat - (low + high) / 2, 0, 1).reshape(scores.shape)


def latent_mask(graph, lora, rest, latent, embedding, readout, keep):
    model = nnx.merge(graph, lora, rest)
    features = encode_features(model, latent, jnp.zeros((1,), dtype=jnp.int32), embedding)
    x = features.astype(jnp.float32)
    x = (x - jnp.mean(x, -1, keepdims=True)) * jax.lax.rsqrt(jnp.var(x, -1, keepdims=True) + 1e-6)
    scores = jnp.einsum("bnd,d->bn", x, readout).reshape(latent.shape[0], 9, 8, 12)
    scores = jax.image.resize(scores, (latent.shape[0], 9, 16, 24), "linear")
    return project_visibility(scores, keep)


class MaskEncoder(Encoder):
    metadata_file = "mask_adapter.json"
    frames = 33
    auxiliary_weights = ("mask_readout", "black_latent")

    def __init__(self):
        super().__init__()
        readout = self.extra_weights["mask_readout"]
        black = self.extra_weights["black_latent"]
        if readout.shape != (1536,) or black.shape != (1, 16, 9, 16, 24):
            raise ValueError("Unexpected mask readout or black reference shape.")
        if any(array.dtype != np.float32 or not np.isfinite(array).all() for array in (readout, black)):
            raise ValueError("Mask readout and black reference must be finite FP32 arrays.")
        self.readout = jnp.asarray(readout)
        self.black = jnp.asarray(black)
        self.keep = self.config["mean_mask_weight"]
        self.encode_video = jax.jit(self.encode_frames)
        self.predict_mask = jax.jit(partial(latent_mask, self.graph, keep=self.keep))
        self.decode_video = jax.jit(self.decode)

    def render(self, video, question):
        start = perf_counter()
        frames = media.read_video(str(video))
        pixels, indices = self.sample_frames(frames)
        embedding = self.embed_question(question)
        latent = self.encode_video(pixels)
        mask = jax.block_until_ready(self.predict_mask(
            self.params, self.rest, latent, embedding, self.readout))
        masked_at = perf_counter()
        mixed = mask[:, None] * latent.astype(jnp.float32) + (1 - mask[:, None]) * self.black
        decoded = jax.block_until_ready(self.decode_video(mixed.astype(jnp.bfloat16)))
        rendered_at = perf_counter()
        return {
            "original": pixels, "indices": indices, "mask": np.asarray(mask[0]), "masked": decoded,
            "fps": self.frames * frames.metadata.fps / len(frames),
            "mask_seconds": masked_at - start, "render_seconds": rendered_at - masked_at,
        }


def write_comparison(path, original, mask, decoded, fps):
    orig = np.clip((np.asarray(original) + 1) * 127.5, 0, 255).astype(np.uint8)
    output = np.clip((np.asarray(decoded) + 1) * 127.5, 0, 255).astype(np.uint8)
    height, width = orig.shape[1:3]
    # Each latent time cell maps to every fourth RGB frame, starting at zero.
    spatial = np.stack([np.asarray(Image.fromarray(layer).resize(
        (width, height), Image.Resampling.BILINEAR)) for layer in mask])
    t = np.arange(len(orig)) / 4
    lo = t.astype(int)
    hi = np.minimum(lo + 1, len(spatial) - 1)
    alpha = (t - lo)[:, None, None]
    keep = spatial[lo] * (1 - alpha) + spatial[hi] * alpha
    color = np.asarray([255, 184, 66])
    opacity = 0.6 * keep[..., None]
    overlay = np.clip(orig * (1 - opacity) + color * opacity, 0, 255).astype(np.uint8)
    panel = np.concatenate([orig, overlay, output], axis=2)
    header = Image.new("RGB", (width * 3, 24), (20, 24, 30))
    draw = ImageDraw.Draw(header)
    font = ImageFont.load_default(size=13)
    for i, text in enumerate(("Original", "Mask overlay", "Masked output")):
        draw.text((i * width + 8, 4), text, fill="white", font=font)
    header = np.broadcast_to(np.asarray(header), (len(panel), 24, width * 3, 3))
    media.write_video(str(path), np.concatenate([header, panel], axis=1), fps=fps, crf=18)


@torch.inference_mode()
def answer(reader, prefix, video):
    inputs = dict(prefix)
    inputs["pixel_values_videos"] = reader.pack_pixels(torch.from_dlpack(jnp.asarray(video)).to(reader.model.device))
    hidden = reader.model.model(**inputs, use_cache=False).last_hidden_state[:, -1]
    token = reader.model.lm_head(hidden).argmax(-1).item()
    return reader.processor.tokenizer.decode([token], skip_special_tokens=True).strip()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--qa", action="store_true", help="Also answer each question with Qwen.")
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/masking"))
    args = parser.parse_args()
    cases = json.loads((ROOT / "mask_demo_cases.json").read_text())["cases"]
    clips = ASSETS / "mask_clips"
    if any(not (clips / (case["video_id"] + ".mp4")).is_file() for case in cases):
        parser.error("Mask demo clips are missing. Run ./setup.sh masking or ./setup.sh qa.")
    configure()
    encoder = MaskEncoder()
    reader = Reader() if args.qa else None
    args.output_dir.mkdir(parents=True, exist_ok=True)
    for case in cases:
        video_id = case["video_id"]
        video = clips / f"{video_id}.mp4"
        result = encoder.render(video, case["question"])
        mask = result["mask"]
        if not np.isfinite(mask).all() or abs(float(mask.mean()) - encoder.keep) > 1e-5:
            raise RuntimeError(f"Unexpected mask visibility for {video_id}")
        output = args.output_dir / f"{video_id}.mp4"
        write_comparison(output, result["original"], mask, result["masked"], result["fps"])
        report = {
            "video_id": video_id, "question": case["question"], "output": str(output),
            "mean_mask_weight": round(float(mask.mean()), 6),
            "mask_seconds": round(result["mask_seconds"], 3), "render_seconds": round(result["render_seconds"], 3),
        }
        if reader:
            prefix, selected = reader.prepare(video, case["question"], case["choices"], result["indices"], fps=4.0)
            report.update(choices=case["choices"], target=case["answer"],
                          original_answer=answer(reader, prefix, result["original"][selected]),
                          masked_answer=answer(reader, prefix, result["masked"][selected]))
        print(json.dumps(report), flush=True)


if __name__ == "__main__":
    main()

"""Run the trained question-conditioned RGB adapter."""
import argparse
import importlib
import json
from pathlib import Path
import sys
from time import perf_counter
import types

ROOT = Path(__file__).resolve().parent
ASSETS = ROOT / "assets"
sys.path.insert(0, str(ASSETS / "representations4d"))

from flax import nnx
from imageio_ffmpeg import get_ffmpeg_exe
import jax
import jax.numpy as jnp
import mediapy as media
import numpy as np
from safetensors.torch import save_file
import torch

from dit_lora import install_attention_lora
from representations4d.genception.attention import WanAttention
from representations4d.genception.pipeline import GenCeptionPipeline, _transformer_forward
from representations4d.genception.utils import preprocess_video

FRAMES, HEIGHT, WIDTH = 17, 128, 192
DEVICE = "cuda:0"


def configure():
    if not torch.cuda.is_available() or not jax.devices("gpu"):
        raise RuntimeError("The demo requires an NVIDIA CUDA GPU.")
    media.set_ffmpeg(get_ffmpeg_exe())
    torch.set_num_threads(4)


class Encoder:
    metadata_file = "adapter.json"
    frames = FRAMES
    auxiliary_weights = ()

    def __init__(self):
        self.config = config = json.loads((ROOT / self.metadata_file).read_text())
        self.latent_frames = (self.frames - 1) // 4 + 1
        self.pipe = GenCeptionPipeline.from_pretrained(str(ASSETS / "genception_1.3b"), model_size="1.3b")
        transformer = self.pipe.transformer
        # Match training. The frozen DiT parameters are held in FP32 and the
        # transformer and residual operate in BF16.
        nnx.update(transformer, jax.tree.map(
            lambda value: value.astype(jnp.float32), nnx.state(transformer, nnx.Param)))
        install_attention_lora(transformer, config["rank"], config["alpha"], config["seed"])
        slots = nnx.to_flat_state(nnx.state(transformer, nnx.LoRAParam))
        with np.load(ROOT / config["file"], allow_pickle=False) as saved:
            keys = {".".join(map(str, key)) + ".value" for key, _ in slots}
            if keys.union(self.auxiliary_weights) != set(saved.files):
                raise ValueError("Adapter checkpoint keys do not match the model projections.")
            self.extra_weights = {key: saved[key] for key in self.auxiliary_weights}
            for key, slot in slots:
                tensor = saved[".".join(map(str, key)) + ".value"]
                if tensor.shape != slot.shape or tensor.dtype != np.float32:
                    raise ValueError(f"Unexpected adapter tensor at {key}")
                slot.set_value(jnp.asarray(tensor))
            nnx.update(transformer, nnx.from_flat_state(slots))
        for _, module in nnx.graph.iter_graph([transformer]):
            if isinstance(module, WanAttention):
                module.attention_kernel = "dot_product"
        cfg = transformer.config
        video_tokens = self.latent_frames * 8 * 12
        n1 = cfg.token1_num_frames * cfg.token1_num_per_frame
        n2 = cfg.token2_num_frames * cfg.token2_num_per_frame
        transformer.blocks.attn1.total_token_num_lst = f"_{video_tokens}_{n1}_{n2}"
        self.graph, self.params, self.rest = nnx.split(transformer, nnx.LoRAParam, ...)
        self.pipe.transformer = None
        self.pipe._params = None

        # Load only the Wan text encoder modules. The upstream diffusion and
        # video task imports also pull in dependencies this runner never uses.
        package = types.ModuleType("_wan_text_encoder")
        package.__path__ = [str(ASSETS / "Wan2.1" / "wan" / "modules")]
        sys.modules[package.__name__] = package
        t5 = importlib.import_module("_wan_text_encoder.t5")
        t5_root = ASSETS / "umt5"
        self.text = t5.umt5_xxl(encoder_only=True, dtype=torch.bfloat16, device="meta")
        weights = torch.load(t5_root / "models_t5_umt5-xxl-enc-bf16.pth", map_location="cpu", weights_only=True, mmap=True)
        self.text.load_state_dict(weights, strict=True, assign=True)
        del weights
        self.text = self.text.to(DEVICE).eval().requires_grad_(False)
        self.tokenizer = t5.HuggingfaceTokenizer(str(t5_root / "google/umt5-xxl"), clean="whitespace")

    def sample_frames(self, video):
        indices = np.linspace(0, len(video) - 1, self.frames, dtype=int)
        return preprocess_video(video[indices], height=HEIGHT, width=WIDTH, num_frames=self.frames), indices

    def embed_question(self, question):
        ids, mask = self.tokenizer(question, return_mask=True, add_special_tokens=True, truncation=True, max_length=226)
        count = int(mask.sum())
        with torch.inference_mode():
            text = self.text(ids.to(DEVICE), mask.to(DEVICE))[0, :count]
        padded = np.zeros((1, 226, 4096), dtype=np.float32)
        padded[0, :count] = text.float().cpu().numpy()
        return self.pipe._prepare_prompt_embeds(padded)

    def encode_frames(self, pixels):
        self.pipe.vae_cache.clear_cache()
        encoded = self.pipe.vae.encode(jnp.asarray(pixels[None], dtype=jnp.bfloat16), self.pipe.vae_cache)
        latent = jnp.transpose(encoded.latent_dist.mode(), (0, 4, 1, 2, 3)).astype(jnp.bfloat16)
        if latent.shape != (1, 16, self.latent_frames, 16, 24):
            raise ValueError(f"Unexpected video latent shape: {latent.shape}")
        return latent

    def encode(self, source, question):
        pixels, indices = self.sample_frames(media.read_video(str(source)))
        embedding = self.embed_question(question)
        latent = self.encode_frames(pixels)
        prediction, _, _ = _transformer_forward(
            self.graph, self.params, self.rest, latent, jnp.zeros((1,), dtype=jnp.int32), embedding)
        result = (latent + self.config["residual_scale"] * prediction).astype(jnp.bfloat16)
        return jax.block_until_ready(result), indices

    def decode(self, latent):
        self.pipe.vae_cache.clear_cache()
        decoded = self.pipe.vae.decode(latent, self.pipe.vae_cache).sample[0]
        return jnp.asarray(decoded, dtype=jnp.float32)


class Reader:
    def __init__(self):
        from qwen_vl_utils import process_vision_info
        from transformers import AutoProcessor, Qwen3VLForConditionalGeneration

        self.process_video = process_vision_info
        local = ASSETS / "qwen"
        if not local.exists():
            raise FileNotFoundError("Qwen weights are missing. Run ./setup.sh qa.")
        self.processor = AutoProcessor.from_pretrained(local, local_files_only=True)
        self.model = Qwen3VLForConditionalGeneration.from_pretrained(
            local, local_files_only=True, dtype=torch.bfloat16, device_map=DEVICE,
            attn_implementation="sdpa").eval().requires_grad_(False)

    def prepare(self, video, question, choices, source_indices, *, fps=2.0):
        options = "\n".join(f"{letter}. {choice}" for letter, choice in zip("ABCD", choices))
        text = f"{question}\n{options}\nAnswer with exactly one capital letter: A, B, C, or D."
        messages = [{"role": "user", "content": [
            {"type": "video", "video": video.resolve().as_uri(), "fps": fps,
             "resized_height": HEIGHT, "resized_width": WIDTH},
            {"type": "text", "text": text},
        ]}]
        prompt = self.processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        images, videos, kwargs = self.process_video(
            messages, image_patch_size=16, return_video_kwargs=True, return_video_metadata=True)
        frames, metadata = zip(*videos)
        prefix = self.processor(
            text=prompt, images=images, videos=list(frames), video_metadata=list(metadata),
            return_tensors="pt", do_resize=False, **kwargs)
        prefix = {k: v.to(DEVICE) for k, v in prefix.items() if isinstance(v, torch.Tensor)}
        sampled = np.asarray(metadata[0]["frames_indices"])
        selected = np.abs(source_indices[:, None] - sampled[None, :]).argmin(axis=0)
        return prefix, selected

    def pack_pixels(self, video):
        cfg = self.processor.video_processor
        t, h, w, _ = video.shape
        patch, temporal, merge = cfg.patch_size, cfg.temporal_patch_size, cfg.merge_size
        mean = torch.tensor(cfg.image_mean, device=video.device, dtype=video.dtype).view(1, 1, 1, 3)
        std = torch.tensor(cfg.image_std, device=video.device, dtype=video.dtype).view(1, 1, 1, 3)
        x = ((video + 1.0) * 0.5 - mean) / std
        x = x.permute(0, 3, 1, 2).unsqueeze(0)
        if t % temporal:
            x = torch.cat((x, x[:, -1:].repeat(1, temporal - t % temporal, 1, 1, 1)), dim=1)
        grid_t, grid_h, grid_w = x.shape[1] // temporal, h // patch, w // patch
        x = x.reshape(1, grid_t, temporal, 3, grid_h // merge, merge, patch,
                      grid_w // merge, merge, patch)
        return x.permute(0, 1, 4, 7, 5, 8, 3, 2, 6, 9).reshape(
            grid_t * grid_h * grid_w, 3 * temporal * patch * patch)

    @torch.inference_mode()
    def answer(self, prefix, decoded=None):
        if decoded is not None:
            prefix = dict(prefix)
            prefix["pixel_values_videos"] = self.pack_pixels(torch.from_dlpack(decoded).to(DEVICE))
        generated = self.model.generate(**prefix, do_sample=False, max_new_tokens=8)
        return self.processor.batch_decode(
            generated[:, prefix["input_ids"].shape[1]:], skip_special_tokens=True
        )[0].strip()


def run_case(encoder, reader, video, question, choices):
    started = perf_counter()
    latent, indices = encoder.encode(video, question)
    encoded = perf_counter()
    prefix, selected = reader.prepare(video, question, choices, indices)
    answer = reader.answer(prefix, encoder.decode(latent)[selected])
    elapsed = perf_counter() - started
    return {
        "adapter_answer": answer,
        "original_answer": reader.answer(prefix),
        "representation_seconds": round(encoded - started, 3),
        "qa_seconds": round(elapsed, 3),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)
    for mode in ("encode", "qa"):
        command = subparsers.add_parser(mode)
        command.add_argument("--video", type=Path, required=True)
        command.add_argument("--question", required=True)
        if mode == "encode":
            command.add_argument("--output", type=Path, required=True)
        else:
            command.add_argument("--choice", action="append", required=True)
    demo = subparsers.add_parser("demo")
    demo.add_argument("--set", choices=("quick", "benchmark"), default="quick")
    demo.add_argument("--check", action="store_true", help="Check both predictions against the saved validation results.")
    args = parser.parse_args()
    if args.command in ("encode", "qa") and not args.video.is_file():
        parser.error(f"Video does not exist: {args.video}")
    if args.command == "qa" and len(args.choice) != 4:
        parser.error("Pass --choice exactly four times, in A–D order.")
    if args.command == "demo":
        manifest = json.loads((ROOT / "demo_cases.json").read_text())
        cases = {x["video_id"]: x for x in manifest["cases"]}
        ids = manifest["quick"] if args.set == "quick" else list(cases)
        paths = {v: ASSETS / "clips" / f"{v}.mp4" for v in ids}
        missing = [v for v in ids if not paths[v].is_file()]
        if missing:
            parser.error(f'Missing clips {missing}. Run .venv/bin/python setup_assets.py clips --demo-set {args.set}.')
    configure()
    encoder = Encoder()
    if args.command == "encode":
        started = perf_counter()
        latent, _ = encoder.encode(args.video, args.question)
        elapsed = perf_counter() - started
        tensor = torch.from_dlpack(latent).cpu().contiguous()
        args.output.parent.mkdir(parents=True, exist_ok=True)
        save_file({"video_latent": tensor}, str(args.output))
        print(json.dumps({"shape": list(tensor.shape), "dtype": "BF16", "payload_bytes": tensor.numel()*tensor.element_size(),
                          "file_bytes": args.output.stat().st_size, "representation_seconds": round(elapsed, 3)}))
        return
    reader = Reader()
    if args.command == "qa":
        print(json.dumps(run_case(encoder, reader, args.video, args.question, args.choice)))
        return
    passed = 0
    for video_id in ids:
        case = cases[video_id]
        result = run_case(encoder, reader, paths[video_id], case["question"], case["choices"])
        match = result["adapter_answer"] == case["expected_adapter"] and result["original_answer"] == case["expected_original"]
        passed += match
        print(json.dumps({
            "video_id": video_id, "question": case["question"], "choices": case["choices"], "target": case["answer"],
            "expected_adapter": case["expected_adapter"], "expected_original": case["expected_original"], **result,
        }), flush=True)
    print(f"Reproduced both saved predictions on {passed}/{len(ids)} clips.")
    if args.check and passed != len(ids):
        sys.exit(1)


if __name__ == "__main__":
    main()

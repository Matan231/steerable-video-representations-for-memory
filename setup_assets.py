"""Fetch the pinned model files and the clips used by the demo."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import tarfile
from tempfile import TemporaryDirectory
from urllib.request import urlopen

from huggingface_hub import snapshot_download
from imageio_ffmpeg import get_ffmpeg_exe
from remotezip import RemoteZip

ROOT = Path(__file__).resolve().parent
ASSETS = ROOT / "assets"
HANDOFF_NAME = "steerable-video-representations-for-memory"
RELEASE_URL = (
    f"https://github.com/Matan231/{HANDOFF_NAME}/releases/download/v0.2.0/{HANDOFF_NAME}.tar.gz"
)
GENCEPTION = "d5bf6bad6a781bbfb5edb1ac98b53feb2a8dcf5d"
WAN_CODE = "9737cba9c1c3c4d04b33fcad41c111989865d315"
WAN_WEIGHTS = "37ec512624d61f7aa208f7ea8140a131f93afc9a"
QWEN = "0c351dd01ed87e9c1b53cbc748cba10e6187ff3b"
CHARADES = (
    "https://ai2-public-datasets.s3-us-west-2.amazonaws.com/charades/"
    "Charades_v1_480.zip?versionId=2I0cX8bvsoqLbtsk6mi6Wrb0d0uV1H8E"
)


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def verify(path, expected):
    if digest(path) != expected:
        raise ValueError(f"SHA-256 mismatch for {path}")


def clone_source(url, revision, target):
    if target.exists():
        found = subprocess.check_output(["git", "-C", target, "rev-parse", "HEAD"], text=True).strip()
        if found != revision:
            raise ValueError(f"Unexpected source revision at {target}: {found}")
        return
    with TemporaryDirectory(dir=ASSETS, prefix=".source-") as directory:
        checkout = Path(directory) / "checkout"
        subprocess.run(["git", "init", "-q", checkout], check=True)
        subprocess.run(["git", "-C", checkout, "fetch", "-q", "--depth=1", url, revision], check=True)
        subprocess.run(["git", "-C", checkout, "checkout", "-q", "--detach", "FETCH_HEAD"], check=True)
        checkout.replace(target)


def fetch_genception():
    for entry in json.loads((ROOT / "upstream_assets.json").read_text()):
        path = ASSETS / entry["path"]
        path.parent.mkdir(parents=True, exist_ok=True)
        if not path.is_file():
            print(f"Downloading {path.name}", flush=True)
            with TemporaryDirectory(dir=path.parent, prefix=".download-") as directory:
                partial = Path(directory) / path.name
                with urlopen(entry["url"], timeout=120) as source, partial.open("wb") as target:
                    shutil.copyfileobj(source, target, length=4 * 1024 * 1024)
                verify(partial, entry["sha256"])
                partial.replace(path)
        elif path.stat().st_size != entry["bytes"]:
            raise ValueError(f"Unexpected size for {path}")


def fetch_adapters(profile):
    config_files = {"qa": ("adapter.json", "mask_adapter.json"),
                    "encoder": ("adapter.json",), "masking": ("mask_adapter.json",)}
    missing = []
    for config_file in config_files[profile]:
        config = json.loads((ROOT / config_file).read_text())
        path = ROOT / config["file"]
        if path.is_file():
            verify(path, config["sha256"])
        else:
            missing.append((path, config["sha256"]))
    if not missing:
        return
    print("Downloading trained weights from the release archive", flush=True)
    with TemporaryDirectory(dir=ROOT, prefix=".adapters-") as directory:
        bundle_path = Path(directory) / "handoff.tar.gz"
        with urlopen(RELEASE_URL, timeout=120) as source, bundle_path.open("wb") as target:
            shutil.copyfileobj(source, target)
        with tarfile.open(bundle_path) as bundle:
            for path, checksum in missing:
                partial = Path(directory) / path.name
                with bundle.extractfile(f"{HANDOFF_NAME}/{path.name}") as source, partial.open("wb") as target:
                    shutil.copyfileobj(source, target)
                verify(partial, checksum)
                partial.replace(path)


def fetch_clips(selection):
    masking = selection == "masking"
    manifest_name = "mask_demo_cases.json" if masking else "demo_cases.json"
    manifest = json.loads((ROOT / manifest_name).read_text())
    ids = manifest["quick"] if selection == "quick" else {row["video_id"] for row in manifest["cases"]}
    clips = ASSETS / ("mask_clips" if masking else "clips")
    clips.mkdir(parents=True, exist_ok=True)
    needed = [row for row in manifest["cases"] if row["video_id"] in ids and not (clips / (row["video_id"] + ".mp4")).is_file()]
    if not needed:
        return
    with RemoteZip(CHARADES, timeout=120) as archive, TemporaryDirectory(dir=clips, prefix=".clips-") as directory:
        for row in needed:
            video_id = row["video_id"]
            raw = Path(directory) / "source.mp4"
            with archive.open(f"Charades_v1_480/{video_id}.mp4") as source, raw.open("wb") as target:
                shutil.copyfileobj(source, target)
            verify(raw, row["source_sha256"])
            print(f"Preparing {video_id}", flush=True)
            partial = Path(directory) / "trimmed.mp4"
            start, end = row["source_start_sec"], row["source_end_sec"]
            subprocess.run([
                get_ffmpeg_exe(), "-y", "-loglevel", "error", "-ss", str(start), "-i", raw,
                "-t", str(end - start), "-an", "-c:v", "libx264", "-preset", "fast", "-crf", "18",
                "-pix_fmt", "yuv420p", "-movflags", "+faststart", partial,
            ], check=True)
            partial.replace(clips / f"{video_id}.mp4")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("profile", choices=("qa", "encoder", "masking", "clips"))
    parser.add_argument("--demo-set", choices=("quick", "benchmark", "masking"), default="quick")
    args = parser.parse_args()
    ASSETS.mkdir(exist_ok=True)
    if args.profile == "clips":
        fetch_clips(args.demo_set)
        return
    fetch_adapters(args.profile)
    clone_source("https://github.com/google-deepmind/representations4d.git", GENCEPTION, ASSETS / "representations4d")
    clone_source("https://github.com/Wan-Video/Wan2.1.git", WAN_CODE, ASSETS / "Wan2.1")
    fetch_genception()
    snapshot_download(
        "Wan-AI/Wan2.1-T2V-1.3B", revision=WAN_WEIGHTS, local_dir=ASSETS / "umt5",
        allow_patterns=["models_t5_umt5-xxl-enc-bf16.pth", "google/umt5-xxl/*"],
    )
    if args.profile == "qa":
        snapshot_download(
            "Qwen/Qwen3-VL-8B-Instruct", revision=QWEN, local_dir=ASSETS / "qwen",
            allow_patterns=["*.safetensors", "*.json", "*.txt", "*.jinja"],
        )
        fetch_clips(args.demo_set)
    if args.profile in {"qa", "masking"}:
        fetch_clips("masking")
    print("Setup complete.", flush=True)


if __name__ == "__main__":
    main()

"""Download the pretrained weights used by unified reconstruction and plane consolidation."""

import argparse
import hashlib
import os
import sys
import urllib.request
from pathlib import Path
from tempfile import NamedTemporaryFile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from scargs.config import LOFTR_SHA256, LOFTR_WEIGHTS


def download(url, destination, digest=None):
    def checksum(path):
        with path.open("rb") as stream:
            return hashlib.file_digest(stream, "sha256").hexdigest()

    if destination.is_file() and (digest is None or checksum(destination) == digest):
        return
    destination.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=destination.parent, delete=False) as stream:
        temporary = Path(stream.name)
    try:
        urllib.request.urlretrieve(url, temporary)
        if digest is not None and checksum(temporary) != digest:
            raise ValueError(f"Unexpected SHA-256 for {url}")
        temporary.replace(destination)
    finally:
        temporary.unlink(missing_ok=True)


def main(argv=None):
    argparse.ArgumentParser(description=__doc__).parse_args(argv)
    os.environ.setdefault("HF_HOME", str(ROOT / ".cache/huggingface"))
    os.environ.setdefault("HF_HUB_CACHE", str(Path(os.environ["HF_HOME"]) / "hub"))
    from huggingface_hub import hf_hub_download, snapshot_download

    model_dir = ROOT / ".cache/models"
    sam = model_dir / "sam2.1_hiera_small.pt"
    download(
        "https://dl.fbaipublicfiles.com/segment_anything_2/092824/sam2.1_hiera_small.pt",
        sam,
        "6d1aa6f30de5c92224f8172114de081d104bbd23dd9dc5c58996f0cad5dc4d38",
    )
    print(f"SAM 2 ready: {sam}", flush=True)
    siglip = snapshot_download(
        "google/siglip2-base-patch16-224",
        revision="75de2d55ec2d0b4efc50b3e9ad70dba96a7b2fa2",
        local_dir=model_dir / "siglip2-base-patch16-224",
        allow_patterns=["*.json", "*.safetensors", "*.model", "*.txt"],
    )
    print(f"SigLIP 2 ready: {siglip}", flush=True)
    clip = hf_hub_download(
        "laion/CLIP-ViT-B-16-laion2B-s34B-b88K",
        "open_clip_model.safetensors",
        revision="7288da5a0d6f0b51c4a2b27c624837a9236d0112",
        local_dir=ROOT / "checkpoints",
    )
    print(f"OpenCLIP ready: {clip}", flush=True)
    loftr = (
        ROOT / Path(os.environ.get("SCARGS_LOFTR_WEIGHTS", LOFTR_WEIGHTS)).expanduser()
    )
    download(
        "https://cmp.felk.cvut.cz/~mishkdmy/models/loftr_indoor_ds_new.ckpt",
        loftr,
        LOFTR_SHA256,
    )
    print(f"LoFTR ready: {loftr}", flush=True)


if __name__ == "__main__":
    main()

from pathlib import Path
import json
import os
import numpy as np
from PIL import Image
import torch
from torch import nn
from torch.nn import functional as F
from .config import ROOT


def configure_model_cache():
    os.environ.setdefault("HF_HOME", str(ROOT / ".cache/huggingface"))
    os.environ.setdefault("HF_HUB_CACHE", str(Path(os.environ["HF_HOME"]) / "hub"))
    os.environ.setdefault("TORCH_HOME", str(ROOT / ".cache/torch"))


class SemanticEncoder:
    def __init__(self, cfg, sam=True):
        configure_model_cache()
        from transformers import AutoConfig, AutoProcessor, SiglipModel, Siglip2Model

        self.cfg = cfg
        self.device = cfg.device
        model_path = str(ROOT / cfg.siglip_model) if (ROOT / cfg.siglip_model).exists() else cfg.siglip_model
        self.processor = AutoProcessor.from_pretrained(model_path, use_fast=False)
        # Fixed-resolution SigLIP 2 checkpoints use the SiglipModel architecture; NaFlex uses Siglip2Model.
        # Explicit classes also avoid AutoModel probing unrelated timm wrappers in Nerfstudio's environment.
        model_config = AutoConfig.from_pretrained(model_path)
        model_class = {"siglip": SiglipModel, "siglip2": Siglip2Model}.get(model_config.model_type)
        if model_class is None:
            raise ValueError("siglip_model must name a SigLIP/SigLIP 2 checkpoint")
        self.model = model_class.from_pretrained(model_path).to(self.device).eval()
        if sam:
            from sam2.build_sam import build_sam2
            from sam2.automatic_mask_generator import SAM2AutomaticMaskGenerator

            checkpoint = (
                Path(cfg.sam_checkpoint)
                if cfg.sam_checkpoint
                else ROOT / ".cache/models/sam2.1_hiera_small.pt"
            )
            if not checkpoint.is_absolute():
                checkpoint = ROOT / checkpoint
            if not checkpoint.exists():
                raise FileNotFoundError(f"SAM 2 checkpoint missing: {checkpoint}; run python scripts/download_models.py")
            model = build_sam2(
                cfg.sam_config, str(checkpoint), device=self.device, apply_postprocessing=False
            )
            self.sam = SAM2AutomaticMaskGenerator(
                model,
                points_per_side=24,
                points_per_batch=32,
                pred_iou_thresh=0.8,
                stability_score_thresh=0.9,
            )

    @torch.inference_mode()
    def image_features(self, images):
        result = []
        for offset in range(0, len(images), 16):
            inputs = self.processor(images=images[offset : offset + 16], return_tensors="pt").to(self.device)
            features = self.model.get_image_features(**inputs)
            result.append(F.normalize(features, dim=-1).cpu())
        return torch.cat(result).numpy() if result else np.zeros((0, 768), np.float32)

    @torch.inference_mode()
    def text_features(self, text):
        inputs = self.processor(
            text=text, padding="max_length", truncation=True, max_length=64, return_tensors="pt"
        ).to(self.device)
        return F.normalize(self.model.get_text_features(**inputs), dim=-1)

    @torch.inference_mode()
    def extract(self, image):
        array = np.asarray(image)
        masks = self.sam.generate(array)
        # Coarse regions first, small part masks last, so fine masks win overlaps.
        masks = sorted(
            (m for m in masks if m["area"] >= self.cfg.min_candidate_pixels),
            key=lambda m: m["area"],
            reverse=True,
        )
        ids = np.full(array.shape[:2], -1, np.int32)
        crops = []
        for i, mask in enumerate(masks):
            x, y, w, h = [int(v) for v in mask["bbox"]]
            crops.append(image.crop((x, y, x + w, y + h)))
            ids[mask["segmentation"]] = i
        self.last_masks = np.stack([m["segmentation"] for m in masks]) if masks else np.zeros((0, *ids.shape), bool)
        return ids, self.image_features(crops)


class VQCompressor(nn.Module):
    def __init__(self, latent=6, codes=128, mode="vq"):
        super().__init__()
        self.mode = mode
        self.encoder = nn.Sequential(nn.Linear(768, 256), nn.SiLU(), nn.Linear(256, latent))
        self.decoder = nn.Sequential(nn.Linear(latent, 256), nn.SiLU(), nn.Linear(256, 768))
        self.codebook = nn.Embedding(codes, latent)

    def encode(self, features):
        if self.mode == "none":
            return features
        z = self.encoder(features)
        if self.mode == "continuous":
            return z
        ids = torch.cdist(z, self.codebook.weight).argmin(-1)
        return self.codebook(ids)

    def forward(self, x):
        z = self.encoder(x)
        if self.mode == "vq":
            ids = torch.cdist(z, self.codebook.weight).argmin(-1)
            q = self.codebook(ids)
            penalty = (q - z.detach()).square().mean() + 0.25 * (z - q.detach()).square().mean()
            quantized = z + (q - z).detach()
        else:
            quantized, penalty = z, z.sum() * 0
        reconstructed = self.decoder(quantized)
        return F.mse_loss(reconstructed, x) + penalty


class PaperVQCompressor(VQCompressor):
    """VQ-VAE with the manuscript's per-vector L2-squared objective.

    Kept separate to avoid changing legacy caches and experiment reproducibility.
    Architecture, codebook size and beta are explicit caller-supplied parameters.
    """

    def __init__(self, latent, codes, beta):
        super().__init__(latent=latent, codes=codes, mode="vq")
        self.beta = beta

    def forward(self, x):
        from .paper_literal import vq_objective

        z = self.encoder(x)
        ids = torch.cdist(z, self.codebook.weight).argmin(-1)
        code = self.codebook(ids)
        quantized = z + (code-z).detach()
        return vq_objective(x, self.decoder(quantized), z, code, self.beta)


def cache_signature(cfg, pair):
    signature = {
        "data": pair.data_fingerprint,
        "split": cfg.holdout_every,
        "downscale": cfg.downscale,
        "siglip": cfg.siglip_model,
        "sam_config": cfg.sam_config,
        "sam_checkpoint": cfg.sam_checkpoint,
        "latent": cfg.latent_dim,
        "codes": cfg.codebook_size,
        "compression": cfg.compression,
        "seed": cfg.seed,
        "vq_steps": cfg.vq_steps,
    }
    if cfg.implementation == "paper_strict":
        signature["vq_objective"] = "per_vector_squared_l2_beta_0.25"
    return signature


def validate_cache(cfg, pair):
    manifest = cfg.cache_path() / "manifest.json"
    if not manifest.exists() or json.loads(manifest.read_text()) != cache_signature(cfg, pair):
        raise RuntimeError("Semantic cache is missing or stale for this pair/config; run scargs prepare.")


def prepare(cfg, pair):
    if cfg.mode != "paper":
        raise ValueError("Semantic preparation is for paper mode; diagnostic mode explicitly bypasses it.")
    cache = cfg.cache_path()
    for d in ("raw", "features"):
        (cache / d).mkdir(parents=True, exist_ok=True)
    signature = cache_signature(cfg, pair)
    raw_signature = cache / "raw_signature.json"
    # Fail stale caches rather than silently reuse different images/models.
    if raw_signature.exists() and json.loads(raw_signature.read_text()) != signature:
        raise RuntimeError("Cache config changed. Select a fresh cache directory.")
    raw_signature.write_text(json.dumps(signature, indent=2))
    encoder = SemanticEncoder(cfg)
    all_features = []
    for i, f in enumerate(pair.selected()):
        path = cache / "raw" / f"{f.key}.npz"
        if not path.exists():
            image = Image.fromarray(np.uint8(pair.read(f.key)["rgb"] * 255))
            ids, features = encoder.extract(image)
            np.savez_compressed(path, mask_ids=ids, raw_features=features, full_masks=encoder.last_masks)
        raw = np.load(path)
        all_features.append(raw["raw_features"])
        print(
            f"semantic {i + 1}/{len(pair.selected())}: {f.key}, masks={len(raw['raw_features'])}", flush=True
        )
    del encoder
    torch.cuda.empty_cache()
    features = torch.as_tensor(np.concatenate(all_features), dtype=torch.float32, device=cfg.device)
    if not len(features):
        raise RuntimeError("SAM produced no usable masks")
    torch.manual_seed(cfg.seed)
    compressor = (PaperVQCompressor(cfg.latent_dim, cfg.codebook_size, .25)
                  if cfg.implementation == "paper_strict" else
                  VQCompressor(cfg.latent_dim, cfg.codebook_size, cfg.compression)).to(cfg.device)
    optimizer = torch.optim.Adam(compressor.parameters(), lr=1e-3)
    if cfg.compression != "none":
        # Initialize codes on actual latent observations to reduce early dead codes.
        with torch.no_grad():
            z = compressor.encoder(features)
            compressor.codebook.weight.copy_(z[torch.randint(len(z), (cfg.codebook_size,), device=z.device)])
        for step in range(cfg.vq_steps):
            batch = features[
                torch.randint(len(features), (min(1024, len(features)),), device=features.device)
            ]
            loss = compressor(batch)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            if step % 200 == 0:
                print(f"VQ {step}/{cfg.vq_steps}: loss={loss.item():.6f}", flush=True)
    torch.save({"state_dict": compressor.cpu().state_dict(), "signature": signature}, cache / "compressor.pt")
    compressor.to(cfg.device).eval()
    for f in pair.selected():
        raw = np.load(cache / "raw" / f"{f.key}.npz")
        with torch.no_grad():
            low = compressor.encode(torch.as_tensor(raw["raw_features"], device=cfg.device)).cpu().numpy()
        np.savez_compressed(cache / "features" / f"{f.key}.npz", mask_ids=raw["mask_ids"], features=low)
    (cache / "manifest.json").write_text(json.dumps(signature, indent=2))


def load_compressor(cfg):
    model = (PaperVQCompressor(cfg.latent_dim, cfg.codebook_size, .25)
             if cfg.implementation == "paper_strict" else
             VQCompressor(cfg.latent_dim, cfg.codebook_size, cfg.compression)).to(cfg.device)
    ckpt = torch.load(cfg.cache_path() / "compressor.pt", map_location=cfg.device, weights_only=False)
    model.load_state_dict(ckpt["state_dict"])
    if cfg.implementation == "paper_strict":
        del model.decoder  # Inference retains only encoder/codebook; query compressed features.
    return model.eval()

import argparse
import sys
from dataclasses import asdict
import json
from pathlib import Path
import runpy
import time
import os
import numpy as np
from PIL import Image
import torch
from .config import ROOT, SCARConfig
from .data import ScenePair, audit
from .semantics import prepare, configure_model_cache
from .system import SCARSystem, save_checkpoint, restore_checkpoint, normalize_checkpoint
from .export import export_model, query, contact_trajectory


def load_model(cfg, pair, checkpoint):
    ckpt = normalize_checkpoint(torch.load(checkpoint, map_location="cpu", weights_only=False))
    return model_from_state(cfg, pair, ckpt["system"])


def model_from_state(cfg, pair, state):
    # Allocate from checkpoint attributes, without rebuilding the RGB-D initialization clouds.
    clouds = []
    for i in (0, 1):
        prefix = f"banks.{i}."
        clouds.append(
            {
                "xyz": state[prefix + "params.means"].numpy(),
                "rgb": state[prefix + "params.colors"].sigmoid().numpy(),
                "features": state[prefix + "params.features"].numpy(),
                "source_ids": state[prefix + "source_ids"].numpy(),
            }
        )
    system = SCARSystem(cfg, pair, clouds)
    system.load_state_dict(state)
    return system


def train(cfg, pair, resume=None, steps=None):
    from torch.utils.tensorboard import SummaryWriter

    output = cfg.output_path()
    if cfg.implementation == "paper_strict" and resume is None and (output / "checkpoints/latest.pt").exists():
        raise ValueError("Existing strict run: use --resume or a distinct output directory")
    output.mkdir(parents=True, exist_ok=True)
    (output / "resolved_config.json").write_text(json.dumps(asdict(cfg), indent=2))
    system = load_model(cfg, pair, resume) if resume else SCARSystem(cfg, pair)
    opts = restore_checkpoint(resume, system) if resume else system.make_optimizers()
    writer = SummaryWriter(str(output / "tensorboard"))
    start = int(system.completed_step) + 1
    stop = min(cfg.total_steps, start + steps) if steps else cfg.total_steps
    begin = time.monotonic()
    torch.cuda.reset_peak_memory_stats(system.device)
    try:
        for step in range(start, stop):
            for opt in opts.values():
                opt.zero_grad(set_to_none=True)
            pred, losses, info = system.training_loss(step, pair, opts)
            total = sum(losses.values())
            if not torch.isfinite(total):
                raise RuntimeError(f"Non-finite loss at {step} ({info['stage']})")
            total.backward()
            for opt in opts.values():
                opt.step()
            system.after_step(step, opts)
            record = {
                "step": step,
                **info,
                **{k: float(v.detach()) for k, v in losses.items()},
                "total": float(total.detach()),
            }
            with (output / "metrics.jsonl").open("a") as f:
                f.write(json.dumps(record) + "\n")
            for k, v in losses.items():
                writer.add_scalar(f"loss/{k}", v.detach(), step)
            if step % 10 == 0 or step + 1 == stop:
                print(
                    f"step={step} stage={info['stage']} loss={total.item():.6f} gaussians={info['gaussians']}",
                    flush=True,
                )
            if cfg.implementation in {"paper_v2", "paper_strict"} and cfg.stage_at(step + 1)[0] != info["stage"]:
                save_checkpoint(output / "checkpoints" / f"{info['stage']}_complete.pt", system, opts)
            if (step + 1) % cfg.checkpoint_every == 0 or step + 1 == stop:
                save_checkpoint(output / "checkpoints/latest.pt", system, opts)
    finally:
        writer.close()
    export_model(system, output / "export")
    (output / "run_summary.json").write_text(
        json.dumps(
            {
                "completed_steps": stop,
                "configured_steps": cfg.total_steps,
                "mode": cfg.mode,
                "vlm_enabled": cfg.use_vlm,
                "compression": cfg.compression,
                "cross_augmentation": cfg.cross_augmentation,
                "elapsed_seconds": time.monotonic() - begin,
                "peak_vram_gb": torch.cuda.max_memory_allocated(system.device) / 1e9,
                "all_stages_complete": stop == cfg.total_steps,
            },
            indent=2,
        )
    )
    return system


def main():
    if len(sys.argv) > 1 and sys.argv[1] == "pipeline":
        from .pipeline import main as run_pipeline
        sys.argv.pop(1)
        return run_pipeline()
    parser = argparse.ArgumentParser(description="Independent scene-level SCAR-GS implementation")
    parser.add_argument(
        "command",
        choices=[
            "pipeline",
            "audit",
            "prepare",
            "train",
            "evaluate",
            "render",
            "animate",
            "export",
            "query",
            "trajectory",
            "download-models",
            "check-gemini",
        ],
    )
    parser.add_argument("--config", type=Path, default=ROOT / "configs/paper_strict_fridge.yaml")
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--resume", type=Path)
    parser.add_argument(
        "--steps", type=int, help="Limit work this invocation; does not change stage boundaries"
    )
    parser.add_argument("--text", default="the refrigerator door")
    parser.add_argument("--part-id", type=int, default=0)
    parser.add_argument("--point", type=float, nargs=3)
    parser.add_argument("--frame", type=int, default=0)
    parser.add_argument("--lpips", action="store_true")
    args = parser.parse_args()
    configure_model_cache()
    os.environ.setdefault("TORCH_EXTENSIONS_DIR", str(ROOT / ".cache/torch_extensions"))
    os.environ.setdefault("MAX_JOBS", "4")
    torch.set_num_threads(4)
    if args.command == "download-models":
        runpy.run_path(str(ROOT / "scripts/download_models.py"))["main"]([])
        return
    cfg = SCARConfig.load(args.config)
    if args.command == "check-gemini":
        from .vlm import GeminiVerifier, read_api_key

        read_api_key()  # presence only; never print it
        rgb = np.full((128, 128, 3), 255, dtype=np.uint8)
        rgb[32:96, 32:96] = [40, 100, 180]
        # A live connectivity check uses generated pixels and never reads scene data.
        result = GeminiVerifier(cfg.vlm_model).verify(rgb, rgb)
        report = {"credential_available": True, "input": "synthetic", "same_image_probe": result}
        print(json.dumps(report, indent=2))
        return
    pair = ScenePair(cfg)
    output = cfg.output_path()
    output.mkdir(parents=True, exist_ok=True)
    if args.command == "audit":
        report = audit(pair)
        (output / "data_audit.json").write_text(json.dumps(report, indent=2))
        print(json.dumps(report, indent=2))
    elif args.command == "prepare":
        prepare(cfg, pair)
    elif args.command == "train":
        train(cfg, pair, args.resume, args.steps)
    else:
        checkpoint = args.checkpoint or output / "checkpoints/latest.pt"
        system = load_model(cfg, pair, checkpoint)
        if args.command == "evaluate":
            from .evaluation import evaluate

            report = evaluate(system, pair, args.lpips)
            (output / "evaluation.json").write_text(json.dumps(report, indent=2))
            print(json.dumps(report, indent=2))
        elif args.command == "export":
            export_model(system, output / "export")
        elif args.command == "query":
            result = query(system, args.text)
            (output / "query.json").write_text(json.dumps(result, indent=2))
            print(json.dumps(result, indent=2))
        elif args.command == "trajectory":
            if args.point is None:
                parser.error("trajectory requires --point X Y Z in the initial world frame")
            result = contact_trajectory(system, args.part_id, args.point)
            (output / "trajectory.json").write_text(json.dumps(result, indent=2))
        elif args.command == "render":
            from .diagnostics import motion_image, axis_overlay

            dest = output / "renders"
            dest.mkdir(exist_ok=True)
            for f in pair.selected("eval"):
                pred = system.render_frame(f)
                rgb = pred["rgb"].clamp(0, 1).cpu().numpy()
                gt = pair.read(f.key)["rgb"]
                Image.fromarray(np.uint8(np.concatenate((gt, rgb), 1) * 255)).save(dest / f"{f.key}.png")
                np.save(dest / f"{f.key}_depth.npy", pred["depth"].cpu().numpy())
                if system.candidates_ready:
                    Image.fromarray(np.uint8(motion_image(system, f) * 255)).save(
                        dest / f"{f.key}_motion.png"
                    )
                if system.joints_ready:
                    centers = {
                        c["id"]: system.banks[0].xyz[system.banks[0].parts == c["id"]].mean(0).tolist()
                        for c in system.candidates
                    }
                    axis_overlay(rgb, system.joints.export(), f, centers).save(dest / f"{f.key}_axes.png")
        elif args.command == "animate":
            import imageio.v2 as imageio

            if not system.joints_ready:
                raise RuntimeError("Animation requires estimated joints")
            f = pair.selected("eval", 1)[args.frame]
            with imageio.get_writer(output / "animation.mp4", fps=24, macro_block_size=2) as writer:
                for t in np.linspace(0, 1, 60):
                    rgb = system.render_frame(f, float(t))["rgb"].clamp(0, 1).cpu().numpy()
                    writer.append_data(np.uint8(rgb * 255))


if __name__ == "__main__":
    main()

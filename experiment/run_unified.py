"""Train or resume one input with the exact same semantic method and budget as every other input."""

import argparse
import json
import os
import subprocess
import sys
from dataclasses import asdict

from scargs.config import ROOT, SCENES, SCARConfig
from scargs.pipeline import fingerprint, validated_root, write_json
from scargs.plane_consolidation import TRAINING, output_root


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scene", choices=SCENES)
    parser.add_argument("--stop-after", choices=TRAINING, default="physical")
    parser.add_argument(
        "--dataset",
        default=os.environ.get("SCARGS_DATASET"),
        help="Dataset root (overrides the shared YAML)",
    )
    parser.add_argument(
        "--output-root",
        type=output_root,
        default=ROOT / "outputs",
        help="Parent directory for the unified runs and their configurations",
    )
    args = parser.parse_args()
    # Discard scene-specific YAML settings; use only the path of its observation pair.
    input_pair = SCARConfig.load(ROOT / f"configs/paper_strict_{args.scene}.yaml")
    config = asdict(SCARConfig.load(ROOT / "configs/paper_strict_set3_all.yaml"))
    if args.dataset:
        config["dataset"] = args.dataset
    common = {
        key: value
        for key, value in config.items()
        if key not in {"initial", "target", "output", "cache"}
    }
    config.update(initial=input_pair.initial, target=input_pair.target)
    folder = validated_root(args.output_root / f"{args.scene}_unified")
    config.update(output=str(folder / "reference"), cache=str(folder / "semantics"))
    path = folder.parent / "unified_configs" / f"{args.scene}.json"
    if path.exists():
        # JSON arrays represent both lists and tuples in the dataclass.
        if fingerprint(json.loads(path.read_text())) != fingerprint(config):
            raise ValueError(f"Configuration changed for existing run: {path}")
    else:
        write_json(path, config)
    print(f"{input_pair.target}: common config {fingerprint(common)}", flush=True)
    command = [
        sys.executable,
        str(ROOT / "scripts/run_main_pipeline.py"),
        "--scene",
        args.scene,
        "--config",
        str(path),
        "--semantic-frontend",
        "--run-dir",
        str(folder),
    ]
    if (folder / "pipeline.json").is_file():
        command.append("--resume")
    command.extend(["--stop-after", args.stop_after])
    subprocess.run(command, check=True)


if __name__ == "__main__":
    main()

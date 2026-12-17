from dataclasses import asdict, dataclass, field, fields
from pathlib import Path
import hashlib
import json
import yaml

ROOT = Path(__file__).resolve().parents[2]
LOFTR_WEIGHTS = ROOT / '.cache/models/loftr_indoor_ds_new.ckpt'
LOFTR_SHA256 = 'be9ff88b323ec27889114719f668ae41aff7034b56a4c4acbd46b8b180b87ed3'
SCENES = ('fridge', 'oven', 'cabinet', 'all', 'set2_all', 'set3_all')


@dataclass
class SCARConfig:
    dataset: str = "../dataset"
    initial: str = "init"
    target: str = "set1/fridge"
    output: str = "outputs/fridge"
    cache: str = "cache/fridge"
    mode: str = "paper"
    implementation: str = "legacy"
    dq_rotation_threshold_deg: float = 1.0
    seed: int = 42
    device: str = "cuda:0"
    downscale: int = 4
    holdout_every: int = 8
    depth_scale: float = 0.001
    depth_kind: str = "z"
    near: float = 0.1
    far: float = 20.0
    voxel_size: float = 0.025
    max_points: int = 120000
    max_joints: int = 32
    latent_dim: int = 6
    codebook_size: int = 128
    compression: str = "vq"
    vq_steps: int = 2000
    sam_checkpoint: str = ""
    sam_config: str = "configs/sam2.1/sam2.1_hiera_s.yaml"
    siglip_model: str = "google/siglip2-base-patch16-224"
    vlm_model: str = "gemini-2.5-flash"
    use_vlm: bool = True
    candidate_mode: str = "semantic"
    grounding_vote_fraction: float = 0.5
    grounding_component_filter: bool = False
    cross_augmentation: bool = True
    semantic_similarity: float = 0.8
    vlm_similarity: float = 0.1
    normal_angle_deg: float = 25.0
    change_fraction: float = 0.15
    min_candidate_pixels: int = 50
    min_candidate_views: int = 2
    spatial_link: float = 0.2
    mobility_threshold: float = 0.5
    static_threshold: float = 0.1
    min_part_points: int = 30
    geometry_points: int = 2048
    chamfer_chunk: int = 512
    geometry_lr: float = 0.003
    mobility_lr: float = 0.1
    joint_lr: float = 0.005
    rgb_weight: float = 1.0
    depth_weight: float = 1.0
    semantic_weight: float = 0.1
    geometry_weight: float = 1.0
    refine_geometry_weight: float = 0.0
    mobility_reg: float = 0.001
    ssim_weight: float = 0.2
    stages: dict = field(
        default_factory=lambda: {
            "reconstruct": 5000,
            "mobility": 500,
            "mobility_render": 1000,
            "joint_refine": 3000,
        }
    )
    axis_steps: int = 300
    axis_angles_deg: tuple = (-60.0, 60.0)
    densify_every: int = 200
    densify_until: int = 4000
    densify_grad: float = 0.001
    max_gaussians: int = 250000
    checkpoint_every: int = 500
    diagnostic_ids: tuple = ()

    def validate(self):
        if self.implementation not in {"legacy", "paper_v2", "paper_strict"}:
            raise ValueError("Unknown implementation")
        if self.implementation in {"paper_v2", "paper_strict"} and self.candidate_mode != "object_semantic":
            raise ValueError("paper_v2 requires object-level semantic proposals")
        if self.candidate_mode not in {"semantic", "grounded", "object_semantic"}:
            raise ValueError("Unknown candidate mode")
        if self.candidate_mode == "grounded" and not self.use_vlm:
            raise ValueError("Grounded candidates require VLM verification")
        if not 0 < self.grounding_vote_fraction <= 1:
            raise ValueError("Invalid grounding vote fraction")
        if self.mode not in {"paper", "diagnostic"}:
            raise ValueError("mode must be paper or diagnostic")
        if self.mode == "paper" and self.diagnostic_ids:
            raise ValueError("GT candidate IDs are forbidden in paper mode")
        if self.mode == "paper" and self.use_vlm and not self.vlm_model:
            # Validate the model lazily at the actual VLM stage, not for data inspection.
            pass
        if self.compression not in {"vq", "continuous", "none"}:
            raise ValueError("Unknown compression ablation")
        if self.depth_kind not in {"z", "range"}:
            raise ValueError("depth_kind must be z or range")
        if self.downscale < 1 or self.max_joints < 1 or self.holdout_every < 2:
            raise ValueError("Invalid image scale, joint count, or holdout interval")
        expected = (["reconstruct", "reference", "mobility", "joint_refine"]
                    if self.implementation == "paper_strict" else
                    ["reconstruct", "mobility", "mobility_render", "joint_refine"])
        if list(self.stages) != expected:
            raise ValueError(f"Stages must be {expected}, in order")
        if self.implementation == "paper_strict":
            if self.static_threshold != .1 or self.mobility_threshold != .1:
                raise ValueError("Strict mode requires static and mobility thresholds of 0.1")
            if self.compression != "vq" or not self.cross_augmentation or self.refine_geometry_weight != 0:
                raise ValueError("Strict mode requires VQ, cross augmentation, and RGB-D-only final loss")
        if any(n < 1 for n in self.stages.values()):
            raise ValueError("Every stage must have at least one step")
        return self

    def path(self, name):
        p = Path(getattr(self, name)).expanduser()
        return p.resolve() if p.is_absolute() else (ROOT / p).resolve()

    def output_path(self):
        p = self.path("output")
        if not p.is_relative_to(ROOT):
            raise ValueError("All generated output must stay inside scargs/")
        return p

    def cache_path(self):
        p = self.path("cache")
        if not p.is_relative_to(ROOT):
            raise ValueError("All generated cache must stay inside scargs/")
        return p

    @property
    def feature_dim(self):
        return 768 if self.compression == "none" else self.latent_dim

    @property
    def total_steps(self):
        return sum(self.stages.values())

    def stage_at(self, step):
        offset = 0
        for stage, count in self.stages.items():
            if step < offset + count:
                return stage, step - offset
            offset += count
        return "complete", 0

    def fingerprint(self):
        d = asdict(self)
        for key in ["output", "device", "checkpoint_every"]:
            d.pop(key)
        if d["implementation"] == "legacy" and d["dq_rotation_threshold_deg"] == 1.0:
            d.pop("implementation")
            d.pop("dq_rotation_threshold_deg")
        if not d["grounding_component_filter"]:
            d.pop("grounding_component_filter")
        # Preserve fingerprints of existing runs when optional grounding is disabled.
        if d["candidate_mode"] == "semantic" and d["grounding_vote_fraction"] == 0.5:
            d.pop("candidate_mode")
            d.pop("grounding_vote_fraction")
        return hashlib.sha256(json.dumps(d, sort_keys=True).encode()).hexdigest()

    @classmethod
    def load(cls, path):
        d = yaml.safe_load(Path(path).read_text()) or {}
        unknown = set(d) - {f.name for f in fields(cls)}
        if unknown:
            raise ValueError(f"Unknown config fields: {unknown}")
        return cls(**d).validate()

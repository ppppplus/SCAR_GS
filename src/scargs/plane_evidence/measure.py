"""Measure the training-view evidence required for terminal plane consolidation."""

import json
import multiprocessing
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2
import torch

from scargs.pipeline import sha256

from .camera_folds import measure
from .classical_matches import (
    AnchorDistance,
    LineSupport,
    LineTexture,
    MixedRigid,
    RepeatedEndpoints,
    RigidGraph,
)
from .depth_geometry import NativeCoverage, RadialRelief
from .learned_features import FullFrameFeatures, NativeTiles, Similarity, Strips
from .local_features import FourViews, GuidedFaces, LocalPatches
from .loftr import DepthMaskedViews, ImagePairs, MemberViews
from .plane_fit import BalancedPose, MaterialPlane, StablePose
from .relief_pose import (
    GuidedRelief,
    LocalNormalEdges,
    PooledPose,
    ReliefCompatibility,
    TextureSeedDepth,
)


class MaterialRequired(Exception):
    pass


def require_material(*_):
    raise MaterialRequired


def measure_fresh(prefix, destination):
    with TemporaryDirectory(prefix=".evidence-", dir=destination.parent) as tmp:
        return measure_evidence(prefix, Path(tmp))


def measure_evidence(prefix, intermediate):

    def run(name, evidence=None, *, controls_only=False, cv_threads=1):
        output = intermediate / (name + ".json")

        def child():
            cv2.setNumThreads(cv_threads)
            torch.manual_seed(42)
            print(prefix.name, name, flush=True)
            try:
                if evidence is None:
                    measured = measure(prefix, require_material)
                else:
                    callback = (lambda *_: {}) if controls_only else evidence.compare
                    measured = measure(prefix, callback, evidence.prepare)
                    if isinstance(evidence, MemberViews):
                        measured["observations"] = evidence.observations
                    if isinstance(evidence, DepthMaskedViews):
                        measured["masks"] = evidence.mask_records
            except MaterialRequired:
                measured = None
            with output.open("x") as stream:
                json.dump(measured, stream, allow_nan=False, separators=(",", ":"))
                stream.write("\n")

        worker = multiprocessing.get_context("fork").Process(target=child)
        worker.start()
        worker.join()
        if worker.exitcode:
            raise RuntimeError(f"{name} failed for {prefix.name} ({worker.exitcode})")
        return json.loads(output.read_text())

    isolated = run("groups")
    if isolated is not None:
        return isolated

    # The plane rule uses only the native same-state controls and camera
    # provenance, which NativeCoverage.prepare computes without cross-state fits.
    native = run("native", NativeCoverage({}), controls_only=True, cv_threads=0)
    guided = run("face_guided", GuidedFaces(), cv_threads=2)
    repeated = run("repeated", RepeatedEndpoints(guided, native), cv_threads=2)
    anchor = run("anchor", AnchorDistance(guided, repeated), cv_threads=2)
    graph = run(
        "graph",
        RigidGraph(
            dict(
                sift=repeated,
                akaze=run("four_views", FourViews()),
                patch=run("local_patch", LocalPatches()),
            )
        ),
    )
    line_texture = LineTexture()
    line_texture.lines = run("line_support", LineSupport())
    line = run("line", line_texture)
    relief = run("relief", RadialRelief())
    mixed = run(
        "mixed", MixedRigid(dict(graph=graph, anchor=anchor, line=line, relief=relief))
    )
    matches = run("relief_compatibility", ReliefCompatibility(relief))
    seeds = run(
        "texture_seeds",
        TextureSeedDepth(dict(matches=matches, relief=relief, texture=guided)),
    )
    guided_relief = run(
        "guided_relief", GuidedRelief(dict(matches=matches, relief=relief, seeds=seeds))
    )
    edge = run(
        "edge", LocalNormalEdges(dict(matches=matches, relief=relief, seeds=seeds))
    )
    pooled = run(
        "pooled",
        PooledPose(
            dict(mix=mixed, edge=edge, guided=guided_relief, seeds=seeds, relief=relief)
        ),
    )

    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    tiles = run("native_tiles", NativeTiles())
    similarity = run("similarity", Similarity(tiles))
    sam = run("sam", FullFrameFeatures(similarity))
    strips = run("strips", Strips(sam))
    loftr = run("loftr", ImagePairs())
    regional = run("regional", MemberViews())
    masked = run("masked", DepthMaskedViews())
    sources = dict(
        pooled=pooled,
        sam=sam,
        strips=strips,
        loftr=loftr,
        regional=regional,
        masked=masked,
    )
    balanced = run("balanced", BalancedPose(native, sources))
    stable = run("stable", StablePose(native, balanced))
    plane = run("material_plane", MaterialPlane(native, stable, balanced))
    plane["material_evidence_sha256"] = {
        path.stem: sha256(path) for path in sorted(intermediate.glob("*.json"))
    }
    return plane


if __name__ == "__main__":
    prefix, destination = (Path(argument).resolve() for argument in sys.argv[1:])
    torch.set_num_threads(1)
    result = measure_fresh(prefix, destination)
    with destination.open("x") as stream:
        json.dump(result, stream, indent=2, allow_nan=False)
        stream.write("\n")

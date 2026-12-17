from types import SimpleNamespace
import json
import numpy as np
import pytest
import torch
from scargs.config import SCARConfig
from scargs.data import backproject
from scargs.gaussians import GaussianBank
from scargs.geometry import DQJoints, make_dq
from scargs.system import SCARSystem, save_checkpoint, restore_checkpoint
from scargs.vlm import GeminiVerifier, read_api_key


def cloud(n=8):
    rng = np.random.default_rng(1)
    return {
        "xyz": rng.random((n, 3)).astype(np.float32),
        "rgb": rng.random((n, 3)).astype(np.float32),
        "features": np.zeros((n, 6), np.float32),
        "source_ids": np.arange(n),
    }


def test_camera_backprojection():
    depth = np.ones((2, 2), np.float32) * 2
    K = np.array([[2, 0, 0], [0, 2, 0], [0, 0, 1]])
    xyz, mask = backproject(depth, K, np.eye(4))
    assert np.allclose(xyz[1, 1], [1, 1, 2])


def test_attribute_and_optimizer_state_survive_reindex_and_append():
    bank = GaussianBank(cloud())
    opt = torch.optim.Adam(bank.parameters(), lr=0.01)
    sum(p.square().sum() for p in bank.parameters()).backward()
    opt.step()
    old_xyz = bank.xyz.detach().clone()
    old_avg = opt.state[bank.xyz]["exp_avg"].clone()
    ids = torch.tensor([1, 3, 5, 7, 1])
    bank.reindex(ids, [opt])
    assert torch.equal(bank.xyz, old_xyz[ids])
    assert torch.equal(opt.state[bank.xyz]["exp_avg"], old_avg[ids])
    assert bank.source_ids.tolist() == [1, 3, 5, 7, 1]
    other = GaussianBank(cloud())
    bank.append(other, torch.arange(8) < 2, [opt])
    assert len(bank.xyz) == 7 and len(bank.parts) == 7
    assert opt.state[bank.xyz]["exp_avg"][-2:].abs().sum() == 0
    assert any(p is bank.xyz for p in opt.param_groups[0]["params"])


def test_two_joints_leave_static_points_untouched():
    bank = GaussianBank(cloud())
    bank.parts[:2] = 0
    bank.parts[2:4] = 1
    bank.params["mobility"].data.fill_(10)
    joints = DQJoints(2)
    with torch.no_grad():
        joints.active[:] = True
        joints.types[:] = 0
        for i, t in enumerate([torch.tensor([1.0, 0.0, 0.0]), torch.tensor([0.0, 2.0, 0.0])]):
            q, d = make_dq(torch.tensor([1.0, 0.0, 0.0, 0.0]), t)
            joints.real[i].copy_(q)
            joints.dual[i].copy_(d)
    moved = bank.render_attributes(joints, 1.0)["means"]
    assert torch.allclose(moved[:2], bank.xyz[:2] + torch.tensor([1.0, 0.0, 0.0]))
    assert torch.allclose(moved[2:4], bank.xyz[2:4] + torch.tensor([0.0, 2.0, 0.0]))
    assert torch.equal(moved[4:], bank.xyz[4:])


def test_checkpoint_restores_dynamic_shapes_and_stage(tmp_path):
    cfg = SCARConfig(mode="diagnostic", device="cpu")
    pair = SimpleNamespace(data_fingerprint="test")
    model = SCARSystem(cfg, pair, [cloud(), cloud()])
    opts = model.make_optimizers()
    model.banks[0].reindex(torch.tensor([0, 1, 2, 3, 4, 1]), list(opts.values()))
    model.candidates = [{"id": 0}]
    model.candidates_ready.fill_(True)
    model.background_completed.fill_(True)
    model.completed_step.fill_(123)
    path = tmp_path / "state.pt"
    save_checkpoint(path, model, opts)
    other = SCARSystem(cfg, pair, [cloud(), cloud()])
    restored = restore_checkpoint(path, other)
    assert len(other.banks[0].xyz) == 6
    assert other.completed_step == 123 and other.background_completed
    assert other.candidates == [{"id": 0}]
    assert (
        restored["gaussians"].param_groups[0]["params"][0].shape
        == opts["gaussians"].param_groups[0]["params"][0].shape
    )


def test_paper_mode_rejects_gt_ids():
    with pytest.raises(ValueError):
        SCARConfig(mode="paper", diagnostic_ids=(5,)).validate()


def test_output_must_stay_in_new_directory():
    with pytest.raises(ValueError):
        SCARConfig(output="../SCAR_GS").output_path()


def test_secret_only_in_request_header_and_never_cached(tmp_path, monkeypatch):
    secret = "synthetic-test-credential-DO-NOT-PERSIST"
    monkeypatch.setenv("GOOGLE_API_KEY", secret)
    import scargs.vlm as vlm

    class Response:
        def __enter__(self):
            return self

        def __exit__(self, *args):
            pass

        def read(self):
            return json.dumps(
                {"candidates": [{"content": {"parts": [{"text": '{"changes": []}'}]}}]}
            ).encode()

    def request(req, timeout):
        assert secret not in req.full_url
        assert secret.encode() not in req.data
        assert secret in req.headers.values()
        return Response()

    monkeypatch.setattr(vlm.urllib.request, "urlopen", request)
    result = GeminiVerifier(cache_dir=tmp_path).verify(
        np.zeros((10, 10, 3), np.uint8), np.zeros((10, 10, 3), np.uint8)
    )
    assert result == {"changes": []}
    for path in tmp_path.iterdir():
        assert secret.encode() not in path.read_bytes()


@pytest.mark.parametrize("name", ["GOOGLE_API_KEY", "GEMINI_API_KEY", "Gemini_API"])
def test_bashrc_credential_aliases(tmp_path, monkeypatch, name):
    for alias in ("GOOGLE_API_KEY", "GEMINI_API_KEY", "Gemini_API"):
        monkeypatch.delenv(alias, raising=False)
    profile = tmp_path / "bashrc"
    profile.write_text(f"  export {name}='synthetic-profile-key' # local credential\n")
    monkeypatch.setenv("SCARGS_GEMINI_ENV_FILE", str(profile))
    assert read_api_key() == "synthetic-profile-key"
    monkeypatch.setenv("GOOGLE_API_KEY", "synthetic-environment-key")
    assert read_api_key() == "synthetic-environment-key"


def test_bashrc_is_never_executed(tmp_path, monkeypatch):
    for alias in ("GOOGLE_API_KEY", "GEMINI_API_KEY", "Gemini_API"):
        monkeypatch.delenv(alias, raising=False)
    marker = tmp_path / "must-not-exist"
    profile = tmp_path / "bashrc"
    profile.write_text(
        f"touch {marker}\n"
        f"export GOOGLE_API_KEY=$(touch {marker})\n"
        "export GEMINI_API_KEY='unterminated\n"
        "export Gemini_API=''\n"
    )
    monkeypatch.setenv("SCARGS_GEMINI_ENV_FILE", str(profile))
    with pytest.raises(RuntimeError, match="credential missing"):
        read_api_key()
    assert not marker.exists()


def test_gemini_connectivity_probe_does_not_read_dataset(monkeypatch, capsys):
    import sys
    import scargs.cli as cli

    def forbidden_dataset(*args, **kwargs):
        pytest.fail("Connectivity checks must not read scene data")

    def verify(self, before, after):
        assert before.shape == (128, 128, 3)
        assert np.array_equal(before, after)
        assert np.array_equal(before[64, 64], [40, 100, 180])
        assert self.cache_dir is None
        return {"changes": []}

    monkeypatch.setenv("GOOGLE_API_KEY", "synthetic-cli-key")
    monkeypatch.setattr(cli, "ScenePair", forbidden_dataset)
    monkeypatch.setattr(GeminiVerifier, "verify", verify)
    monkeypatch.setattr(sys, "argv", ["scargs", "check-gemini"])
    cli.main()
    assert json.loads(capsys.readouterr().out) == {
        "credential_available": True, "input": "synthetic", "same_image_probe": {"changes": []}
    }

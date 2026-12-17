import pytest
import torch
from scargs.geometry import make_dq
from scargs.paper_literal import (
    augment_static,
    static_consistency,
    motion_consistency,
    weighted_chamfer_sum,
    vq_objective,
)


def test_hard_static_membership_includes_only_values_strictly_below_tau():
    x = torch.tensor([[0.0, 0.0, 0.0]])
    y = torch.tensor([[1.0, 0.0, 0.0], [2.0, 0.0, 0.0], [3.0, 0.0, 0.0]])
    augmented, weights = augment_static(x, torch.tensor([0.5]), y, torch.tensor([0.09, 0.1, 0.8]), 0.1)
    assert augmented.tolist() == [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]]
    assert weights.tolist() == pytest.approx([0.5, 0.09])


def test_nonoverlapping_clouds_have_zero_static_geometry_without_static_donors():
    # 1 m displacement; both augmented sets equal their respective originals.
    x, y = torch.tensor([[0.0, 0.0, 0.0]]), torch.tensor([[1.0, 0.0, 0.0]])
    w0 = torch.tensor([0.5], requires_grad=True)
    w1 = torch.tensor([0.5], requires_grad=True)
    geom, reg = static_consistency(x, w0, y, w1, tau=0.1, lambda_reg=0.001)
    assert geom.item() == 0.0
    g0, g1 = torch.autograd.grad(geom, (w0, w1), retain_graph=True)
    assert g0.item() == g1.item() == 0.0
    d0, d1 = torch.autograd.grad(geom + reg, (w0, w1))
    assert d0.item() == pytest.approx(0.001) and d1.item() == pytest.approx(0.001)


def test_hard_gate_discontinuity_is_recorded_instead_of_silently_relaxed():
    x, y = torch.tensor([[0.0, 0.0, 0.0]]), torch.tensor([[1.0, 0.0, 0.0]])
    above, _ = static_consistency(x, torch.tensor([0.1001]), y, torch.tensor([0.1001]), 0.1, 0.0)
    below, _ = static_consistency(x, torch.tensor([0.0999]), y, torch.tensor([0.0999]), 0.1, 0.0)
    assert above == 0.0
    assert below.item() == pytest.approx(1.8002)


def test_weighted_chamfer_uses_exact_sum_without_opacity_or_support_cutoff():
    x, y = torch.tensor([[0.0, 0.0, 0.0]]), torch.tensor([[2.0, 0.0, 0.0]])
    loss = weighted_chamfer_sum(x, torch.tensor([0.001]), y, torch.tensor([0.002]))
    assert loss.item() == pytest.approx(0.012)


def test_literal_geometric_motion_loss_prefers_correct_transform():
    x, y = torch.tensor([[0.0, 0.0, 0.0]]), torch.tensor([[1.0, 0.0, 0.0]])
    w = torch.ones(1)
    q, d = make_dq(torch.tensor([1.0, 0.0, 0.0, 0.0]), torch.tensor([1.0, 0.0, 0.0]))
    assert motion_consistency(x, w, y, w, q, d, 0.1) == 0.0
    assert motion_consistency(x, w, y, w, q, d * 0, 0.1) == 4.0


def test_vq_vector_norms_and_stop_gradient_match_equation():
    x, recon = torch.zeros(1, 768), torch.ones(1, 768, requires_grad=True)
    z, code = torch.ones(1, 6, requires_grad=True), torch.zeros(1, 6, requires_grad=True)
    loss = vq_objective(x, recon, z, code, beta=0.25)
    assert loss.item() == pytest.approx(768 + 6 + 0.25 * 6)
    loss.backward()
    assert torch.allclose(z.grad, torch.full_like(z, 0.5))
    assert torch.allclose(code.grad, torch.full_like(code, -2.0))


def test_paper_vq_module_uses_vector_norms_and_preserves_legacy_behavior():
    from scargs.semantics import PaperVQCompressor, VQCompressor

    torch.manual_seed(42)
    model = PaperVQCompressor(latent=6, codes=16, beta=0.25)
    legacy = VQCompressor(latent=6, codes=16)
    legacy.load_state_dict(model.state_dict())
    x = torch.randn(3, 768)
    z = model.encoder(x)
    code = model.codebook(torch.cdist(z, model.codebook.weight).argmin(-1))
    reconstruction = model.decoder(z + (code - z).detach())
    expected = (
        (x - reconstruction).square().sum(-1)
        + (z.detach() - code).square().sum(-1)
        + 0.25 * (z - code.detach()).square().sum(-1)
    ).mean()
    assert torch.allclose(model(x), expected)
    assert not torch.allclose(model(x), legacy(x))
    model(x).backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())

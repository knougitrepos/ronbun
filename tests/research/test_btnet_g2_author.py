"""In-memory, CPU-only independent examples. No models, real images or score files."""

import math

import numpy as np
import pytest
import torch
from PIL import Image

from research.btnet_survface.common import ContractError, branch, config
from research.btnet_survface.synthetic import (
    author_grid,
    batch_plan,
    features,
    origin_block,
    preprocess_rgb,
    rank_block,
    templates,
)


@pytest.mark.parametrize(
    "side,expected",
    [
        (1, 7),
        (7, 7),
        (8, 14),
        (14, 14),
        (15, 28),
        (28, 28),
        (29, 112),
        (56, 112),
        (112, 112),
        (1000, 112),
    ],
)
def test_long_side(side, expected):
    assert branch(1, side) == branch(side, 1) == branch(side, side) == expected


@pytest.mark.parametrize("w,h", [(0, 7), (9, -1), (1, 1001), (1, True), (8.0, 9)])
def test_invalid_crop_stops(w, h):
    with pytest.raises(ContractError):
        branch(w, h)


def test_original_batch_before_branch_filtering():
    shapes = [(8, 7), (30, 1), (1, 1), (111, 1), (8, 8), (28, 10), (2, 3)]
    assert batch_plan(shapes, 3) == [
        (112, 0, (1,)),
        (112, 1, (3,)),
        (28, 1, (5,)),
        (14, 0, (0,)),
        (14, 1, (4,)),
        (7, 0, (2,)),
        (7, 2, (6,)),
    ]
    assert batch_plan([(7, 7)] * 201)[1] == (7, 1, (200,))
    with pytest.raises(ContractError):
        batch_plan([(7, 7), (1200, 1)])


@pytest.mark.parametrize("w,h,r", [(7, 6, 7), (5, 8, 14), (19, 15, 28), (29, 21, 112)])
def test_rgb_pillow_default_and_tensor_contract(w, h, r):
    # Synthetic RGB ramps distinguish interpolation, channel order and scaling.
    a = (np.arange(w * h * 3).reshape(h, w, 3) * 53 % 256).astype(np.uint8)
    a[0, 0] = [255, 0, 17]
    img = Image.fromarray(a)
    size, tensor = preprocess_rgb(img)
    assert size == r and tensor.shape == (3, r, r)
    target = np.asarray(img.resize((r, r), Image.Resampling.BICUBIC)).astype("float32")
    expected = ((target / np.float32(255) - np.float32(0.5)) / np.float32(0.5)).transpose(2, 0, 1)
    np.testing.assert_array_equal(tensor.numpy(), expected)
    assert tensor.dtype == torch.float32 and tensor.device.type == "cpu"
    with pytest.raises(ContractError):
        preprocess_rgb(img.convert("L"))


def test_raw_mean_vs_individual_l2_and_singleton():
    raw = torch.zeros((3, 512))
    raw[0, 0], raw[1, 1], raw[2, 123] = 3, 4, -2
    old = raw.clone()
    labels = torch.tensor([0, 0, 1])
    a0 = templates(raw, labels, 2, protocol="A0")
    assert a0.raw.shape == (2, 512) and a0.raw[1, 123] == -2 and a0.unit[1, 123] == -1
    assert a0.raw[0, :2].tolist() == [1.5, 2]
    np.testing.assert_allclose(a0.unit[0, :2].numpy(), [0.6, 0.8], rtol=1e-7)
    assert a0.norm.tolist() == [2.5, 2]
    for name in ("A1a", "A1b"):
        assert torch.equal(a0.unit, templates(raw, labels, 2, protocol=name).unit)
    a1c = templates(raw, labels, 2, protocol="A1c")
    np.testing.assert_allclose(a1c.unit[0, :2].numpy(), [math.sqrt(0.5)] * 2, rtol=1e-7)
    assert features(raw).norm.tolist() == [3, 4, 2] and torch.equal(raw, old)
    np.testing.assert_allclose(
        origin_block(features(raw).unit, a0.unit).numpy(), [[0.6, 0], [0.8, 0], [0, 1]], rtol=1e-7
    )


def test_accumulation_order_is_sequential_fp32():
    x = torch.zeros(3, 512)
    x[:, 0] = torch.tensor([2**25, 1, -(2**25)], dtype=torch.float32)
    x[:, 1] = 1.0
    assert templates(x, torch.tensor([0, 0, 0]), 1).raw[0, 0] == 0
    assert templates(x[[0, 2, 1]], torch.tensor([0, 0, 0]), 1).raw[0, 0] > 0


def test_empty_missing_cancellation_and_invalid_norm_fail():
    for source in (
        torch.zeros(1, 512),
        torch.ones(1, 511),
        torch.ones(1, 512).double(),
        torch.full((1, 512), float("nan")),
        torch.full((1, 512), float("inf")),
        torch.full((1, 512), 1e36),
        torch.zeros(0, 512),
    ):
        with pytest.raises(ContractError):
            features(source)
    with pytest.raises(ContractError):
        templates(torch.ones(1, 512), torch.tensor([0]), 2)
    with pytest.raises(ContractError):
        templates(torch.ones(1, 512), torch.tensor([-1]), 1)
    with pytest.raises(ContractError):
        templates(torch.stack((torch.ones(512), -torch.ones(512))), torch.tensor([0, 0]), 1)
    with pytest.raises(ContractError):
        origin_block(torch.ones(2, 512), torch.ones(2, 512))


def test_full_genuine_scores_outside_top20_and_tied_boundary():
    scores = torch.linspace(1.0, -1.0, 3000).expand(4, -1).clone()
    labels = torch.tensor([19, 20, 2999, 20])
    scores[3, 20] = scores[3, 19]
    ranked = rank_block(scores, labels, protocol="A1b")
    assert ranked.true_identity_rank.tolist() == [20, 21, 3000, 21]
    assert torch.equal(ranked.true_identity_score, scores[torch.arange(4), labels])
    assert ranked.boundary_tie.tolist() == [False, False, False, True]
    assert ranked.rank_low[3] == 20 and ranked.rank_high[3] == 21
    assert 19 in ranked.top_ids[3] and 20 not in ranked.top_ids[3]
    for name in ("A0", "A1a"):
        raw = rank_block(scores, labels, protocol=name)
        vals, idx = torch.topk(scores, k=20, dim=1)
        assert torch.equal(raw.top_ids, idx) and torch.equal(raw.top_scores, vals)
        assert raw.true_identity_rank[2] == 3000
        assert torch.equal(raw.true_identity_rank <= 20, (idx == labels[:, None]).any(dim=1))
    with pytest.raises(ContractError):
        rank_block(scores, labels + 3000, protocol="A1b")


def test_stable_and_native_ties_against_independent_python_order():
    data = torch.randint(-2, 3, (57, 43), generator=torch.Generator().manual_seed(8972)).float()
    labels = torch.arange(57) % 43
    for protocol in ("A0", "A1b"):
        ranked = rank_block(data, labels, protocol=protocol)
        for i, row in enumerate(data.tolist()):
            fixed = sorted(range(len(row)), key=lambda k: (-row[k], k))
            if protocol == "A0":
                top = torch.topk(data, 20, dim=1).indices[i].tolist()
                fixed = top + [j for j in fixed if j not in top]
            assert ranked.top_ids[i].tolist() == fixed[:20]
            assert ranked.true_identity_rank[i] == fixed.index(labels[i].item()) + 1


def test_reference_dot_topk_all_1000_steps_auc_and_operating_points():
    gen = torch.Generator().manual_seed(8972)
    x = torch.randn(29 + 41 + 62, 512, generator=gen)
    # Random normal vectors are generated in memory only.
    unit = features(x).unit
    g, k, u = unit.split([29, 41, 62])
    ks, us = origin_block(k, g), origin_block(u, g)
    reference = k.double().numpy() @ g.double().numpy().T
    np.testing.assert_allclose(ks.numpy(), reference, atol=1e-6, rtol=0)
    labels = torch.arange(len(k)) % len(g)
    actual = author_grid(rank_block(ks, labels, protocol="A0"), us.max(1).values)
    values, ids = torch.topk(torch.mm(k, g.T), k=20, dim=1)
    maxima = torch.max(torch.mm(u, g.T), dim=1).values
    thresholds = torch.linspace(min(values.min(), maxima.min()), maxima.max(), 1000)
    truth = ids.eq(labels[:, None])
    expected = torch.tensor(
        [[(truth & (values > v)).sum().item(), (maxima > v).sum().item()] for v in thresholds]
    )
    assert torch.equal(actual.thresholds, thresholds)
    assert torch.equal(actual.tp, expected[:, 0]) and torch.equal(actual.fp, expected[:, 1])
    ref_tpir, ref_fpir = (
        (expected[:, 0].double() / len(k)).float(),
        (expected[:, 1].double() / len(u)).float(),
    )
    assert torch.equal(actual.tpir, ref_tpir) and torch.equal(actual.fpir, ref_fpir)
    integral = math.fsum(
        float(ref_fpir[i] - ref_fpir[i + 1]) * (float(ref_tpir[i]) + float(ref_tpir[i + 1])) * 0.5
        for i in range(999)
    )
    assert abs(integral - actual.auc) < 1e-6
    for pct in (30, 20, 10, 5, 1):
        expected_idx = torch.argmin(torch.abs(ref_fpir - pct / 100)).item()
        cell = actual.nearest(pct)
        assert cell["index"] == expected_idx and cell["fp"] == expected[expected_idx, 1]
        assert cell["tp"] == expected[expected_idx, 0]


def test_strict_boundary_is_not_greater_or_equal_and_nearest_first():
    same = torch.ones(2, 21)
    labels = torch.tensor([0, 1])
    native = rank_block(same, labels, protocol="A0")
    data = author_grid(native, torch.ones(4))
    assert data.nearest(1)["index"] == 0 and data.nearest(1)["first_minima_count"] == 1000
    assert data.tp.sum() == data.fp.sum() == 0 and data.auc == 0
    bottom = rank_block(
        -torch.arange(21, dtype=torch.float32)[None, :], torch.tensor([20]), protocol="A0"
    )
    g = author_grid(bottom, torch.tensor([1.0, 2.0]))
    assert g.thresholds[0] == -19 and g.thresholds[-1] == 2 and int(g.tp.sum()) == 0
    with pytest.raises(ContractError):
        author_grid(rank_block(same, labels, protocol="A1b"), torch.ones(4))
    with pytest.raises(ContractError):
        author_grid(native, torch.ones(4, 2))


def test_no_cudacontext_or_model():
    assert not torch.cuda.is_initialized()
    assert config()["smoke"]["state"] == "HOLD"

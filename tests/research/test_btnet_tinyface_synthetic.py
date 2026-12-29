"""Only generated anonymous inputs. No disk-backed test data or runtimes."""
from __future__ import annotations

from dataclasses import replace
from fractions import Fraction

import numpy as np
import pytest

from research.btnet_tinyface import literal_reference as reference
from research.btnet_tinyface.evaluator import (
    RANKS, Features, evaluate_features, evaluate_matrix,
)
from research.btnet_tinyface.mat_io import read_synthetic_mat
from research.btnet_tinyface.synthetic import (
    feature_cases, hand_cases, mat_bytes, mat_fixture, matrix_cases,
)


def _call(case, *, score=False, trace=True):
    return evaluate_matrix(-case.values if score else case.values, case.enrolled, case.probes,
                           distractors=case.nd, kind="score" if score else "distance", trace=trace)


@pytest.mark.parametrize("case", list(matrix_cases())[:5], ids=lambda x: x.name)
def test_hand_and_precision(case):
    actual = _call(case)
    other = _call(case, score=True)
    assert actual.positives == case.expected_positions == other.positives
    assert tuple(actual.hit_counts.values()) == case.expected_hits
    assert tuple(other.hit_counts.values()) == case.expected_hits
    np.testing.assert_array_equal(actual.order_1based, other.order_1based)
    expected = np.array(list(map(float, case.expected_ap)))
    np.testing.assert_allclose(actual.ap, expected, rtol=0, atol=1e-10)
    expected_map = case.expected_map or sum(case.expected_ap) / len(case.probes)
    assert abs(actual.mean_ap - float(expected_map)) <= 1e-10
    for k, count in enumerate(actual.cmc_counts, 1):
        assert count == sum(r[0] <= k for r in case.expected_positions)
    assert np.all(np.diff(actual.cmc_counts) >= 0)
    assert actual.cmc[-1] == 1


def test_ap_not_mean_positive_precision_or_identity_weighted():
    _, multi, _ = tuple(hand_cases())
    v = _call(multi)
    assert v.ap[0] == float(Fraction(1, 3))
    assert v.ap[0] != 0.5
    assert v.mean_ap != ((v.ap[0] + v.ap[2]) / 2 + v.ap[1]) / 2
    assert v.display() == ("mAP = 0.708333, r1 precision = 0.666667, r5 precision = 1.000000, "
                           "r10 precision = 1.000000, r20 precision = 1.000000")


def test_stable_ties_not_reverse_score_order():
    c = list(hand_cases())[2]
    v = _call(c, score=True)
    assert v.boundary_ties == dict.fromkeys(RANKS, 2)
    assert v.hit_counts[1] == 1
    np.testing.assert_array_equal(v.order_1based, np.repeat(np.arange(1, 25)[:, None], 2, axis=1))
    swapped = _call(replace(c, enrolled=np.array([2, 1, 1])))
    assert swapped.positives == ((2, 3), (1,))
    assert swapped.mean_ap != v.mean_ap


def test_k20_boundary_and_beyond():
    distances = np.repeat(np.arange(20, dtype=float)[:, None], 2, axis=1)
    distances[[0, 19]] = distances[[19, 0]]
    v = evaluate_matrix(distances, [5], [5, 5], distractors=19, kind="distance")
    assert v.hit_counts == {1: 0, 5: 0, 10: 0, 20: 2}
    assert v.boundary_ties[20] == 0
    assert v.order_1based is v.values is None
    assert v.mean_ap == 1 / 40


def test_true_tie_at_k20_crosses_match_and_distractor():
    dist = np.repeat(np.arange(21, dtype=float)[:, None], 2, axis=1)
    dist[[0, 19]] = dist[[19, 0]]
    dist[20] = [19., np.nextafter(19., 0.)]
    v = evaluate_matrix(dist, [1], [1, 1], distractors=20, kind="distance")
    assert v.positives == ((20,), (21,))
    assert v.boundary_ties[20] == 1
    assert v.hit_counts[20] == 1


@pytest.mark.parametrize("compressed", [False, True])
def test_mat_roundtrip_and_separate_reference(compressed):
    _, data = next(feature_cases())
    fs, digest = mat_fixture(data, compressed=compressed)
    parsed = read_synthetic_mat(fs, expected_row_digest=digest)
    for field in Features.__dataclass_fields__:
        np.testing.assert_array_equal(getattr(data, field), getattr(parsed, field))
    v = evaluate_features(parsed, block_size=1, trace=True)
    z = reference.from_mat(fs)
    np.testing.assert_array_equal(v.order_1based.T, z["orders"])
    np.testing.assert_array_equal(v.values, z["distances"])
    assert v.positives == ((1,), (1, 2), (2, 3))
    assert v.hit_counts[1] == 2
    np.testing.assert_array_equal(v.cmc_counts, z["counts"])
    np.testing.assert_allclose(v.ap, z["ap"], atol=1e-10, rtol=0)


def test_euclidean_no_unitization_or_gram_cancellation():
    data = next(d for k, d in feature_cases() if k == "large_offset")
    v = evaluate_features(data, trace=True)
    np.testing.assert_array_equal(v.values[:3], [[2, 1], [1, 2], [8, 5]])
    assert v.positives == ((1,), (1, 3))


def test_nonconsecutive_ids_singleton_distractor_and_all_mated_rows():
    a = np.arange(1, 20, dtype=float).reshape(-1, 1)
    data = Features(a, np.array([[2.], [1.]]), np.array([[2.]]),
                    np.full(19, 60007), np.full(2, 60007))
    fs, token = mat_fixture(data, compressed=False)
    v = evaluate_features(read_synthetic_mat(fs, expected_row_digest=token), trace=True)
    assert [len(pos) for pos in v.positives] == [19, 19]
    assert v.hit_counts[1] == 2
    assert v.order_1based[1, 0] == 20


@pytest.mark.parametrize("field,value", [
    ("gallery", np.ones((4, 3))), ("probe", np.ones((2, 2))),
    ("probe", np.ones((3, 2, 1))), ("distractor", np.zeros((20, 2))),
    ("probe", np.full((3, 2), np.nan)), ("gallery", np.full((4, 2), np.inf)),
    ("gallery", np.ones((4, 2), dtype=complex)), ("gallery", np.ones((4, 2), dtype=np.int64)),
    ("probe", np.ones((3, 2), dtype=np.float16)), ("probe", np.ones((3, 2), dtype=bool)),
    ("distractor", np.empty((0, 2))), ("gallery_ids", [1, -100, 2, 5]),
    ("probe_ids", [11, -100, 12]), ("probe_ids", [12, 11, 500]),
    ("gallery_ids", [11, 12, 11.5, 15]), ("gallery_ids", [11, 12, 11, np.nan]),
    ("gallery_ids", [11, 12, 11, 2**53]), ("probe_ids", [[12], [11], [11]]),
    ("gallery_ids", ["11", "12", "11", "15"]), ("gallery_ids", [11, 12]),
    ("probe_ids", [12]), ("probe_ids", []), ("distractor", np.ones((1, 2))),
])
def test_reject_invalid_feature_contract(field, value):
    data = next(feature_cases())[1]
    with pytest.raises(ValueError):
        evaluate_features(replace(data, **{field: np.asarray(value)}))


@pytest.mark.parametrize("step", [0, -1, True, 1.25])
def test_invalid_block(step):
    with pytest.raises(ValueError):
        evaluate_features(next(feature_cases())[1], block_size=step)


def test_nonfinite_reduction_stops():
    d = next(feature_cases())[1]
    with pytest.raises(ValueError, match="overflow"):
        evaluate_features(replace(d, gallery=np.full_like(d.gallery, 1e200)))


@pytest.mark.parametrize("which", ["transpose", "bad_width", "negative", "complex", "nan",
                                    "inf", "wrong_kind", "no_distractor", "integer", "too_short"])
def test_reject_invalid_matrix(which):
    c = next(hand_cases())
    m, kind, n = c.values.copy(), "distance", c.nd
    if which == "transpose":
        m = m.T
    elif which == "bad_width":
        m = m[:, 1:]
    elif which == "negative":
        m[0, 0] = -1
    elif which == "complex":
        m = m.astype(complex)
    elif which == "nan":
        m[0, 0] = np.nan
    elif which == "inf":
        m[-1, -1] = -np.inf
    elif which == "wrong_kind":
        kind = "unknown"
    elif which == "no_distractor":
        n = 0
    elif which == "integer":
        m = m.astype(int)
    elif which == "too_short":
        m, n = m[:19], 18
    with pytest.raises(ValueError):
        evaluate_matrix(m, c.enrolled, c.probes, distractors=n, kind=kind)


@pytest.mark.parametrize("mode", [
    "extra_file", "missing_file", "extra_variable", "wrong_key", "duplicate_variable",
    "bad_digest", "swapped_features", "swapped_names", "swapped_ids", "swapped_distractors",
    "row_ids", "row_names", "bad_cell", "duplicate_name", "missing_name", "numeric_cell",
    "logical", "single_ids", "complex_feature", "complex_ids", "integer_feature",
    "truncated", "v73", "hdf5", "bad_header", "non_bytes",
])
def test_mat_rejections(mode):
    data = next(feature_cases())[1]
    data = replace(data, distractor=np.arange(1., 41.).reshape(20, 2))
    fs, token = mat_fixture(data)
    f = "features/gallery.mat"
    label = "gallery_match_img_ID_pairs.mat"
    mat = {"gallery_feature_map": data.gallery}
    cells = np.asarray([f"gallery_{i:05}" for i in range(4)], dtype=object)[:, None]
    ids = data.gallery_ids.astype(float)[:, None]
    if mode == "missing_file":
        del fs[f]
    elif mode == "extra_file":
        fs["bad.mat"] = fs[f]
    elif mode == "extra_variable":
        fs[f] = mat_bytes({**mat, "extra": data.gallery})
    elif mode == "wrong_key":
        fs[f] = mat_bytes({"not_gallery": data.gallery})
    elif mode == "duplicate_variable":
        raw = mat_bytes(mat, False)
        fs[f] = raw + raw[128:]
    elif mode == "bad_digest":
        token = "0" * 64
    elif mode == "swapped_features":
        fs[f] = mat_bytes({"gallery_feature_map": data.gallery[::-1]})
    elif mode == "swapped_distractors":
        fs["features/distractor.mat"] = mat_bytes({"distractor_feature_map": data.distractor[::-1]})
    elif mode in ("swapped_names", "swapped_ids", "row_ids", "row_names", "duplicate_name",
                  "bad_cell", "numeric_cell", "missing_name", "single_ids", "complex_ids"):
        if mode == "swapped_names":
            cells = cells[::-1]
        elif mode == "swapped_ids":
            ids = ids[::-1]
        elif mode == "row_ids":
            ids = ids.T
        elif mode == "row_names":
            cells = cells.T
        elif mode == "bad_cell":
            cells = ids
        elif mode == "numeric_cell":
            cells[0, 0] = 5
        elif mode == "duplicate_name":
            cells[1, 0] = cells[0, 0]
        elif mode == "missing_name":
            cells[0, 0] = ""
        elif mode == "single_ids":
            ids = ids.astype(np.float32)
        elif mode == "complex_ids":
            ids = ids + 1j
        fs[label] = mat_bytes({"gallery_ids": ids, "gallery_set": cells})
    elif mode in ("complex_feature", "integer_feature", "logical"):
        dtype = {"complex_feature":complex, "integer_feature":int, "logical":bool}[mode]
        fs[f] = mat_bytes({"gallery_feature_map": data.gallery.astype(dtype)})
    elif mode == "truncated":
        fs[f] = fs[f][:-12]
    elif mode == "v73":
        fs[f] = b"MATLAB 7.3 MAT-file"
    elif mode == "hdf5":
        fs[f] = b"\x89HDF\r\n\x1a\n"
    elif mode == "bad_header":
        fs[f] = b"arbitrary"
    elif mode == "non_bytes":
        fs[f] = "untrusted string"
    else:
        pytest.fail("unhandled invalid case")
    with pytest.raises(ValueError, match="v7.3" if mode in {"v73", "hdf5"} else None):
        read_synthetic_mat(fs, expected_row_digest=token)

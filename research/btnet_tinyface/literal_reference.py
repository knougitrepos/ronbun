"""Small independent translation of the two author scripts, for synthetic audits.

No imports from the optimized evaluator, its MAT reader, or fixture generators.
This is Python, not the MATLAB runtime. Inputs must be valid trusted fixtures.
"""
from __future__ import annotations

from io import BytesIO
import math


def compute_ap(good_image, index):
    # compute_AP.m 3-11. The translation uses 1-based gallery positions.
    cmc = [0] * len(index)
    ngood = len(good_image)
    old_recall = 0.0
    old_precision = 1.0
    ap = 0.0
    intersect_size = j = good_now = 0
    hits = []
    # Lines 13-34. Precision is updated even after each negative.
    for n, item in enumerate(index, start=1):
        flag = item in good_image
        if flag:
            cmc[n - 1:] = [1] * (len(index) - n + 1)
            hits.append(n)
            good_now += 1
        if flag:
            intersect_size += 1
        recall = intersect_size / ngood
        precision = intersect_size / (j + 1)
        ap += (recall - old_recall) * ((old_precision + precision) / 2)
        old_recall = recall
        old_precision = precision
        j += 1
        if good_now == ngood:
            return ap, cmc, tuple(hits)
    raise ValueError("reference expects complete, mated input")


def from_distances(dist, gallery_ids, probe_ids, distractors):
    # test_face_identification.m 17-22 and 25-36.
    labels = list(gallery_ids) + [-100] * distractors
    gallery = range(1, len(labels) + 1)
    curves, aps, orders, positives = [], [], [], []
    ties = dict.fromkeys((1, 5, 10, 20), 0)
    for p, probe_id in enumerate(probe_ids):
        good = [i for i in gallery if labels[i - 1] == probe_id]
        score = [float(row[p]) for row in dist]
        index = sorted(gallery, key=lambda i: (score[i - 1], i))
        ap, cmc, pos = compute_ap(good, index)
        aps.append(ap)
        curves.append(cmc)
        orders.append(index)
        positives.append(pos)
        for k in ties:
            if len(index) > k and score[index[k - 1] - 1] == score[index[k] - 1]:
                ties[k] += 1
    counts = list(map(sum, zip(*curves, strict=True)))
    return dict(ap=aps, positives=tuple(positives), counts=counts,
                cmc=[c / len(curves) for c in counts], mean_ap=sum(aps) / len(aps),
                orders=orders, distances=dist, ties=ties)


def from_mat(files):
    # test_face_identification.m 3-17. Read the five synthetic streams independently.
    from scipy.io import loadmat

    def take(path, key):
        return loadmat(BytesIO(files[path]), squeeze_me=False)[key].tolist()

    enrolled = [r[0] for r in take("gallery_match_img_ID_pairs.mat", "gallery_ids")]
    probes = [r[0] for r in take("probe_img_ID_pairs.mat", "probe_ids")]
    gallery = take("features/gallery.mat", "gallery_feature_map")
    query = take("features/probe.mat", "probe_feature_map")
    distractors = take("features/distractor.mat", "distractor_feature_map")
    gallery = gallery + distractors
    # Line 24. The sum is deliberately independent of SciPy's cdist kernels.
    def distance(a, b):
        return math.sqrt(math.fsum((x - y) ** 2 for x, y in zip(a, b, strict=True)))

    dist = [[distance(g, q) for q in query] for g in gallery]
    return from_distances(dist, enrolled, probes, len(distractors))

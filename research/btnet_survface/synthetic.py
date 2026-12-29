"""Small CPU reference primitives for synthetic tests of the frozen BTNet contract.

Based on the published ordering and score definitions of He et al., BMVC 2023,
BTNet df06e02f, eval_survface_1n_multi_reso.py. No checkpoint or dataset API.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
import torch.nn.functional as F

from .common import BRANCHES, branch, require


def batch_plan(shapes: list[tuple[int, int]], batch_size: int = 200):
    """Filter each original batch, rather than regrouping by size before batching."""
    require(shapes and type(batch_size) is int and batch_size > 0, "Invalid batch")
    routes = [branch(*shape) for shape in shapes]
    batches = []
    for r in BRANCHES:
        for start in range(0, len(routes), batch_size):
            members = tuple(
                i for i in range(start, min(start + batch_size, len(routes))) if routes[i] == r
            )
            if members:
                batches.append((r, start // batch_size, members))
    require(
        sorted(i for _, _, indices in batches for i in indices) == list(range(len(routes))),
        "Missing or repeated row",
    )
    return batches


def preprocess_rgb(image):
    """In-memory synthetic PIL RGB only. No color conversion, EXIF, detection or flip."""
    require(image.mode == "RGB", "Unexpected mode. Do not silently change preprocessing")
    r = branch(*image.size)
    resized = image.resize((r, r))
    chw = np.asarray(resized, dtype=np.uint8).transpose(2, 0, 1).copy()
    t = torch.from_numpy(chw).to(dtype=torch.float32).div_(255)
    return r, t.sub_(0.5).div_(0.5)


def _matrix(x: torch.Tensor, *, width: int | None = None) -> None:
    require(
        x.device.type == "cpu"
        and x.dtype == torch.float32
        and x.ndim == 2
        and min(x.shape) > 0
        and (width is None or x.shape[1] == width)
        and torch.isfinite(x).all().item(),
        "Expected finite CPU FP32 matrix",
    )


def _labels(x: torch.Tensor, n: int, classes: int) -> None:
    require(
        x.device.type == "cpu"
        and x.dtype == torch.int64
        and x.shape == (n,)
        and 0 <= x.min().item()
        and x.max().item() < classes,
        "Invalid gallery indices",
    )


@dataclass(frozen=True)
class Features:
    raw: torch.Tensor
    norm: torch.Tensor
    unit: torch.Tensor


@torch.no_grad()
def features(raw: torch.Tensor) -> Features:
    _matrix(raw, width=512)
    norm = torch.linalg.vector_norm(raw, dim=1)
    require(torch.isfinite(norm).all().item() and (norm > 1e-12).all().item(), "Invalid pre-L2 norm")
    return Features(raw.clone(), norm, F.normalize(raw, dim=1))


@torch.no_grad()
def templates(
    raw: torch.Tensor, labels: torch.Tensor, classes: int, *, protocol: str = "A1b"
) -> Features:
    """Caller supplies the rows in sealed branch/batch order. Preserve FP32 summation order."""
    require(
        type(classes) is int and classes > 0 and protocol in ("A0", "A1a", "A1b", "A1c"),
        "Unknown aggregation contract",
    )
    vectors = features(raw)
    _labels(labels, len(raw), classes)
    src = vectors.unit if protocol == "A1c" else vectors.raw
    summed = torch.zeros((classes, 512), dtype=torch.float32, device="cpu")
    counts = torch.zeros(classes, dtype=torch.int64, device="cpu")
    for row, label in zip(src, labels.tolist(), strict=True):
        summed[label].add_(row)
        counts[label] += 1
    require((counts > 0).all().item(), "Missing gallery identity")
    return features(torch.div(summed.T, counts).T)


@dataclass(frozen=True)
class Ranked:
    protocol: str
    top_ids: torch.Tensor
    top_scores: torch.Tensor
    true_identity_score: torch.Tensor
    true_identity_rank: torch.Tensor
    boundary_tie: torch.Tensor
    rank_low: torch.Tensor
    rank_high: torch.Tensor


@torch.no_grad()
def rank_block(scores: torch.Tensor, labels: torch.Tensor, *, protocol: str) -> Ranked:
    """Never substitute the winning score for a genuine score outside the returned list.

    The author defines only Top-20. For A0/A1a positions 21..N are an explicitly
    local extension, descending score then index among the remaining columns.
    rank_low/high give the full interval allowed by ties.
    """
    _matrix(scores)
    n, m = scores.shape
    require(m >= 21 and protocol in ("A0", "A1a", "A1b", "A1c"), "Rank-20/21 contract")
    _labels(labels, n, m)
    col = torch.arange(m, device="cpu")[None, :]
    true = scores.gather(1, labels[:, None])
    higher, same = scores > true, scores == true
    low = 1 + higher.sum(1)
    high = low + same.sum(1) - 1
    if protocol in ("A0", "A1a"):
        # k=21 can change k=20 membership under a tie. Never reuse topk(21)[:20].
        values, indices = torch.topk(scores, k=20, dim=1)
        hit = indices.eq(labels[:, None])
        remaining = torch.ones_like(scores, dtype=torch.bool)
        remaining.scatter_(1, indices, False)
        extension = 21 + ((higher | (same & (col < labels[:, None]))) & remaining).sum(1)
        rank = torch.where(hit.any(1), hit.long().argmax(1) + 1, extension)
    else:
        indices = torch.argsort(scores, dim=1, descending=True, stable=True)[:, :20]
        values = scores.gather(1, indices)
        rank = low + (same & (col < labels[:, None])).sum(1)
    boundary = (scores >= values[:, -1:]).sum(1) > 20
    require(
        ((low <= rank) & (rank <= high)).all().item()
        and torch.equal(rank <= 20, (indices == labels[:, None]).any(1)),
        "Rank membership",
    )
    return Ranked(protocol, indices, values, true[:, 0].clone(), rank, boundary, low, high)


@torch.no_grad()
def origin_block(query: torch.Tensor, gallery: torch.Tensor) -> torch.Tensor:
    """Inputs are pre-normalized. Normalizing a template twice can change a boundary."""
    for data in (query, gallery):
        _matrix(data, width=512)
        norms = torch.linalg.vector_norm(data, dim=1)
        require(((norms - 1).abs() <= 1e-6).all().item(), "Expected unit input")
    return torch.mm(query, gallery.T)


@dataclass(frozen=True)
class Grid:
    thresholds: torch.Tensor
    tp: torch.Tensor
    fp: torch.Tensor
    tpir: torch.Tensor
    fpir: torch.Tensor
    auc: float
    n_k: int
    n_u: int

    def nearest(self, pct: int) -> dict:
        require(type(pct) is int and pct in (30, 20, 10, 5, 1), "Unknown A0 target")
        errors = torch.abs(self.fpir - pct / 100)
        i = torch.argmin(errors).item()
        return dict(
            index=i,
            first_minima_count=int((errors == errors[i]).sum()),
            neighbors=list(range(max(i - 1, 0), min(i + 2, 1000))),
            threshold=float(self.thresholds[i]),
            tp=int(self.tp[i]),
            fp=int(self.fp[i]),
            n_k=self.n_k,
            n_u=self.n_u,
            actual_fpir=int(self.fp[i]) / self.n_u,
            actual_tpir=int(self.tp[i]) / self.n_k,
        )


@torch.no_grad()
def author_grid(ranked: Ranked, u_max: torch.Tensor) -> Grid:
    """A0 strict grid. These are diagnostic cutoffs, never an operational rule."""
    require(ranked.protocol == "A0", "A0 requires native topk(20)")
    require(u_max.ndim == 1, "One maximum per unknown image")
    _matrix(u_max[:, None])
    genuine = ranked.true_identity_score
    ok = ranked.true_identity_rank <= 20
    start = min(ranked.top_scores.min(), u_max.min())
    cut = torch.linspace(start, u_max.max(), 1000, device="cpu", dtype=torch.float32)

    # Integer counts of scores strictly above each grid threshold, with ties intact.
    def above(x):
        return len(x) - torch.searchsorted(torch.sort(x).values, cut, right=True)

    tp, fp = above(genuine[ok]), above(u_max)
    nk, nu = len(genuine), len(u_max)
    tpir = (tp.double() / nk).float()
    fpir = (fp.double() / nu).float()
    require(
        (torch.diff(fpir) <= 0).all().item() and (torch.diff(tpir) <= 0).all().item(), "Non-monotone grid"
    )
    # Same descending trapezoid convention as sklearn.metrics.auc, no padding.
    auc = -float(np.trapz(tpir.numpy(), fpir.numpy()))
    return Grid(cut, tp, fp, tpir, fpir, auc, nk, nu)

"""Full-scan identity ranks and independent arithmetic controls. No decision threshold."""

from time import perf_counter, process_time
import numpy as np
import torch

from research.btnet_np.scores import score_chunk
from research.btnet_norm13.scores import compare
from research.btnet_d0.contract import need

METHODS = ("S_orig", "S_l2adc", "S_ip", "S_rcos")
KS = (1, 5, 10, 20)


def rank(z, labels, verify=False):
    """Ranks start at 1. A tied column with a lower ledger index is ahead."""
    n, m = z.shape
    need(
        n > 0
        and 0 < m < 32768
        and labels.shape == (n,)
        and labels.dtype.kind in "iu"
        and labels.min() >= 0
        and labels.max() < m
        and np.isfinite(z).all(),
        "score/label",
    )
    target = z[np.arange(n), labels]
    tied = z == target[:, None]
    r = (
        1
        + (z > target[:, None]).sum(1)
        + (tied & (np.arange(m) < labels[:, None])).sum(1)
    ).astype(np.int16)
    if verify:
        order = np.argsort(-z, axis=1, kind="stable")
        need(
            np.array_equal(r, 1 + np.argmax(order == labels[:, None], axis=1)),
            "full stable order mismatch",
        )
    return r, target, int(np.count_nonzero(tied.sum(1) > 1))


def lut_ip(q, centers64, by_m):
    # Exactly 64 code lookups per candidate in the PQ64 configuration.
    n = len(q)
    m, k, w = centers64.shape
    need(
        by_m.shape[0] == m
        and q.shape == (n, m * w)
        and k == 256
        and centers64.dtype == np.float64,
        "IP dimensions",
    )
    subs = q.astype(np.float64).reshape(n, m, w)
    z = np.zeros((n, by_m.shape[1]), np.float64)
    tmp = np.empty_like(z)
    for j in range(m):
        t = np.einsum("nd,kd->nk", subs[:, j], centers64[j], optimize=False)
        np.take(t, by_m[j], axis=1, out=tmp, mode="clip")
        z += tmp
    return z


def code_norm(centers64, by_m):
    norms2 = np.sum(centers64**2, axis=2)
    n = np.sqrt(np.sum(norms2[np.arange(len(by_m))[:, None], by_m], axis=0))
    need(np.isfinite(n).all() and n.min() > 1e-12, "invalid decoded norm")
    return n


class Engine:
    def __init__(self, g, centers, codes):
        need(
            codes.dtype == np.uint8
            and centers.shape[1] == 256
            and len(codes) == len(g)
            and codes.shape[1] == len(centers)
            and g.shape[1] == centers.shape[0] * centers.shape[2],
            "rank engine shape",
        )
        self.g = torch.from_numpy(g)
        self.centers = centers
        self.by_m = codes.T.astype(np.int64, order="C")
        self.ct = torch.from_numpy(self.by_m)
        self.c64 = centers.astype(np.float64)
        t = perf_counter()
        self.norm = code_norm(self.c64, self.by_m)
        self.norm_seconds = perf_counter() - t

    def score(self, method, q):
        if method == "S_orig":
            return torch.mm(torch.from_numpy(q), self.g.T).numpy()
        if method == "S_l2adc":
            return score_chunk(q, self.centers, self.ct)
        need(method in METHODS[2:], "unknown score")
        s = lut_ip(q, self.c64, self.by_m)
        if method == "S_rcos":
            s /= self.norm
        return s


def err(a, b):
    return float(np.max(np.abs(a - b)))


def oracle(q, g, c, norm, mat):
    # Independent full direct dot products after decoding, including non-top candidates.
    q = q.astype(np.float64)
    a = np.sum(q * q, axis=1, keepdims=True)
    t = q @ g.T
    ip = q @ c.T
    dd = np.sum(c * c, axis=1)
    adc = 2 * ip - a - dd
    cos = q @ (c / np.sqrt(dd)[:, None]).T
    z = mat["S_l2adc"].astype(np.float64)
    errors = dict(
        orig=err(mat["S_orig"], t),
        adc=err(z, adc),
        norm=err(norm, np.sqrt(dd)),
        ip=err(mat["S_ip"], ip),
        rcos=err(mat["S_rcos"], cos),
        affine_exact=err((adc + a + 1) / 2, ip + (1 - dd) / 2),
        adc_numeric_affine=err((z + a + 1) / 2, mat["S_ip"] + (1 - dd) / 2),
    )
    need(
        errors["orig"] <= 2e-6
        and errors["adc"] <= 1e-5
        and errors["adc_numeric_affine"] <= 5e-6,
        "FP32 oracle",
    )
    h = min(8, len(q))
    baseline, _, ck = compare(q[:h], g, c, mat["S_l2adc"][:h])
    errors.update(
        stage13_ip=err(mat["S_ip"][:h], baseline["I"]),
        stage13_cos=err(mat["S_rcos"][:h] / np.sqrt(a[:h]), baseline["C"]),
        stage13_algebra=ck["algebra_abs"],
    )
    need(
        max(
            v
            for k, v in errors.items()
            if k not in ("orig", "adc", "adc_numeric_affine")
        )
        <= 2e-12,
        "FP64 oracle",
    )
    return errors, h


def evaluate(family, q, g, dec, lab, eng, prior, mon, block=256):
    n = len(q)
    need(n == len(lab) and block == 256, "query block")
    ranks = {m: np.empty(n, np.int16) for m in METHODS}
    tie = {m: 0 for m in METHODS}
    previous = {
        m: {"max_abs": 0.0, "numeric_mismatches": 0, "rank_mismatches": 0}
        for m in METHODS[:2]
    }
    maxima = {}
    control_n = 0
    g64 = g.astype(np.float64)
    c64 = dec.astype(np.float64)
    base = perf_counter()
    cpu = process_time()
    for start in range(0, n, 4096):
        end = min(n, start + 4096)
        orig = eng.score("S_orig", q[start:end])
        for i in range(start, end, block):
            b = min(i + block, end)
            sl = slice(i, b)
            z = {"S_orig": orig[i - start : b - start]}
            z["S_l2adc"] = eng.score("S_l2adc", q[sl])
            z["S_ip"] = eng.score("S_ip", q[sl])
            z["S_rcos"] = z["S_ip"] / eng.norm
            checks, h = oracle(q[sl], g64, c64, eng.norm, z)
            control_n += h
            for k, v in checks.items():
                maxima[k] = max(v, maxima.get(k, 0.0))
            for m, v in z.items():
                r, t, num = rank(v, lab[sl], True)
                if m == "S_l2adc":
                    shifted = 1.0 + 0.5 * v.astype(np.float64)
                    need(
                        np.array_equal(rank(shifted, lab[sl])[0], r),
                        "affine rank drift",
                    )
                ranks[m][sl] = r
                tie[m] += num
                if m in previous:
                    hist = prior[m]
                    diff = err(t, hist["score"][sl])
                    prev = previous[m]
                    prev["max_abs"] = max(prev["max_abs"], diff)
                    prev["numeric_mismatches"] += int((t != hist["score"][sl]).sum())
                    prev["rank_mismatches"] += int((r != hist["rank"][sl]).sum())
                    need(
                        diff <= 2e-6 and prev["rank_mismatches"] == 0,
                        "prior validation mismatch " + family + " " + m,
                    )
            if b == 512 or b % 4096 == 0 or b == n:
                elapsed = perf_counter() - base
                mon.mark(
                    "full_scan",
                    model=family,
                    done=b,
                    total=n,
                    pairs=b * len(g),
                    methods=4,
                    qps=round(b / elapsed, 2),
                    model_rank_eta_s=round((n - b) * elapsed / b, 1),
                )
    return ranks, dict(
        family=family,
        wall_s=perf_counter() - base,
        cpu_s=process_time() - cpu,
        n=n,
        candidates=len(g),
        pairs_per_method=n * len(g),
        stage13_rows=control_n,
        independent_full_sorts=n * 4,
        affine_rank_equal=n,
        oracle_maxima=maxima,
        queries_with_true_score_ties=tie,
        prior=previous,
        rank_denominator="images",
        thresholds=False,
    )


def benchmark(family, eng, q, lab, ranks, cfg):
    import threadpoolctl as tp

    need(cfg == dict(warmup=3, rounds=12, batch=256, threads=1), "timing protocol")
    torch.set_num_threads(1)
    times = []
    with tp.threadpool_limits(limits=1):
        pools = [(p["internal_api"], p["num_threads"]) for p in tp.threadpool_info()]
        need(
            torch.get_num_threads() == 1 and all(n == 1 for _, n in pools),
            "timing threads",
        )
        for i in range(-cfg["warmup"], cfg["rounds"]):
            # Three warmups then 12 disjoint blocks, spread across the ordered roster.
            ix = int(np.linspace(0, len(q) - 256, 15, dtype=int)[i + 3])
            sl = slice(ix, ix + 256)
            for step in range(4):
                method = METHODS[(step + i) % 4]
                a = perf_counter()
                c = process_time()
                z = eng.score(method, q[sl])
                r, _, _ = rank(z, lab[sl])
                cpu = process_time() - c
                wall = perf_counter() - a
                need(
                    np.array_equal(r, ranks[method][sl]),
                    "benchmark rank mismatch " + method,
                )
                if i >= 0:
                    times.append(
                        dict(
                            family=family,
                            method=method,
                            round=i + 1,
                            order=step + 1,
                            queries=256,
                            candidates=len(eng.norm),
                            wall_ms=1000 * wall,
                            cpu_ms=1000 * cpu,
                        )
                    )
                del z
    torch.set_num_threads(4)
    return times, pools

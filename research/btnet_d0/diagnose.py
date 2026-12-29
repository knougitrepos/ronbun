"""Unaltered pre-penalty order and matched-candidate quantization errors."""

from time import perf_counter
import numpy as np

from .contract import need


def sq(a):
    return np.einsum("ij,ij->i", a, a)


def original_adc(q, centers, codes):
    # FP32 LUT entries and successive additions in the original 0..63 order.
    a = np.zeros((len(q), len(codes)), np.float32)
    width = centers.shape[-1]
    for m, cm in enumerate(centers):
        e = q[:, None, m * width : (m + 1) * width] - cm[None, :, :]
        lut = np.sum(e * e, axis=-1, dtype=np.float32)
        a += np.take(lut, codes[:, m], axis=1)
    return -a


def ordering(scores, mad_min=1e-8):
    need(scores.shape[1] >= 251 and np.isfinite(scores).all(), "ADC matrix")
    order = np.argsort(-scores, axis=1, kind="stable")
    ranked = np.take_along_axis(scores, order, axis=1)
    ties = ranked[:, 1:] == ranked[:, :-1]
    need(
        np.all(np.diff(ranked, axis=1) <= 0) and not np.any(ties & (order[:, 1:] < order[:, :-1])),
        "tie order",
    )
    cohort = ranked[:, 20:250].astype(np.float64)
    med = np.median(cohort, axis=1)
    b = 1.4826 * np.median(np.abs(cohort - med[:, None]), axis=1)
    invalid = int(np.sum(~np.isfinite(b) | (b <= mad_min)))
    need(invalid == 0, f"invalid MAD rows in current block = {invalid}")
    return (
        order,
        b,
        dict(
            tie_1_2=int(ties[:, 0].sum()),
            tie_20_21=int(ties[:, 19].sum()),
            tie_250_251=int(ties[:, 249].sum()),
        ),
    )


def paired_fields(q, x, c):
    """Direct FP64 calculations for one fixed x,c per q. Positive over means ADC too high."""
    q, x, c = [a.astype(np.float64, copy=False) for a in (q, x, c)]
    e = x - c
    se = -sq(q - x)
    sp = -sq(q - c)
    r = 2 * np.einsum("ij,ij->i", q, e)
    bias = sq(c) - sq(x)
    expanded = 2 * np.einsum("ij,ij->i", q - c, e) - sq(e)
    return dict(
        exact=se,
        pq64=sp,
        r=r,
        bias=bias,
        over=sp - se,
        excess=np.maximum(-r, 0.0),
        expanded_error=np.abs(se - sp - expanded),
        bias_error=np.abs(se - sp - r - bias),
        unit_error=np.abs(se - sp - r - sq(c) + 1),
    )


class Diagnostic:
    def __init__(self, x, c, centers, codes, v, vb, limits):
        self.x32 = x
        self.x = x.astype(np.float64)
        self.c = c.astype(np.float64)
        self.e = self.x - self.c
        self.x2 = sq(self.x)
        self.c2 = sq(self.c)
        self.bias = self.c2 - self.x2
        self.centers = centers
        self.codes = codes
        self.v = v
        self.vg = np.ascontiguousarray(v[np.arange(len(v))[None, :], codes].T)
        self.vb = vb
        self.limits = limits

    def check_block(self, q, origin_ref, pq_ref, compare):
        import torch

        tic = perf_counter()
        origin = (torch.from_numpy(q) @ torch.from_numpy(self.x32).T).numpy()
        origin_err = float(np.max(np.abs(origin.max(axis=1).astype(float) - origin_ref)))
        need(origin_err <= self.limits["origin_abs"], "historical original maximum")
        t1 = perf_counter()
        z = original_adc(q, self.centers, self.codes)
        got = z.max(axis=1)
        need(np.array_equal(got.view(np.uint32), pq_ref.view(np.uint32)), "historical PQ maximum")
        t2 = perf_counter()
        o, b, checks = ordering(z, self.limits["mad_min"])
        need(np.array_equal(o[:, 0], z.argmax(axis=1)), "score first tie")
        t3 = perf_counter()
        nref = 0
        if compare:
            from research.btnet_campaign.calibration_pq import _adc_scores_chunk

            nref = min(len(q), 32)
            reference = _adc_scores_chunk(q[:nref], self.centers, self.codes)
            need(np.array_equal(reference.view(np.uint32), z[:nref].view(np.uint32)), "legacy ADC mismatch")
            asc = np.arange(len(self.x))
            for j, row in enumerate(reference):
                need(np.array_equal(np.lexsort((asc, -row)), o[j]), "lexsort reference")
        t4 = perf_counter()
        # Original retrieval was FP32. Reconstruct the errors on fixed candidates in FP64.
        qd = q.astype(float)
        q2 = sq(qd)[:, None]
        en = (qd.reshape(len(q), len(self.v), -1) ** 2).sum(axis=2)
        scalar_u2 = en @ self.vb
        u2 = en @ self.vg
        se = 2 * (qd @ self.x.T) - q2 - self.x2
        sp = 2 * (qd @ self.c.T) - q2 - self.c2
        r = 2 * (qd @ self.e.T)
        over = sp - se
        adc_gap = np.max(np.abs(z - sp))
        gap = np.max(np.abs(over + r + self.bias))
        unit = np.max(np.abs(over + r + (self.c2 - 1)))
        need(adc_gap <= self.limits["adc32_abs"], "ADC precision")
        need(
            gap <= self.limits["exact_identity_error"] and unit <= self.limits["unit_reduction_error"],
            "all-candidate error identity",
        )
        need(np.isfinite(u2).all() and (u2 >= 0).all() and np.isfinite(r).all(), "proxy finite")
        ix = np.arange(len(q))
        win = o[:, 0]
        direct = paired_fields(qd, self.x[win], self.c[win])
        de = max(
            direct["bias_error"].max(),
            direct["expanded_error"].max(),
            np.abs(direct["exact"] - se[ix, win]).max(),
            np.abs(direct["pq64"] - sp[ix, win]).max(),
            np.abs(direct["r"] - r[ix, win]).max(),
        )
        need(
            de <= self.limits["exact_identity_error"]
            and direct["unit_error"].max() <= self.limits["unit_reduction_error"],
            "winner identity",
        )
        # One per-query top score as selected on unmodified ADC, never a recomputed winner.
        r0 = direct["r"]
        V0 = 4 * u2[ix, win]
        Vb = 4 * scalar_u2
        cell_loss = (r0**2 - V0) ** 2
        block_loss = (r0**2 - Vb) ** 2
        result = dict(
            u=np.sqrt(V0 * 0.25),
            u_block=np.sqrt(scalar_u2),
            v_cell=V0,
            v_block=Vb,
            loss_cell=cell_loss,
            loss_block=block_loss,
            delta=cell_loss - block_loss,
            exact=direct["exact"],
            adc32=got.astype(float),
            r=r0,
            bias=direct["bias"],
            raw_over=direct["over"],
            actual_over=got.astype(float) - direct["exact"],
            adjusted_over=-r0,
            positive=direct["excess"],
            mad_scale=b,
            r2=r0 * r0,
        )
        # Aggregate within each query first. These secondary views are descriptive only.
        band = o[:, 20:250]
        qmeans = {}
        for key, val in [
            ("u", np.sqrt(u2)),
            ("bias", np.broadcast_to(self.bias, se.shape)),
            ("over", over),
            ("abs_over", np.abs(over)),
            ("positive", np.maximum(-r, 0)),
            ("r2", r * r),
            ("distortion_delta", (r * r - 4 * u2) ** 2 - (r * r - Vb[:, None]) ** 2),
        ]:
            qmeans["all_" + key] = val.mean(axis=1)
            qmeans["rank21_250_" + key] = np.take_along_axis(val, band, axis=1).mean(axis=1)
        result.update(qmeans)
        need(all(v.shape == (len(q),) and np.isfinite(v).all() for v in result.values()), "finite result")
        # Check the selected candidate's LUT and distance without the matrix reduction path.
        referr = 0.0
        for j in (0, len(q) - 1):
            vals = self.v[np.arange(len(self.v)), self.codes[win[j]]]
            lookup = sum(float(u) * float(v) for u, v in zip(en[j], vals))
            referr = max(referr, float(abs(4 * lookup - V0[j])))
        need(referr <= self.limits["exact_identity_error"], "top LUT reduction")
        checks.update(
            origin_max_abs=origin_err,
            pq_bit_matches=len(q),
            candidate_pairs=z.size,
            adc64_max_abs=adc_gap,
            identity_max_abs=gap,
            unit_max_abs=unit,
            winner_identity_max_abs=de,
            winner_lut_max_abs=referr,
            legacy_lex_rows=nref,
            legacy_lex_pairs=nref * len(self.x),
            min_scaled_mad=float(b.min()),
        )
        timings = {
            "origin_s": t1 - tic,
            "adc_lut_s": t2 - t1,
            "ordering_mad_s": t3 - t2,
            "oracle_s": t4 - t3,
            "diagnostics_s": perf_counter() - t4,
        }
        return result, checks, timings


def oracle_winners(q, x, c, cents, codes, v, vb, result, sample_positions):
    """Independent same-candidate checks with a per-row direct sum, only fixed samples."""
    worst = 0.0
    for i in sample_positions:
        q0 = q[i]
        # Reconstruct every unmodified ADC score for this query without a lookup table.
        d2 = (q0 - c) ** 2
        subs = d2.reshape(len(c), len(v), -1).sum(axis=-1, dtype=np.float32)
        score = -np.add.accumulate(subs, axis=1, dtype=np.float32)[:, -1]
        j = int(score.argmax())
        need(score[j] == result["adc32"][i], "direct FP32 winner")
        true = -np.sum((q0.astype(float) - x[j]) ** 2)
        center = c[j].astype(float)
        pq = -np.sum((q0.astype(float) - center) ** 2)
        residual = true - pq - (np.dot(center, center) - np.dot(x[j].astype(float), x[j].astype(float)))
        ec = 0.0
        eb = 0.0
        for m, row in enumerate(q0.reshape(len(v), -1).astype(float)):
            e = float(row @ row)
            ec += v[m, codes[j, m]] * e
            eb += vb[m] * e
        vals = {
            "u": np.sqrt(ec),
            "r": residual,
            "delta": (residual**2 - 4 * ec) ** 2 - (residual**2 - 4 * eb) ** 2,
            "positive": max(-residual, 0.0),
            "exact": true,
            "raw_over": pq - true,
        }
        worst = max(worst, max(abs(a - result[k][i]) for k, a in vals.items()))
    need(worst <= 2e-12, "independent winner differences")
    return dict(sample_n=len(sample_positions), oracle_abs_max=worst)

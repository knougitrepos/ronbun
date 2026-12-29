"""Reconstruct only the permitted development role metadata and the order of the pinned feature files."""

import numpy as np
from research.btnet_d0.contract import digest, need, now, dump, read, CONFIG0, NP, G2
from research.btnet_np.contract import assign, strata
from research.btnet_rank14a.inputs import npz
from .contract import SUP, rows, settings, lineage, Gate, COUNTS, git_checks

WANTED = ("index", "identity", "group", "branch", "fold", "source", "log2_res")


def describe(r):
    return dict(
        n=len(r["index"]),
        ids=len(np.unique(r["identity"])),
        branches={str(b): int(np.sum(r["branch"] == b)) for b in (7, 14, 28, 112)},
        digests={k: digest(r[k]) for k in WANTED},
    )


def select():
    ar = {
        role: npz(NP / f"private/roster_{role}.npz", WANTED)
        for role in ("Gd", "fit", "safety", "Kd")
    }
    x = {"gallery": ar["Gd"]}
    for name, role, mask in [
        ("inner", "fit", ar["fit"]["fold"] >= 0),
        ("safety", "safety", ar["safety"]["fold"] == -2),
        ("validation_u", "fit", ar["fit"]["fold"] == -1),
        ("validation_k", "Kd", ar["Kd"]["fold"] == -1),
    ]:
        x[name] = {k: v[mask] for k, v in ar[role].items()}
        found = describe(x[name])
        need((found["ids"], found["n"]) == COUNTS[name], "cohort size " + name)
    return x


def review():
    settings()
    spec = lineage()
    state = git_checks()
    split = read(CONFIG0)["split"]
    gate = Gate(spec)
    gate.enter("ledger")
    roles = {}
    positions = set()
    digests = set()
    uids = set()
    metadata = {}
    for role, people, n in [
        ("P", 1251, 51620),
        ("Gd", 3000, 61433),
        ("Kd", 3000, 62545),
        ("fit", 744, 33754),
        ("safety", 320, 10929),
    ]:
        data = rows(G2 / "development" / (role + ".csv"))
        ids = [z["source_id"] for z in data]
        roles[role] = set(ids)
        need(
            len(roles[role]) == people and len(ids) == n and "" not in roles[role],
            "role size",
        )
        pos = np.array([int(z["source_position"]) for z in data], np.int32)
        need(
            pos.min() >= 0
            and pos.max() < 220888
            and (np.diff(pos) > 0).all()
            and positions.isdisjoint(pos),
            "source positions",
        )
        positions.update(pos)
        for z in data:
            need(
                z["role"] == role
                and z["relative_path"].startswith("training_set/")
                and len(z["sha256"]) == 64
                and z["sha256"] not in digests
                and z["uid"]
                and z["uid"] not in uids,
                "development-only or repeated bytes/uid",
            )
            digests.add(z["sha256"])
            uids.add(z["uid"])
        br = np.array([int(z["branch"]) for z in data], np.int32)
        mx = np.array([max(int(z["width"]), int(z["height"])) for z in data])
        need(
            (mx > 0).all()
            and np.array_equal(
                br, np.select([mx <= 7, mx <= 14, mx <= 28], [7, 14, 28], 112)
            ),
            "max+ceil",
        )
        metadata[role] = dict(ids=people, n=n, ordered_position_digest=digest(pos))
        if role == "P":
            continue
        lookup = {u: i for i, u in enumerate(dict.fromkeys(ids))}
        if role == "Gd":
            gallery = lookup
        if role == "Kd":
            need(lookup.keys() == gallery.keys(), "identity-level gallery mates")
            lookup = gallery
        codes = np.array([lookup[z] for z in ids], np.int32)
        fold = (
            assign(ids, role, split)
            if role in ("Kd", "fit")
            else np.full(len(ids), -2, dtype=np.int8)
        )
        desired = dict(
            index=np.arange(n, dtype=np.int32),
            identity=codes,
            source=pos,
            branch=br,
            group=strata(br),
            fold=fold,
            log2_res=np.log2(mx),
        )
        saved = npz(NP / f"private/roster_{role}.npz", WANTED)
        need(
            all(
                saved[k].dtype == v.dtype and np.array_equal(saved[k], v)
                for k, v in desired.items()
            ),
            "ledger equality",
        )
        if role in ("Kd", "fit"):
            need(
                np.intersect1d(codes[fold >= 0], codes[fold == -1]).size == 0,
                "inner/validation identity leak",
            )
    need(
        len(positions) == len(digests) == len(uids) == 220281
        and len(set().union(*roles.values())) == 5315
        and roles["Kd"] == roles["Gd"],
        "role overlap",
    )
    intersections = {
        a + "_" + b: len(roles[a] & roles[b])
        for i, a in enumerate(roles)
        for b in list(roles)[i + 1 :]
    }
    need(
        sum(intersections.values()) == 3000 and intersections["Gd_Kd"] == 3000,
        "unexpected overlap",
    )
    packet = select()
    selected = {k: describe(v) for k, v in packet.items()}
    historic = {(r["role"], r["subset"]): r for r in rows(NP / "summary/partition.csv")}
    for k, a, b in (
        ("gallery", "Gd", "Gd"),
        ("inner", "fit", "inner"),
        ("validation_u", "fit", "validation"),
        ("safety", "safety", "safety"),
        ("validation_k", "Kd", "validation"),
    ):
        e = historic[a, b]
        need(
            selected[k]["digests"]["source"] == e["ordered_source_positions_sha256"]
            and all(
                int(e["r" + name]) == v for name, v in selected[k]["branches"].items()
            ),
            "partition fingerprint",
        )
    gate.close()
    dump(
        SUP / "02_ledger.json",
        dict(
            status="PASS",
            at=now(),
            git=state,
            metadata=metadata,
            selected=selected,
            inputs=spec["sources"]["ledger"],
            image_or_position_duplicates=0,
            identity_intersections=intersections,
            unique_identities=5315,
            previously_observed=True,
            rights=spec["rights"],
            official_access=False,
            score_and_embedding_access=False,
            stored_fit_val_id_overlap=0,
            role_keys_verified=True,
        ),
    )
    print("LEDGER PASS", now(), {k: (v["ids"], v["n"]) for k, v in selected.items()})


if __name__ == "__main__":
    review()

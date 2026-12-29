"""Paths, evidence gates, development-only sampling and original sub-batch slots. Stdlib only."""
from __future__ import annotations

import csv
import datetime as dt
import hashlib
import json
import os
import re
import sys
from collections import Counter
from pathlib import Path

WIN = sys.platform == "win32"
HERE = Path(__file__).resolve().parent
BASE = HERE.parents[1]
F = Path("F:/" if WIN else "/mnt/f")
SUP = BASE / "publish/support"
NAME = "btnet_boundary_dev_20261226_v1"
SUPPORT = SUP / NAME
CONF = BASE / "configs/experiments/btnet_boundary_dev_v1.json"
PLAN = SUPPORT / "01_protocol.md"
CONF_HASH = "c862c2372ba974af52d721ddd519d605c112b3e959fa02ae27a2112e1d0719d3"
PLAN_HASH = "2dfa0c8c6bb4641834366ca38de7ad8ab0d208b1db288841faaa0e133f63acf7"
STORE = F / "ronbun_results/btnet_pq_fbcc_v1"
PREV = STORE / "btnet_np_dev_20261226_v1"
G2 = F / "ronbun_results/btnet_survface_v1/btnet_sf_shared_S_20261225T045329_a9e2543ece8c"
GATE = SUP / "survface_btnet_campaign_20261225_v1/00_gate0_authority_academic_basis.json"
TR = SUP / "survface_btnet_g2_transfer_20261225_v1"
GPU = BASE / "research/btnet_campaign/wsl_gpu_runner.py"
TRAIN = F / "face_datasets/QMUL-SurvFace/training_set"
ROLES = ("Kd", "fit")
SIZES = {"P":(1251,51620), "Gd":(3000,61433), "Kd":(3000,62545), "fit":(744,33754), "safety":(320,10929)}
PHASES = ("prepare","FT14","FT28","Parent14","Parent28","retrieve","fixed","matched","audit","publish")


def need(condition, message):
    if not condition:
        raise ValueError(message)


def now():
    return dt.datetime.now(dt.timezone(dt.timedelta(hours=9))).isoformat(timespec="milliseconds")


def sha(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def digest(raw):
    return hashlib.sha256(raw).hexdigest()


def pin(path, expected):
    path = Path(path)
    need(path.is_file() and not path.is_symlink() and sha(path)==expected, "source mismatch: "+path.name)
    return path


def read(path):
    return json.loads(Path(path).read_bytes())


def write(path, value):
    with Path(path).open("x", encoding="utf-8",newline="\n") as f:
        json.dump(value,f,ensure_ascii=False,indent=2,allow_nan=False)
        f.flush()
        os.fsync(f.fileno())
    return sha(path)


def rows(path):
    with Path(path).open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def table(path, data):
    need(len(data)>0,"no data rows")
    names=list(data[0])
    with Path(path).open("x",encoding="utf-8",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=names,lineterminator="\n")
        writer.writeheader()
        for row in data:
            need(row.keys()==data[0].keys(),"table fields")
            writer.writerow(row)
    return sha(path)


def completed(folder, expected):
    rec=read(pin(folder/"run_manifest.json", expected))
    need(rec["status"]=="completed" and (folder/"COMPLETED").read_text().strip()==expected,"unfinished input")
    return rec


def local_only(auth):
    limits=auth["local_security_and_retention_scope"]
    need(auth["policy_mode"]=="academic_distribution_basis_researcher_override"
         and auth["academic_distribution_basis_confirmed"] is True and auth["researcher_override_approved"] is True
         and auth["real_face_authority_confirmed"] is False and auth["duke_ms1m_lineage_unverified"] is True
         and auth["institutional_irb_determination"]=="unverified_pending_before_submission"
         and all(limits[k] is True for k in ("external_sharing_forbidden","redistribution_forbidden",
                          "git_commit_push_forbidden","raw_faces_or_embeddings_in_chat_forbidden")),
         "academic local use gate mismatch")


def config():
    cfg=read(pin(CONF,CONF_HASH))
    pin(PLAN,PLAN_HASH)
    p=cfg["pins"]
    start=read(pin(SUPPORT/"00_start.json",p["start"]))
    need(start["user_authorized"] and cfg["authority"]["user_local_boundary_only"]
         and not cfg["authority"]["official"] and not cfg["authority"]["training"]
         and start["partitions"]==cfg["selection"]["counts"],"scope not authorized")
    local_only(read(pin(GATE,p["gate0"])))
    return cfg


def outdir(run_id):
    need(bool(re.fullmatch("btnet_boundary_dev_[A-Za-z0-9_]{5,70}",run_id)), "unsafe run ID")
    target=STORE/run_id
    need(not target.is_symlink() and target.resolve().parent==STORE.resolve(),"outside result store")
    return target


def valid_path(text):
    parts=text.split("/")
    need(len(parts)==3 and parts[0]=="training_set" and parts[-1].endswith(".jpg")
         and all(p not in ("",".","..") and not any(c in p for c in ("\\",";",":","\0"))
                 for p in parts),"invalid training path")
    return parts


def route(w,h):
    need(min(w,h)>0, "invalid dimensions")
    s=max(w,h)
    return 7 if s<=7 else 14 if s<=14 else 28 if s<=28 else 112


def folds(roster,role,split):
    need(role in ROLES,"validation queries only")
    def key(v):
        return digest(f"{split['salt']}|{role}|{v}".encode()),v
    ordered=sorted({v["source_id"] for v in roster},key=key)
    n=split["reserved"][role]
    need(n<len(ordered) and (len(ordered)-n)%split["folds"]==0,"original split mismatch")
    return {v:(-1 if i<n else (i-n)%split["folds"]) for i,v in enumerate(ordered)}


def role_rows(g2,role):
    need(role in SIZES,"development CSV only")
    name="development/"+role+".csv"
    info=g2["files"][name]
    f=pin(G2/name,info["sha256"])
    out=rows(f)
    need((len({x["source_id"] for x in out}),len(out))==SIZES[role] and f.stat().st_size==info["size"],
         "development count")
    last=-1
    for v in out:
        valid_path(v["relative_path"])
        need(v["role"]==role and v["source_id"] and v["uid"] and v["repeated_in_full_source"]=="0"
             and route(int(v["width"]),int(v["height"]))==int(v["branch"])
             and last<int(v["source_position"])<220888,"role/source order, repeat or routing")
        last=int(v["source_position"])
    return out


def choose(roster, role, split):
    fold=folds(roster,role,split)
    valid=[i for i,v in enumerate(roster) if fold[v["source_id"]]==-1]
    keep=[(i,j) for j,i in enumerate(valid) if max(int(roster[i]["width"]),int(roster[i]["height"])) in (14,15)]
    return valid,keep


def slots(branches,selected,batch=200):
    """Return batch size and (slot in the original G5 filtered batch, joint sample index) pairs."""
    out=[]
    for br in (28,14):
        for start in range(0,len(branches),batch):
            ids=[i for i in range(start,min(start+batch,len(branches))) if branches[i]==br]
            hits=[(j,selected[i]) for j,i in enumerate(ids) if i in selected]
            if hits:
                out.append((len(ids),hits))
    need(sorted(i for n,h in out for j,i in h)==sorted(selected.values()),"lost or duplicate slot")
    return out


def boundary_plan(cfg,ledgers=None):
    """Ordered Kd then fit, within each role the original data order. Never open raw images."""
    plan=[]; picked=[]; summary={}
    g2=completed(G2,cfg["pins"]["g2_manifest"])
    for role in ROLES:
        rr=role_rows(g2,role) if ledgers is None else ledgers[role]
        valid,keep=choose(rr,role,cfg["selection"]["split"])
        need(len(valid)=={"Kd":20563,"fit":12221}[role],"validation count")
        selected={}
        buckets={14:[],15:[]}
        for i,j in keep:
            v=rr[i]
            side=max(int(v["width"]),int(v["height"]))
            need(int(v["branch"])=={14:14,15:28}[side],"wrong native route")
            selected[i]=len(picked)
            picked.append(dict(v,role_index=i,validation_index=j,side=side))
            buckets[side].append(v)
        plan+=slots([int(x["branch"]) for x in rr],selected)
        both=[]
        s={}
        for side, group in buckets.items():
            cnt=Counter(x["source_id"] for x in group)
            both.append(set(cnt))
            s[str(side)]={"n":len(group),"ids":len(cnt),"max":max(cnt.values()),
                          "top_five":sum(n for _,n in cnt.most_common(5)),
                          "repeated":dict(Counter(x["repeated_in_full_source"] for x in group)),
                          "containers":dict(Counter(x["container"] for x in group))}
        s.update(both=len(both[0]&both[1]),union=len(both[0]|both[1]))
        summary[role]=s
    need(summary==cfg["selection"]["counts"] and len(picked)==cfg["selection"]["distinct"],"selection drift")
    need(all(len({v[k] for v in picked})==len(picked) for k in ("sha256","uid","relative_path","source_position")),
         "duplicate submitted data")
    need(len(plan)==cfg["batch"]["batches_per_call"] and sum(n for n,h in plan)==cfg["batch"]["slots_per_call"],
         "batch size mismatch")
    slots_hash=digest(json.dumps(plan,separators=(",",":")).encode())
    input_hash=digest(json.dumps(picked,separators=(",",":"),sort_keys=True).encode())
    return picked,plan,dict(slots_sha256=slots_hash,input_sha256=input_hash,counts=summary)


def code_hashes():
    return {x.name:sha(x) for x in sorted(HERE.glob("*.py"))}

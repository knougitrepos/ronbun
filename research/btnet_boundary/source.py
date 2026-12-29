"""Fail-closed Windows provenance and scope. No dataset pixels, no model deserialization."""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path
import numpy as np

from . import contract as c
from .contract import need,pin,read,sha,now,write,table,completed


def git_state():
    start=read(c.SUPPORT/"00_start.json")["git"]
    result={}
    for repo,prev in start.items():
        def git(*args):
            return subprocess.check_output(["git","--no-optional-locks","-C",repo,*args],encoding="utf-8").splitlines()
        need(git("rev-parse","HEAD")==[prev["head"]] and git("branch","--show-current")==prev["branch"]==["full_change_v1"],"HEAD or branch changed")
        need(not git("status","--short","--untracked-files=no"),"tracked/staged modifications")
        need(set(prev["start"])<=set(git("status","--short","-uall")),"pre-existing worktree files removed")
        result[repo]={"head":prev["head"],"branch":"full_change_v1","tracked_or_staged_changes":False}
    return result


def peer(g):
    def query(q):
        return subprocess.run(["nvidia-smi.exe","--query-"+q,"--format=csv,noheader,nounits"],
                              capture_output=True,check=True,text=True,timeout=15).stdout.strip()
    device=query("gpu=name,driver_version,compute_cap,memory.free,utilization.gpu,temperature.gpu")
    n,d,cc,free,use,temp=[s.strip() for s in device.split(",")]
    active=query("compute-apps=pid,process_name").splitlines()
    risk=any("python" in s.lower() or s.split(",",1)[0].strip() in {"36972","42112"} for s in active)
    good=(n==g["device"] and d==g["driver"] and cc==g["compute"] and int(free)>=g["available_mib"]
          and int(use)<g["util_lt"] and int(temp)<g["temperature_lt"] and not risk)
    return dict(kst=now(),ok=good,device=n,driver=d,cap=cc,free_mib=int(free),util=int(use),
                temperature=int(temp),other_python_or_peer=bool(risk))


def prior(run_entry,name):
    need(name.startswith(("private/","rules/","checks/","summary/")) and ".." not in name,"unexpected source")
    item=run_entry["files"][name]
    p=c.PREV/name
    need(p.stat().st_size==item["bytes"],"source length")
    return pin(p,item["sha256"])


def input_files(cfg):
    pins=cfg["pins"]
    m=completed(c.PREV,pins["np_manifest"])
    review=completed(c.STORE/cfg["ground"]["sensitivity"],pins["np_review"])
    need(m["run_id"]==cfg["ground"]["stage1"] and m["keep_raw_results"] and not m["official_test"]
         and review["input_manifest"]==pins["np_manifest"] and not review["retuned"],"prior runs")
    end=read(pin(c.SUP/cfg["ground"]["sensitivity"]/"07_final.json",pins["np_review_final"]))
    pin(end["report"],pins["report_v2"])
    npcfg=read(pin(c.BASE/"configs/experiments/btnet_np_dev_v1.json",pins["np_config"]))
    need(npcfg["split"]==cfg["selection"]["split"] and all(npcfg[k]==cfg["experiment"][k] for k in
         ("profile","family","target_pct","methods","guards")),"old matrix mismatch")
    need(sha(prior(m,"rules/selected.json"))==pins["selected"] and
         sha(prior(m,"rules/frozen.json"))==pins["frozen"],"original fit")
    orig=read(prior(m,"checks/source_hashes.json"))
    listed={}
    def add(path,d):
        listed[str(path)]=sha(pin(path,d))
    for name,d in m["code"].items():add(c.BASE/"research/btnet_np"/name,d)
    for name,d in pins["calibration_code"].items():add(c.BASE/name,d)
    arc=c.F/"ronbun_archive"/cfg["ground"]["archive"]/"COPY_MANIFEST.json"
    index=read(pin(arc,pins["archive_manifest"]))
    need(index["status"]=="PASS_ALL_SHA256_VERIFIED","G5 archive status")
    archived={r["source"]:r["sha256"] for r in index["files"]}
    for fp in [c.GPU,c.GPU.with_name("stage2_3_extract.py"),c.GPU.with_name("policy.py")]:
        add(fp,archived[str(fp)])
    need(sha(c.GPU)==pins["wsl_runner"],"GPU supervisor")
    src_cfg=npcfg["source"]
    g57=c.GATE.parent/"05_g5_g7_receipt.json"
    add(g57,src_cfg["g57_receipt"])
    need(read(g57)["status"]=="PASS" and Path(read(g57)["out_dir"])==c.STORE/cfg["ground"]["codec"],"codec run")
    for fam,name in cfg["ground"]["development"].items():
        dev=c.STORE/name
        def old(path):
            need(archived[str(path)]==orig[str(path)],"G5 and stage 1 digest conflict")
            add(path,orig[str(path)])
        manifest=dev/"extraction_manifest.json"
        old(manifest)
        a=read(manifest)
        need(a["status"]=="PASS" and a["target"]=="dev" and a["family"]==fam and a["batch_size"]==200
             and a["role_counts"]=={role:info[1] for role,info in c.SIZES.items()}
             and a["authorization"]["gate0_sha256"]==pins["gate0"],"G5 scope mismatch")
        for role in ("Gd","Kd","fit"):
            for label in ("raw","branch","branch_order" if role=="Gd" else "raw_norm"):
                file=dev/f"{role}_{label}.npy"
                old(file)
                need(archived[str(file)]==a["files"][file.name]["sha256"],"embedding lineage")
        for profile in ("PQ32","PQ64","PQ128"):
            for attr in ("gd_codes","centroids"):
                old(c.STORE/cfg["ground"]["codec"]/"raw"/fam/f"{profile}_{attr}.npy")
    # These are single-purpose development results, never the mixed quality store or official rosters.
    for name,entry in m["files"].items():
        if name.startswith(("private/roster_","private/validation_","private/decision_","private/margins_")) or name in (
             "summary/A_conditions.csv","summary/B_conditions.csv","rules/selected.json","rules/frozen.json"):
            add(c.PREV/name,entry["sha256"])
    for name,d in ((c.GATE,pins["gate0"]),(c.TR/"07_stage2_final.json",pins["transfer"]),
                   (c.TR/"06_stage2_summary_02.json",pins["summary"]),(c.TR/"transfer_policy.py",pins["transfer_policy"])):
        add(name,d)
    return listed


def npz(p):
    with np.load(p,allow_pickle=False) as z:
        return {k:z[k] for k in z.files}


def save(p,**data):
    need(all(not np.asarray(x).dtype.hasobject for x in data.values()),"object array")
    with p.open("xb") as f:
        np.savez_compressed(f,**data)
    return sha(p)


def prepare(run,cfg):
    need(c.WIN and sys.version_info[:2]==(3,11) and os.getenv("CUDA_VISIBLE_DEVICES")=="","Windows local CPU only")
    need(shutil.disk_usage(run).free>=cfg["gates"]["disk_free_gib"]*2**30,"space")
    g=cfg["gates"]
    files=input_files(cfg)
    g2=completed(c.G2,cfg["pins"]["g2_manifest"])
    ledger={r:c.role_rows(g2,r) for r in c.SIZES}
    # Recheck the entire active development metadata only.
    allrows=[x for arr in ledger.values() for x in arr]
    ids={r:{v["source_id"] for v in rr} for r,rr in ledger.items()}
    need(ids["Kd"]==ids["Gd"] and len(set.union(*ids.values()))==5315 and
         sum(len(ids[r]) for r in ("Gd","fit","P","safety"))==5315,"identity leakage")
    need(len(allrows)==220281 and all(len({v[k] for v in allrows})==220281 for k in
          ("uid","relative_path","sha256","source_position")),"duplicated source")
    picked,plan,scope=c.boundary_plan(cfg,ledger)
    gallery={key:i for i,key in enumerate(dict.fromkeys(v["source_id"] for v in ledger["Gd"]))}
    check=[]
    for role in ("Gd","Kd","fit"):
        r=ledger[role]
        meta=npz(c.PREV/"private"/f"roster_{role}.npz")
        label=gallery if role!="fit" else {s:i for i,s in enumerate(dict.fromkeys(v["source_id"] for v in r))}
        need(np.array_equal(meta["identity"],[label[v["source_id"]] for v in r])
             and np.array_equal(meta["branch"],[int(v["branch"]) for v in r])
             and np.array_equal(meta["index"],np.arange(len(r)))
             and np.array_equal(meta["source"],[int(v["source_position"]) for v in r]),"G2 lookup")
        if role=="Gd":continue
        val,keep=c.choose(r,role,cfg["selection"]["split"])
        need(np.array_equal(np.flatnonzero(meta["fold"]==-1),val),"withheld split mismatch")
        sel=[x for x in picked if x["role"]==role]
        need([(x["role_index"],x["validation_index"]) for x in sel]==keep,"ordering")
        ro,vi=map(np.asarray,zip(*keep))
        dim=np.array([[int(v["width"]),int(v["height"])] for v in sel],dtype=np.int16)
        side=dim.max(axis=1)
        qid=meta["identity"][ro]
        for fam in cfg["experiment"]["family"]:
            x=npz(c.PREV/"private"/f"validation_{fam}_{role}_features.npz")
            need(all(np.array_equal(x[k],meta[k][val]) for k in meta) and
                 np.array_equal(x["log2_res"][vi],np.log2(side.astype(np.float64))) and
                 np.array_equal(x["group"][vi],side==15) and np.all(np.isfinite(x["fiqa_score"][vi])),"feature mapping")
            for pf in cfg["experiment"]["profile"]:
                feat=npz(c.PREV/"private"/f"validation_{fam}_{role}_{pf}.npz")
                need(np.array_equal(feat["index"],val),"previous score index")
        save(run/"private"/f"index_{role}.npz",ro=ro,vi=vi,dimensions=dim,side=side,identity=qid,
             source=meta["source"][ro],native=meta["branch"][ro])
        for d in [14,15]:
            z=scope["counts"][role][str(d)]
            check.append(dict(role=role,px=d,native=14 if d==14 else 28,images=z["n"],ids=z["ids"],
                          both_ids=scope["counts"][role]["both"],union_ids=scope["counts"][role]["union"],
                          max_images_per_id=z["max"],top5=z["top_five"],jpeg=z["containers"]["JPEG"],png=z["containers"]["PNG"]))
    table(run/"summary/population.csv",check)
    write(run/"checks/input_hashes.json",files)
    write(run/"checks/scope.json",scope)
    peer_before=peer(g)
    need(peer_before["ok"],"GPU preflight")
    return dict(active_ids=5315,active_images=220281,additional_image_overlap=0,input_count=len(files),
                selected=len(picked),batches=len(plan),peer=peer_before,authority_confirmed=False,official=False,
                selection=scope,original_images_opened=0)

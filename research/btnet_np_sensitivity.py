"""Stage 1 post hoc check of tie-induced FP underspend. Does not import the fitted pipeline."""
from __future__ import annotations
import argparse
import csv
import datetime as dt
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import time
import traceback
import zipfile

import numpy as np

REPO = Path(__file__).resolve().parents[1]
ROOT = Path("F:/ronbun_results/btnet_pq_fbcc_v1")
RUN = ROOT / "btnet_np_dev_20261226_v1"
NAME = "btnet_np_dev_review_20261226_v1"
SUPPORT = REPO / "publish/support" / NAME
SOURCE = "22997cb39275cd96187abb8d1d1edffed216acc430e4996db193155f41ada60b"
PLAN = "2f80c58079d370eb34f009922de95d1cf835bfb9dae74d5f19e6bc0c67e2cb63"
ARMS = ("Global-safe", "NP", "C", "NP-C", "FBCC", "NP-FBCC", "D", "NP-D")
MATCHES = {"FT": ("NP-C", "C"), "Parent": ("NP", "Global-safe")}
RULES = ("eight", "pair", "per_arm")


def check(ok, msg):
    if not ok:
        raise ValueError(msg)


def when():
    return dt.datetime.now(dt.timezone(dt.timedelta(hours=9))).isoformat(timespec="seconds")


def sha(f):
    with f.open("rb") as fp:
        return hashlib.file_digest(fp, "sha256").hexdigest()


def read(f):
    return json.loads(f.read_bytes())


def write(f, d):
    with f.open("x", encoding="utf-8", newline="\n") as fp:
        json.dump(d, fp, ensure_ascii=False, indent=2, allow_nan=False)
        fp.flush()
        os.fsync(fp.fileno())


def load(f):
    with np.load(f, allow_pickle=False) as z:
        return {k: z[k] for k in z.files}


def rows(name):
    with (RUN / "summary" / (name + ".csv")).open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def csv_out(p, data):
    with p.open("x", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(data[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(data)


def provenance():
    check(sha(SUPPORT / "00_plan.json") == PLAN, "review contract")
    check(sha(RUN/"run_manifest.json") == (RUN/"COMPLETED").read_text().strip() == SOURCE, "original run")
    meta = read(RUN/"run_manifest.json")
    check(meta["status"] == "completed" and meta["official_test"] is False, "incomplete original")
    for f, entry in meta["files"].items():
        path = RUN / f
        check(path.resolve().is_relative_to(RUN.resolve()) and not path.is_symlink() and
              path.stat().st_size == entry["bytes"] and sha(path) == entry["sha256"], "original drift "+f)
    for k, v in meta["code"].items():
        check(sha(REPO / "research/btnet_np" / k) == v, "producer source mismatch")
    for k, v in read(REPO/"publish/support"/RUN.name/"02_tests.json")["files"].items():
        check(sha(REPO / "tests/research" / k) == v, "producer tests changed")
    for repo, git in meta["repo"].items():
        for query, target in ((["rev-parse", "HEAD"], git["head"]), (["branch","--show-current"],git["branch"]),
                              (["status","--short","--untracked-files=no"],"")):
            cmd=["git","--no-optional-locks","-C",repo,*query]
            check(subprocess.check_output(cmd,text=True).strip()==target,"source control state")
    prev = None
    prev_end = None
    for stage in ("preflight","inner","selection","safety","freeze","validation","fixed","matched","audit"):
        path=RUN/"checks"/(stage+".json")
        r=read(path)
        check(r["status"]=="PASS" and r["previous"]==prev and (prev_end is None or
               dt.datetime.fromisoformat(r["began"])>prev_end), "order violation")
        prev=sha(path)
        prev_end=dt.datetime.fromisoformat(r["ended"])
    for n in ("primary.zip","summary_bundle.zip"):
        with zipfile.ZipFile(RUN/n) as z:
            check(z.testzip() is None and all(z.read(k)==(RUN/"summary"/k).read_bytes() for k in z.namelist()),
                  "bundle content")
    return len(meta["files"])


def weights(ids, seed, b):
    """Rebuild the saved draw order with one vector of image multiplicities per cluster."""
    _, idx = np.unique(ids, return_inverse=True)
    n = int(idx.max())+1
    samples = np.random.default_rng(seed).integers(n,size=(b,n))
    # Row 0 is the observed, unresampled cohort.
    w = np.vstack([np.ones(n, dtype=np.int64),*[np.bincount(row,minlength=n) for row in samples]])
    return idx, w, w @ np.bincount(idx)


class WholeTies:
    """Pre-sort once. A draw contributes all copies of each original observation, or none."""
    def __init__(self, u, k, ucluster, kcluster, eligible):
        check(np.isfinite(u).all() and np.isfinite(k).all(), "nonfinite")
        self.uo = np.argsort(-u,kind="stable")
        self.uids = ucluster[self.uo]
        self.starts = np.r_[0, np.flatnonzero(np.diff(u[self.uo]))+1]
        self.values = u[self.uo[self.starts]]
        ix = np.flatnonzero(eligible)
        self.ko = ix[np.argsort(k[ix],kind="stable")]
        self.kids = kcluster[self.ko]
        # A threshold immediately above a rejected U value r accepts exactly the K values >r.
        self.right = np.searchsorted(k[self.ko],self.values,side="right")

    def attainable(self, wu, cap):
        mass = np.add.reduceat(wu[self.uids],self.starts)
        check(0<=cap<mass.sum(), "cap outside sample")
        # Use weights strictly *before* the first rejected group. Ignore zero-weight groups.
        possible = np.cumsum(mass)-mass
        alive = np.flatnonzero((mass>0)&(possible<=cap))
        endpoints = np.full(cap+1,-1,dtype=np.int32)
        endpoints[possible[alive]] = alive
        return endpoints

    def successes(self, wk, endpoints):
        cumulative = np.r_[0, np.cumsum(wk[self.kids])]
        return cumulative[-1] - cumulative[self.right[endpoints]]


def replay(arms, wa, wb, caps, pair):
    """Compute complete attainable sets. No iterative threshold reduction from the main analysis."""
    check(len(wa)==len(wb)==len(caps) and len(set(pair))==2,"pair and dimensions")
    x,y=pair
    hits=np.empty((len(wa),len(arms)),dtype=np.int32)
    trial=np.empty((len(wa),3,2,2),dtype=np.int32)
    for i,(wk,wu,b) in enumerate(zip(wa,wb,caps,strict=True)):
        endpoints=np.stack([arm.attainable(wu,int(b)) for arm in arms])
        valid=endpoints>=0
        common=int(np.flatnonzero(valid.all(axis=0))[-1])
        pair_count=int(np.flatnonzero(valid[x] & valid[y])[-1])
        for j,arm in enumerate(arms):
            if j in pair:
                counts=np.array([common,pair_count,np.flatnonzero(valid[j])[-1]])
                slot=pair.index(j)
                trial[i,:,slot,0]=counts
                trial[i,:,slot,1]=arm.successes(wk,endpoints[j,counts])
                hits[i,j]=trial[i,0,slot,1]
            else:
                hits[i,j]=arm.successes(wk,endpoints[j,common])
    check((trial[:,:,0,0][:,:2]==trial[:,:,1,0][:,:2]).all() and
          (trial[:,:,:,0]<=caps[:,None,None]).all() and (np.diff(trial,axis=1)>=0).all(), "nesting")
    return trial,hits


def metrics(fam, name, ref, trial, nk, nu):
    rows_out=[]
    for j,rule in enumerate(RULES):
        f=trial[1:,j,:,0]
        b=nu[1:]//100
        d_tp=(trial[1:,j,0,1]-trial[1:,j,1,1])*100./nk[1:]
        pct=f*100./nu[1:,None]
        gap=b[:,None]-f
        q0,q1,q2=np.quantile(d_tp,[.025,.5,.975])
        a=dict(family=fam,method=name,reference=ref,comparison=rule,draws=len(f),
               observed_delta_tp=int(trial[0,j,0,1]-trial[0,j,1,1]),
               observed_fp=int(trial[0,j,0,0]),lo_pp=q0,median_pp=q1,hi_pp=q2,
               n_equal_fp=int((f[:,0]==f[:,1]).sum()),n_both_full=int((gap==0).all(axis=1).sum()),
               n_any_undershoot_5pct=int((gap*20>=b[:,None]).any(axis=1).sum()),
               n_any_zero=int((f==0).any(axis=1).sum()),max_abs_fp_delta=int(abs(f[:,0]-f[:,1]).max()))
        for h,label in enumerate(("method","reference")):
            lo,med,hi=np.quantile(pct[:,h],[.025,.5,.975])
            a[label+"_fpir_low"]=lo
            a[label+"_fpir_med"]=med
            a[label+"_fpir_high"]=hi
            a[label+"_median_budget_gap"]=np.median(gap[:,h])
        rows_out.append(a)
    return rows_out


def family(run, cfg, fam, keep):
    name,ref=MATCHES[fam]
    sub=RUN/"private"
    upper=load(sub/f"validation_{fam}_fit_features.npz")
    known=load(sub/f"validation_{fam}_Kd_features.npz")
    r=load(sub/f"validation_{fam}_Kd_PQ64.npz")
    scores=load(sub/f"margins_{fam}_PQ64_1.npz")
    original=load(sub/f"two_population_{fam}.npz")
    check(np.array_equal(r["index"],known["index"]) and (r["rank"]>0).all() and
          (upper["fold"]==-1).all() and (known["fold"]==-1).all(),"validation scope")
    boot=cfg["bootstrap"]
    kc,wk,nk=weights(known["identity"],boot["validation_known_seed"],boot["replicates"])
    uc,wu,nu=weights(upper["identity"],boot["validation_unknown_seed"],boot["replicates"])
    check((nk[0],nu[0],wk.shape,wu.shape)==(20563,12221,(2001,1000),(2001,248)),"role sizes")
    check(np.array_equal(nk[1:],original["n_k"]) and np.array_equal(nu[1:],original["n_u"]),"denominators")
    arms=[WholeTies(scores["u"][j],scores["k"][j],uc,kc,r["rank"]<=20)
          for j in (cfg["methods"].index(a) for a in ARMS)]
    trial,tp=replay(arms,wk,wu,nu//100,(ARMS.index(name),ARMS.index(ref)))
    check(np.array_equal(tp[1:],original["tp"]) and
          np.array_equal(trial[1:,0,0,0],original["fp"]), "independent eight-way replay")
    matched={z["method"]:z for z in rows("A_conditions") if z["family"]==fam and
             z["profile"]=="PQ64" and z["target"]=="1"}
    check(all(tp[0,j]==int(matched[m]["tp"]) and int(matched[m]["fp"])==122
              for j,m in enumerate(ARMS)), "original sample hit counts")
    check((trial[0,:,:,0]==122).all() and (np.diff(trial[0],axis=0)==0).all(),"point mismatch")
    result=metrics(fam,name,ref,trial,nk,nu)
    saved,=[z for z in rows("A_redraw") if z["family"]==fam and z["method"]==name and z["reference"]==ref]
    check(all(abs(float(saved[k])-result[0][k])<1e-12 for k in ("lo_pp","hi_pp","median_pp")), "published interval")
    if keep:
        with (run/(fam+"_review.npz")).open("xb") as f:
            np.savez_compressed(f,decisions=trial,n_k=nk,n_u=nu)
    return result


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--run",action="store_true")
    parser.add_argument("--output-root",type=Path,default=ROOT)
    parser.add_argument("--keep-raw-results",action=argparse.BooleanOptionalAction,default=True)
    opt=parser.parse_args()
    run=opt.output_root/NAME
    if not opt.run:
        print("plan",run, MATCHES)
        return
    check(all(not run.resolve().is_relative_to(p.resolve()) for p in (REPO,Path("F:/FaceX-Zoo"),RUN)),
          "external new output directory required")
    check(shutil.disk_usage(run.parent).free>1024**3,"free space")
    run.mkdir(exist_ok=False)
    start=time.monotonic()
    info=dict(id=NAME,begin=when(),input_manifest=SOURCE,code=sha(Path(__file__)),plan=PLAN,
              keep_raw_results=opt.keep_raw_results,scope="stage 1 post hoc sensitivity only",
              official=False,retuned=False,numpy=np.__version__)
    write(run/"begin.json",info)
    try:
        count=provenance()
        cfg=read(RUN/"checks/parameters.json")
        data=[]
        for fam in MATCHES:
            print(when(),fam,"replay",flush=True)
            data.extend(family(run,cfg,fam,opt.keep_raw_results))
            print(when(),fam,"2000/2000, 8 arms matched",flush=True)
        csv_out(run/"sensitivity.csv",data)
        guide=SUPPORT/"HOW_TO_READ.md"
        with (run/"HOW_TO_READ.md").open("xb") as f:f.write(guide.read_bytes())
        with zipfile.ZipFile(run/"summary.zip","x",compression=zipfile.ZIP_DEFLATED) as z:
            for n in ("HOW_TO_READ.md","sensitivity.csv","begin.json"):z.write(run/n,n)
        with zipfile.ZipFile(run/"summary.zip") as z:
            check(z.testzip() is None and all(z.read(k)==(run/k).read_bytes() for k in z.namelist()),"archive")
            bundle=dict(files=len(z.namelist()),bytes=(run/"summary.zip").stat().st_size,
                        approx_tokens=sum(z.getinfo(k).file_size for k in z.namelist())//3)
        check(provenance()==count and sha(Path(__file__))==info["code"],"source changed")
        hashes={p.name:sha(p) for p in run.iterdir()}
        full=dict(**info,end=when(),elapsed_s=time.monotonic()-start,source_files_checked=count,
                  original_draws_reproduced=4000,original_tp_counts_reproduced=32000,
                  status="completed",files=hashes,bundle=bundle)
        write(run/"run_manifest.json",full)
        pin=sha(run/"run_manifest.json")
        with (run/"COMPLETED").open("x",encoding="ascii") as f:f.write(pin+"\n")
        print("PASS",pin,flush=True)
    except BaseException:
        write(run/"HOLD.json",dict(time=when(),failure=traceback.format_exc(limit=6)))
        raise


if __name__=="__main__":
    main()

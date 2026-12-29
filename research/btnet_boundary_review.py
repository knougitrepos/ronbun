"""Read-only review of the completed paired development run, using only its saved outputs.
Windows: py -3.11 -B -X utf8 -m research.btnet_boundary_review [--emit]
No-argument verification is read-only. --emit writes new aggregate checks once.
"""
from __future__ import annotations
import argparse
import itertools
import os
from pathlib import Path
import zipfile
import numpy as np
from .btnet_boundary import contract as c
from .btnet_boundary.contract import need, pin, read, sha, rows

LOCK="a669335e678176c9fc0e48df1f47fc241cc69dfbbfc6c100c751cf430355c8c4"
RUN=c.outdir(c.NAME)
S=RUN/"summary"
V=RUN/"private"
K=RUN/"checks"
R=c.SUPPORT
DIRECTIONS=("14","28")
B=("FT","Parent")
PROFILES=("Origin","PQ32","PQ64","PQ128")


def zfile(p):
    with np.load(p,allow_pickle=False) as z:
        return {k:z[k] for k in z.files}


def check_files():
    cfg=c.config()
    m=c.completed(RUN,LOCK)
    need(m["code"]==c.code_hashes() and not m["official_test"] and not m["training"] and not m["refit"]
         and m["keep_raw_results"] and m["config_hash"]==sha(c.CONF) and m["protocol_hash"]==sha(c.PLAN),
         "locked contract")
    now={f.relative_to(RUN).as_posix() for f in RUN.rglob("*") if f.is_file()}
    need(now==set(m["files"])|{"run_manifest.json","COMPLETED"},"final file set")
    for key,item in m["files"].items():
        p=pin(RUN/key,item["sha256"])
        need(p.stat().st_size==item["bytes"],"retained lengths")
    previous=None
    for r,stage in zip(m["checks"],c.PHASES,strict=True):
        q=read(pin(K/(stage+".json"),r["sha256"]))
        need(q["phase"]==r["phase"]==stage and q["status"]=="PASS" and q["previous"]==previous
             and all(m["files"][key]==v for key,v in q["new"].items()),"broken chain")
        previous=r["sha256"]
    packs=read(S/"packages.json")["packages"]
    for name,r in packs.items():
        with zipfile.ZipFile(pin(S/name,r["sha256"])) as z:
            need(z.namelist()==r["members"] and z.testzip() is None and
                 all(Path(i).name==i and i.endswith((".md",".csv",".json")) and z.read(i)==(S/i).read_bytes()
                     for i in z.namelist()),"summary mismatch")
    a=rows(S/"fixed.csv")
    b=rows(S/"matched.csv")
    d=rows(S/"decomposition.csv")
    for title,table in [("fixed",a),("matched",b),("decomposition",d)]:
        for fam,pf in itertools.product(B,PROFILES):
            need([v for v in table if v["family"]==fam and v["profile"]==pf]==rows(S/f"{fam}_{pf}_{title}.csv"),
                 "filtered tables")
    e=cfg["experiment"]
    for table,guards,policies in [(a,e["guards"],e["policy"]),(b,["paired"],["update_norm"])]:
        keys=("family","profile","target","method","guard","policy","px")
        expected=set(itertools.product(B,PROFILES,map(str,e["target_pct"]),e["methods"],guards,policies,("14","15")))
        need(len(table)==len(expected) and {tuple(t[k] for k in keys) for t in table}==expected,"matrix")
    c.completed(c.PREV,cfg["pins"]["np_manifest"])
    c.completed(c.STORE/cfg["ground"]["sensitivity"],cfg["pins"]["np_review"])
    pin(read(pin(c.SUP/cfg["ground"]["sensitivity"]/"07_final.json",cfg["pins"]["np_review_final"]))["report"],
        cfg["pins"]["report_v2"])
    need(all(int(t["unused"])==0 and t["fp_budget"]==t["fp14"]==t["fp28"] for t in b),"observed tie budget")
    return dict(status="PASS",at=c.now(),input=LOCK,files=len(m["files"]),data_bytes=m["tracked_bytes"],
                charts_and_tables_input_count=len(a)+len(b),stages=len(m["checks"]),packages=len(packs),
                subset_tables=24,step1_report=cfg["pins"]["report_v2"],step1_manifest=cfg["pins"]["np_manifest"],
                no_change_to_original=True,official=False,refit=False,model_inference=False)


def losses(ok,threshold):
    """For TPs lost 14->28 or gained 14->28, examine *both* tests on the failed arm."""
    y=ok & threshold
    out={}
    for direction,a,b in [("lost",0,1),("gained",1,0)]:
        lost=y[a] & ~y[b]
        vals={"rank_only":lost & ~ok[b] & threshold[b],
              "threshold_only":lost & ok[b] & ~threshold[b],
              "both":lost & ~ok[b] & ~threshold[b]}
        need(sum(v.sum() for v in vals.values())==lost.sum(),"nonexclusive failures")
        out[direction]=int(lost.sum())
        out.update({direction+"_"+k:int(v.sum()) for k,v in vals.items()})
    return out


def keyrows(name):
    items=rows(S/(name+".csv"))
    return {(v["family"],v["profile"],int(v["px"])):v for v in items if
            v["target"]=="1" and v["method"]=="Global-safe" and
            ((v["guard"]=="cluster95" and v["policy"]=="fixed_item") or v["guard"]=="paired")}


def transitions():
    frozen=read(pin(c.PREV/"rules/frozen.json",c.config()["pins"]["frozen"]))
    shape=read(pin(c.PREV/"rules/selected.json",c.config()["pins"]["selected"]))
    fb=keyrows("fixed")
    fa=keyrows("matched")
    idx={role:zfile(V/f"index_{role}.npz") for role in c.ROLES}
    meta=[]
    levels=[]
    balance=[]
    for fam,pf in itertools.product(B,PROFILES):
        key=f"{fam}_{pf}_1"
        intercept=shape[key]["shape"]["Global-safe"]["value"]
        off=frozen[key]["Global-safe"]["cluster95"]["offset"]
        q=zfile(V/f"search_{fam}_Kd_{pf}.npz")
        u=zfile(V/f"search_{fam}_fit_{pf}.npz")
        rk=q["rank"]
        kscore=q["score"].astype(float)-intercept
        uscore=u["score"].astype(float)-intercept
        kpass=(rk<=20)&(kscore>=off)
        upass=uscore>=off
        if pf=="PQ64":
            for role,v in [("Kd",kpass),("fit",upass)]:
                x=idx[role]
                ids=x["identity"]
                side=x["side"]
                both=np.intersect1d(ids[side==14],ids[side==15])
                for scope,z in [("all",np.ones(len(side),bool)),("common",np.isin(ids,both))]:
                    for px in [14,15]:
                        m=z&(side==px)
                        known,labels,n=np.unique(ids[m],return_counts=True,return_inverse=True)
                        for j,branch in enumerate((14,28)):
                            accepted=v[j,m]
                            by_id=np.bincount(labels,weights=accepted)
                            balance.append(dict(family=fam,role=role,scope=scope,px=px,branch=branch,n=len(accepted),
                                 ids=len(known),hits=int(accepted.sum()),images_pct=100*accepted.mean(),
                                 equal_ids_pct=100*(by_id/n).mean(),hit_ids=int((by_id>0).sum()),
                                 top5_hits=int(np.sort(by_id)[-5:].sum()),single_image_ids=int((n==1).sum())))
        for px in (14,15):
            km=idx["Kd"]["side"]==px
            um=idx["fit"]["side"]==px
            k=kscore[:,km]
            uval=uscore[:,um]
            ids=idx["fit"]["identity"][um]
            elig=rk[:,km]<=20
            cap=int(um.sum())//100
            for kind,r in (("B",fb[fam,pf,px]),("A",fa[fam,pf,px])):
                threshold=np.repeat(off,2) if kind=="B" else np.array([float(r["cut"+j]) for j in DIRECTIONS])
                high=k>=threshold[:,None]
                reject=uval>=threshold[:,None]
                parts=losses(elig,high)
                need(parts["lost"]==int(r["tp_removed"]) and parts["gained"]==int(r["tp_added"]),"transition parity")
                record=dict(family=fam,profile=pf,px=px,protocol=kind,nk=int(km.sum()),nu=int(um.sum()),cap=cap)
                for j,s in enumerate(DIRECTIONS):
                    qualified=elig[j]&high[j]
                    n=int(qualified.sum())
                    count=int(reject[j].sum())
                    need(n==int(r["tp"+s]) and count==int(r["fp"+s]),"independent decision")
                    record.update({"tp"+s:n,"fp"+s:count,"top20_"+s:int(elig[j].sum()),
                                   "fail_rank"+s:int((~elig[j]).sum()),"fail_score_inside"+s:int((elig[j]&~high[j]).sum())})
                    order=np.argsort(-uval[j],kind="stable")
                    upper=uval[j,order[cap-1]]
                    edge=uval[j,order[cap]]
                    if kind=="A":
                        need(count==cap and np.nextafter(edge,np.inf)==threshold[j] and upper>edge,"FP order")
                    tail=ids[order[:cap]]
                    levels.append(dict(family=fam,profile=pf,px=px,protocol=kind,branch=int(s),tp=n,fp=count,
                           base=intercept,residual_cut=threshold[j],effective_cut=intercept+threshold[j],
                           last_budget_score=intercept+upper,first_excess_score=intercept+edge,
                           ids_in_top_budget=len(np.unique(tail)),most_in_top_budget=int(np.unique(tail,return_counts=True)[1].max()),
                           strict_pass_rank_count=int((k[j,elig[j]]>=threshold[j]).sum()),
                           n_genuine=int(km.sum()),n_unknown=int(um.sum())))
                meta.append({**record,**parts})
    need(len(meta)==32 and len(levels)==64 and len(balance)==32,"transition completeness")
    return {"transitions":meta,"cutoffs":levels,"identity_balance":balance}


def direct_draw(margins,n):
    """Expanded draws, sorted order statistics for both branches, strict first excluded score."""
    values=np.sort(margins,axis=1)[:,::-1]
    while True:
        first_excluded=values[:,n]
        before=np.count_nonzero(values>first_excluded[:,None],axis=1)
        if min(before)==n:
            return n,first_excluded
        need(min(before)<n,"tie descent")
        n=int(min(before))


def reread_A(fam,px,boot):
    index={a:zfile(V/f"index_{a}.npz") for a in c.ROLES}
    old=zfile(V/f"redraw_{fam}_{px}.npz")["counts"]
    margin=zfile(V/f"margin_{fam}_PQ64_1.npz")
    mask={role:v["side"]==px for role,v in index.items()}
    k=margin["Kd"][1,0][:,mask["Kd"]]
    u=margin["fit"][1,0][:,mask["fit"]]
    rank=zfile(V/f"search_{fam}_Kd_PQ64.npz")["rank"][:,mask["Kd"]]
    lookup={}
    for role in c.ROLES:
        ids=index[role]["identity"][mask[role]]
        members=np.unique(ids)
        groups=[np.flatnonzero(ids==p) for p in members]
        rng=np.random.default_rng(boot["seed_"+role]+100*px)
        draws=rng.choice(len(groups),size=(len(old),len(groups)),replace=True)
        lookup[role]=(groups,draws)
    for i,stored in enumerate(old):
        ix,iy=[np.concatenate([g[j] for j in draw[i]]) for g,draw in lookup.values()]
        budget=len(iy)//100
        count,cutoff=direct_draw(u[:,iy],budget)
        totals=np.count_nonzero((k[:,ix]>cutoff[:,None])&(rank[:,ix]<=20),axis=1)
        need(list(stored)==[len(ix),len(iy),budget,count,*totals],"whole-tie empirical redraw")
    return len(old)


def independent_ci(boot):
    """Sample group totals by explicit identity lookup to verify the primary intervals."""
    allrows=[v for v in rows(S/"decomposition.csv") if v["profile"]=="PQ64" and
             (v["metric"]=="rank20_pct" or (v["method"]=="Global-safe" and v["policy"]=="fixed_item"))]
    nchecks=0
    err=0.
    for row in allrows:
        fam=row["family"]
        a=row["role"]
        q=zfile(V/f"index_{a}.npz")
        ids=q["identity"]
        px=q["side"]
        if row["metric"]=="rank20_pct":
            data=zfile(V/f"search_{fam}_Kd_PQ64.npz")["rank"]<=20
        else:
            pack=zfile(V/f"fixed_{fam}_PQ64_1.npz")[a][2,0,0]
            data=np.unpackbits(pack,axis=-1)[:,:len(ids)].astype(bool)
        same=row["weighting"]=="common_ids"
        names=np.intersect1d(ids[px==14],ids[px==15]) if same else np.unique(ids)
        rng=np.random.default_rng(boot[("paired_" if same else "seed_")+a])
        draws=rng.choice(names,size=(boot["reps"],len(names)),replace=True)
        take=np.searchsorted(names,draws)
        means=[]
        for size in (14,15):
            mass=np.array([(ids==name)&(px==size) for name in names])
            count=mass.sum(1)
            for branch in data:
                hits=np.count_nonzero(mass&branch,axis=1)
                if same:
                    average=(hits/count)[take].mean(1)*100.
                else:
                    average=hits[take].sum(1)*100./count[take].sum(1)
                means.append(average)
        s,t,x,y=means
        results=dict(m14_14=s,m14_28=t,m15_14=x,m15_28=y,route_at14=t-s,route_at15=y-x,
                     size_at14=x-s,size_at28=y-t,natural=y-s,route=(y+t-x-s)/2,
                     size=(x+y-t-s)/2,interaction=s+y-x-t)
        for k,v in results.items():
            l,h=np.percentile(v,[2.5,97.5])
            diff=max(abs(l-float(row[k+"_lo"])),abs(h-float(row[k+"_hi"])))
            need(diff<=1e-10,"CI mismatch")
            err=max(diff,err)
            nchecks+=1
    need(nchecks==144,"primary coverage")
    return nchecks,float(err)


def run_review(emit=False):
    log=check_files()
    print("chain + files",log["stages"],log["files"],flush=True)
    boot=c.config()["bootstrap"]
    report=transitions()
    log["ci_intervals"],log["max_ci_discrepancy_pp"]=independent_ci(boot)
    print("primary paired intervals",log["ci_intervals"],log["max_ci_discrepancy_pp"],flush=True)
    redrawn=0
    for fam in B:
        for px in (14,15):
            redrawn+=reread_A(fam,px,boot)
            print("A individual redraws",fam,px,redrawn,flush=True)
    need(redrawn==8000,"A redraw count")
    log.update(A_draws=redrawn,source=sha(Path(__file__)),finish=c.now(),new_bootstrap_replicates=0,
               result_scope="audit the saved contrasts and intervals only, no model selection or tuning",
               checks="expanded identity draws and a strict > comparison on the first excluded score",
               tables={k:len(v) for k,v in report.items()})
    if emit:
        spec=read(R/"05_review_plan.json")
        need(spec["original"]==LOCK and not (R/"05_validation.json").exists(),"independent output gate")
        log["files_sha256"]={k:c.table(R/("05_"+k+".csv"),v) for k,v in report.items()}
        c.write(R/"05_validation.json",log)
    print("PASS",log["tables"],flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--emit",action="store_true")
    run_review(parser.parse_args().emit)

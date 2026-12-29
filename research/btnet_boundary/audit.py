"""Reconstruct every count and the designated contrasts from locked arrays, not formatted text."""
from __future__ import annotations
import numpy as np
from . import contract as c
from .contract import need,rows,read
from .source import npz
from .retrieve import cuts


def close(a,b):
    need(abs(float(a)-float(b))<1.e-9,"summary number mismatch")


def calc_rates(pop,y):
    ids=np.unique(pop)
    return np.array([y[:,pop==i].mean(1) for i in ids])


def decomp_check(row,values,index):
    per=[]
    common=set.intersection(*[set(index["identity"][index["side"]==p]) for p in [14,15]])
    for px in (14,15):
        subset=index["side"]==px
        if row["weighting"]=="images":
            est=values[:,subset].mean(1)
        else:
            same=subset&np.isin(index["identity"],list(common))
            est=calc_rates(index["identity"][same],values[:,same]).mean(0)
        per.extend(est)
    a,b,d,e=per
    for k,v in dict(m14_14=a,m14_28=b,m15_14=d,m15_28=e,route_at14=b-a,route_at15=e-d,
                    size_at14=d-a,size_at28=e-b,natural=e-a,route=(b+e-a-d)/2,
                    size=(d+e-a-b)/2,interaction=e-d-b+a).items():
        close(row[k],v)
        need(float(row[k+"_lo"])<=float(row[k+"_hi"]) and np.isfinite(float(row[k+"_lo"]))
             and np.isfinite(float(row[k+"_hi"])),"interval order")


def check_event(row,role,mask,expected,frozen,record,rank):
    prefix="tp" if role=="Kd" else "fp"
    cap=int(row["target"])*int(row["nu"])//100
    cnt=0
    for arm,r in enumerate(("14","28")):
        yes=expected[arm,mask]
        need(np.array_equal(yes,frozen[arm,mask]),"individual replay")
        hits=np.count_nonzero(yes)
        need(hits==int(row[prefix+r]),"summary hits")
        close(100*hits/len(yes),row[prefix+"ir_pct"+r])
        need(len(yes)==int(row["nk" if prefix=="tp" else "nu"]),"denominator")
        if role=="fit":
            need(str(hits<=cap)==row["met"+r] and int(row["fp_budget"])==cap,"unrounded target")
            ids=record["identity"][mask]
            _,lab=np.unique(ids,return_inverse=True)
            n=np.bincount(lab)
            w=np.bincount(lab,weights=yes,minlength=len(n))
            need(int(sum(sorted(w)[-5:]))==int(row["fp_top5"+r]) and
                 int(w.max())==int(row["fp_largest"+r]) and np.count_nonzero(w)==int(row["fp_id_count"+r]),"concentration")
            close(100*(w/n).mean(),row["fpir_id_pct"+r])
        else:
            s=rank[arm,mask]
            need((s>20).sum()==int(row["rank_fail"+r]) and
                 ((s<=20)&~yes).sum()==int(row["threshold_fail"+r]),"rank failure")
        cnt+=len(yes)
    delta=expected[1,mask].astype(int)-expected[0,mask]
    need((delta>0).sum()==int(row[prefix+"_added"]) and (delta<0).sum()==int(row[prefix+"_removed"])
         and delta.sum()==int(row["delta_"+prefix]),"paired transitions")
    close(100*delta.mean(),row["delta_"+prefix+"ir_pp"])
    return cnt


def audit(run,cfg):
    sub,_=cuts(run)
    exp=cfg["experiment"]
    fixed=rows(run/"summary/fixed.csv")
    matched=rows(run/"summary/matched.csv")
    decom=rows(run/"summary/decomposition.csv")
    keys=("family","profile","target","method","guard","policy","px")
    lookup={tuple(r[k] for k in keys):r for r in fixed+matched}
    dkeys=("family","profile","role","method","policy","metric","weighting")
    ds={tuple(r[k] for k in dkeys):r for r in decom}
    # 5 retrieval metrics x 8 model/profile pairs plus 4 raw norm endpoints.
    # Each endpoint has two weightings, as do the 448 fixed operating-point contrasts.
    need(len(lookup)==len(fixed)+len(matched)==6272 and len(ds)==len(decom)==2*(40+4+448),"audit unique cells")
    frozen=read(c.PREV/"rules/frozen.json")
    reads=0
    da=0
    for fam in exp["family"]:
        for pf in exp["profile"]:
            ss={role:npz(run/"private"/f"search_{fam}_{role}_{pf}.npz") for role in c.ROLES}
            rank=ss["Kd"]["rank"]
            eligible=rank<=20
            for a in c.ROLES:
                metrics={"true_score" if a=="Kd" else "max_score":ss[a]["score"].astype(float)}
                if a=="Kd":
                    metrics.update(rank1_pct=100.*(rank==1),rank20_pct=100.*eligible,true_rank=rank.astype(float))
                if pf=="Origin":
                    metrics.update(raw_norm=npz(run/"private"/f"geometry_{fam}_{a}.npz")["norm"])
                for kind,array in metrics.items():
                    for w in ("images","common_ids"):
                        decomp_check(ds[fam,pf,a,"score","score",kind,w],array,sub[a]);da+=1
            for t in exp["target_pct"]:
                tag=f"{fam}_{pf}_{t}"
                margin=npz(run/"private"/f"margin_{tag}.npz")
                pfixed=npz(run/"private"/f"fixed_{tag}.npz")
                pmatched=npz(run/"private"/f"matched_{tag}.npz")
                for role,info in sub.items():
                    n=len(info["vi"])
                    observed=np.unpackbits(pfixed[role],axis=-1,count=n).astype(bool)
                    diagnostic=np.unpackbits(pmatched[role],axis=-1,count=n).astype(bool)
                    need(observed.shape==(3,2,14,2,n) and diagnostic.shape==(14,2,n),"packing")
                    for j,m in enumerate(exp["methods"]):
                        for h,pol in enumerate(exp["policy"]):
                            for g,b in enumerate(exp["guards"]):
                                v=margin[role][h,j]>=frozen[tag][m][b]["offset"]
                                if role=="Kd":v&=eligible
                                if t==1 and b=="cluster95":
                                    metric="tpir_pct" if role=="Kd" else "fpir_pct"
                                    for w in ("images","common_ids"):
                                        decomp_check(ds[fam,pf,role,m,pol,metric,w],100.*v,info);da+=1
                                for x in (14,15):
                                    q=lookup[fam,pf,str(t),m,b,pol,str(x)]
                                    reads+=check_event(q,role,info["side"]==x,v,observed[g,h,j],info,rank)
                        for x in (14,15):
                            q=lookup[fam,pf,str(t),m,"paired","update_norm",str(x)]
                            v=margin[role][1,j]>=np.array([float(q["cut14"]),float(q["cut28"])])[:,None]
                            if role=="Kd":v&=eligible
                            reads+=check_event(q,role,info["side"]==x,v,diagnostic[j],info,rank)
                            need(q["fp14"]==q["fp28"] and int(q["fp14"])+int(q["unused"])==int(q["fp_budget"]),
                                 "paired FP")
            print(c.now(),"audit",fam,pf,reads,"binary decisions",flush=True)
    need(reads==2*3296*(2688+448) and da==len(ds),"review scope")
    for row in rows(run/"summary/matched_redraw.csv"):
        z=npz(run/"private"/f"redraw_{row['family']}_{row['px']}.npz")["counts"]
        nk,nu,cap,fp,left,right=z.T
        need(len(z)==2000 and (fp<=cap).all() and np.array_equal(nu//100,cap),"paired draw counts")
        d=(right-left)*100/nk
        for col,v in zip(("delta_lo_pp","delta_median_pp","delta_hi_pp"),np.percentile(d,[2.5,50,97.5])):
            close(row[col],v)
    controls=rows(run/"summary/natural_A.csv")+rows(run/"summary/natural_B.csv")
    need(len(controls)==128 and all(int(r["decision_mismatch"])==0 for r in controls),"controls")
    primary=[v for v in fixed if (v["profile"],v["target"],v["guard"],v["method"],v["policy"])==
             ("PQ64","1","cluster95","Global-safe","fixed_item")]
    need(len(primary)==4,"primary scope")
    c.table(run/"summary/primary.csv",primary)
    return dict(binary_decisions=reads,reconstructed_means=da,paired_rows=len(lookup),
                natural_decisions_per_policy=sum(int(x["checks_each_policy"]) for x in controls),
                matched_draws=8000,official=False,fit_used=False,outer_tests=0)

"""Route counterfactuals only. No fit, no update of saved rules, no official data."""
from __future__ import annotations
import numpy as np

from research.btnet_np.allocation import Queries,apply_all,common_boundaries
from . import contract as c
from .contract import need,table,read
from .metrics import Population,change,summarize,two_thresholds,matched_redraw
from .source import save,npz
from .retrieve import cuts

ROLES=c.ROLES


def native(a,side):
    need(a.shape[-2:]==(2,len(side)),"native shape")
    return a[...,(side==15).astype(int),np.arange(len(side))]


def policy_margin(q,block,methods):
    values=apply_all(block,q)
    return np.stack([values[name] for name in methods])


def margins(fam,pf,t,block,role,sub,x,search,geom,methods,limit):
    vi=sub["vi"]
    ref=npz(c.PREV/"private"/f"validation_{fam}_{role}_{pf}.npz")
    row="k" if role=="Kd" else "u"
    original=npz(c.PREV/"private"/f"margins_{fam}_{pf}_{t}.npz")[row][:,vi]
    features={k:x[k][vi] for k in ("log2_res","fiqa_score","raw_norm")}
    q=Queries(sub["identity"],x["group"][vi],x["fold"][vi],ref["score"][vi].astype(np.float64),
              ref["rank"][vi],features,sub["ro"])
    need(np.max(abs(original-policy_margin(q,block,methods)))<=limit and np.all(q.fold==-1),"old margin/partition replay")
    both=[]
    for arm in (0,1):
        forced=Queries(q.identity,q.group,q.fold,search["score"][arm].astype(np.float64),
                       search["rank"][arm],dict(features),q.index)
        constant=policy_margin(forced,block,methods)
        need(np.max(abs((constant-forced.score)-(original-q.score)))<=limit,"fixed item changed")
        forced.feats["raw_norm"]=geom["norm"][arm].astype(np.float32).astype(np.float64)
        updated=policy_margin(forced,block,methods)
        same=[j for j,name in enumerate(methods) if name not in ("C","D","NP-C","NP-D","NP-C-full","NP-D-full")]
        need(np.array_equal(updated[same],constant[same]),"unexpected norm effect")
        both.append(np.stack([constant,updated]))
    out=np.stack(both,axis=2)
    need(np.isfinite(out).all() and out.shape==(2,len(methods),2,len(vi)),"margin axes")
    return out


def verify_previous(tag,guard,cached,sub,forced):
    """Exact match for previously fixed decisions, with original full-development masks."""
    kind="A" if guard=="matched" else "B"
    saved=npz(c.PREV/"private"/f"decision_{kind}_{tag}_{guard}.npz")
    totals=[]
    for role,s in zip(ROLES,("k","u")):
        vi=sub[role]["vi"]
        expected=np.unpackbits(saved[s],axis=1)[:,vi].astype(bool)
        hits=native(forced[role],sub[role]["side"])
        need(hits.shape==(2,len(expected),len(vi)) and (hits==expected[None]).all(),"native decision drift "+tag+" "+guard)
        need(np.array_equal(expected.sum(1),cached[s]),"count recovery")
        totals.append(int(expected.size))
    return sum(totals)


def score_diagnostics(meta,sub,s,geom,pop,records,decomp):
    role=meta["role"]
    rank=s["rank"]
    k=role=="Kd"
    values={"true_score" if k else "max_score":s["score"].astype(float)}
    if k:
        values["rank20_pct"]=100.*(rank<=20)
        values["rank1_pct"]=100.*(rank==1)
        values["true_rank"]=rank.astype(float)
    if meta["profile"]=="Origin":
        values["raw_norm"]=geom["norm"]
    for metric,arr in values.items():
        decomp.extend(pop.decompose(dict(**meta,method="score",policy="score",metric=metric),arr))
    for group in (14,15):
        m=sub["side"]==group
        sc=s["score"][:,m].astype(float)
        diff=sc[1]-sc[0]
        records.append(dict(**meta,px=group,n=int(m.sum()),ids=int(len(np.unique(sub["identity"][m]))),
                 score14=float(sc[0].mean()),score28=float(sc[1].mean()),score_delta=float(diff.mean()),
                 median_change=float(np.median(diff)),increased=int((diff>0).sum()),decreased=int((diff<0).sum()),
                 exactly_equal=int((diff==0).sum()),winner_swaps=int((s["winner"][1,m]!=s["winner"][0,m]).sum())))
    if not k:
        need(not rank.any(),"non-mated rank sentinel")


def switches(meta,px,arr):
    rank=arr["rank"]
    inside=rank<=20
    pos,neg=change(inside)
    return dict(**meta,px=px,n=rank.shape[1],top20_14=int(inside[0].sum()),top20_28=int(inside[1].sum()),
                top20_enter=pos,top20_exit=neg,top1_14=int((rank[0]==1).sum()),top1_28=int((rank[1]==1).sum()),
                better=int((rank[1]<rank[0]).sum()),worse=int((rank[1]>rank[0]).sum()),
                unchanged=int((rank[0]==rank[1]).sum()))


def fixed(run,cfg):
    exp=cfg["experiment"]
    methods=exp["methods"]
    private=run/"private"
    frozen=read(c.PREV/"rules/frozen.json")
    selected=read(c.PREV/"rules/selected.json")
    sub,_=cuts(run)
    pop={role:Population(sub[role],cfg["bootstrap"],role) for role in ROLES}
    counts=[];sc_rows=[];changes=[];parts=[];controls=[];norm_changes=[]
    for fam in exp["family"]:
        feat={a:npz(c.PREV/"private"/f"validation_{fam}_{a}_features.npz") for a in ROLES}
        geom={a:npz(private/f"geometry_{fam}_{a}.npz") for a in ROLES}
        for pf in exp["profile"]:
            meta={"family":fam,"profile":pf}
            search={a:npz(private/f"search_{fam}_{a}_{pf}.npz") for a in ROLES}
            for a in ROLES:
                score_diagnostics(dict(**meta,role=a),sub[a],search[a],geom[a],pop[a],sc_rows,parts)
            rank=search["Kd"]["rank"]
            for px in (14,15):
                changes.append(switches(meta,px,{"rank":rank[:,sub["Kd"]["side"]==px]}))
            eligible=(rank>=1)&(rank<=20)
            for t in exp["target_pct"]:
                tag=f"{fam}_{pf}_{t}"
                margin={a:margins(fam,pf,t,selected[tag],a,sub[a],feat[a],search[a],geom[a],methods,
                                  cfg["gates"]["margin_replay"]) for a in ROLES}
                save(private/f"margin_{tag}.npz",**margin)
                pack={a:[] for a in ROLES}
                last=None
                for guard in exp["guards"]:
                    offs=np.array([frozen[tag][m][guard]["offset"] for m in methods])[None,:,None,None]
                    events={a:margin[a]>=offs for a in ROLES}
                    events["Kd"]&=eligible[None,None]
                    if last is not None:
                        need(all(not (events[a]&~last[a]).any() for a in ROLES),"guard inclusion")
                    last=events
                    reference={s:native(events[a][0],sub[a]["side"]).sum(1) for a,s in zip(ROLES,("k","u"))}
                    checked=verify_previous(tag,guard,reference,sub,events)
                    controls.append(dict(**meta,target=t,guard=guard,checks_each_policy=checked,decision_mismatch=0))
                    for a in ROLES:
                        pack[a].append(np.packbits(events[a],axis=-1))
                    for j,m in enumerate(methods):
                        for h,policy in enumerate(exp["policy"]):
                            scope=dict(**meta,target=t,method=m,guard=guard,policy=policy)
                            k=events["Kd"][h,j]
                            u=events["fit"][h,j]
                            for i in range(2):
                                counts.append(summarize(i,scope,pop,k,u,rank))
                            if t==1 and guard=="cluster95":
                                for a,metric in (("Kd","tpir_pct"),("fit","fpir_pct")):
                                    parts.extend(pop[a].decompose(dict(**meta,role=a,method=m,policy=policy,
                                                             metric=metric),events[a][h,j]*100.))
                        if m in ("C","NP-C","D","NP-D","NP-C-full","NP-D-full"):
                            for a in ROLES:
                                side=sub[a]["side"]
                                flip=np.stack([native(v,29-side) for v in events[a][:,j]])
                                pos,neg=change(flip)
                                norm_changes.append(dict(**meta,target=t,method=m,guard=guard,role=a,
                                    update_added=pos,update_removed=neg,net=pos-neg))
                save(private/f"fixed_{tag}.npz",**{a:np.stack(v) for a,v in pack.items()})
            print(c.now(),"B",fam,pf,len(counts),"/5376 paired rows",flush=True)
    need(len(counts)==5376 and len(controls)==96 and len(changes)==16 and len(sc_rows)==32,"fixed counts")
    for name,items in [("fixed",counts),("natural_B",controls),("scores",sc_rows),("ranks",changes),
                       ("decomposition",parts),("norm_policy",norm_changes)]:
        table(run/"summary"/(name+".csv"),items)
    return dict(paired=len(counts),cells=2*len(counts),old_decisions_checked_per_policy=sum(r["checks_each_policy"] for r in controls),
                native_mismatches=0,bootstrap=len(parts),reps=cfg["bootstrap"]["reps"])


def matched(run,cfg):
    exp=cfg["experiment"]
    need((run/"checks/fixed.json").is_file(),"B first")
    sub,_=cuts(run)
    pop={a:Population(sub[a],cfg["bootstrap"],a) for a in ROLES}
    private=run/"private"
    previous={(x["family"],x["profile"],int(x["target"]),x["method"]):float(x["offset"])
              for x in c.rows(c.PREV/"summary/A_conditions.csv")}
    counts=[];controls=[];draws=[]
    for fam in exp["family"]:
        for pf in exp["profile"]:
            rank=npz(private/f"search_{fam}_Kd_{pf}.npz")["rank"]
            eligible=(rank>=1)&(rank<=20)
            for t in exp["target_pct"]:
                tag=f"{fam}_{pf}_{t}"
                data=npz(private/f"margin_{tag}.npz")
                offs=np.array([previous[fam,pf,t,m] for m in exp["methods"]])[None,:,None,None]
                old={a:data[a]>=offs for a in ROLES}
                old["Kd"]&=eligible[None,None]
                ref={s:native(old[a][0],sub[a]["side"]).sum(1) for a,s in zip(ROLES,("k","u"))}
                checked=verify_previous(tag,"matched",ref,sub,old)
                controls.append(dict(family=fam,profile=pf,target=t,checks_each_policy=checked,decision_mismatch=0))
                k,u=data["Kd"][1],data["fit"][1]
                hits=np.zeros_like(k,dtype=bool)
                fa=np.zeros_like(u,dtype=bool)
                for i,px in enumerate((14,15)):
                    km=pop["Kd"].masks[i]
                    um=pop["fit"].masks[i]
                    cap=int(um.sum())*t//100
                    for j,m in enumerate(exp["methods"]):
                        kval=k[j][:,km]
                        uval=u[j][:,um]
                        fp,cut=two_thresholds(uval,np.ones(uval.shape[1],dtype=int),cap)
                        nn,reference=common_boundaries(list(uval),cap)
                        need(fp==nn and np.array_equal(cut,reference),"paired diagnostic cross-check")
                        hits[j][:,km]=eligible[:,km]&(kval>=cut[:,None])
                        fa[j][:,um]=uval>=cut[:,None]
                        key=dict(family=fam,profile=pf,target=t,method=m,guard="paired",policy="update_norm")
                        rec=summarize(i,key,pop,hits[j],fa[j],rank)
                        need(rec["fp14"]==rec["fp28"]==fp<=cap,"matched counts")
                        rec.update(cut14=float(cut[0]),cut28=float(cut[1]),unused=cap-fp)
                        counts.append(rec)
                        if pf=="PQ64" and t==1 and m=="Global-safe":
                            stats,raw=matched_redraw(kval,uval,rank[:,km],pop["Kd"].sid[km],pop["fit"].sid[um],
                                                      cfg["bootstrap"],px,t)
                            draws.append(dict(**key,px=px,**stats))
                            save(private/f"redraw_{fam}_{px}.npz",counts=raw)
                save(private/f"matched_{tag}.npz",Kd=np.packbits(hits,axis=-1),fit=np.packbits(fa,axis=-1))
            print(c.now(),"A",fam,pf,len(counts),"/896 paired rows",flush=True)
    need(len(counts)==896 and len(controls)==32 and len(draws)==4,"matched matrix")
    for name,records in [("matched",counts),("natural_A",controls),("matched_redraw",draws)]:
        table(run/"summary"/(name+".csv"),records)
    return dict(paired=len(counts),cells=len(counts)*2,old_decisions_checked_per_policy=sum(r["checks_each_policy"] for r in controls),
                native_mismatches=0,redrawn=len(draws),no_refit=True)

"""Conditional ID resampling, one-shot fixed validation, then matched-FP diagnostics."""
from __future__ import annotations
import math
import numpy as np
from .allocation import apply_all, common_boundaries, budget, queries, key
from .guard import draws
from .contract import now,read,load,save,table,require

PAIRS = (("NP","Global-safe"),("NP-C","C"),("NP-FBCC","FBCC"),("NP-D","D"),
         ("NP","Equal-U"),("NP","FBCC"),("NP-C","FBCC"),("NP-D","NP-C"),
         ("NP-full","Global-safe"),("NP-C-full","C"),("NP-FBCC-full","FBCC"),("NP-D-full","D"),
         ("FBCC","Constant"),("D","C"),("NP-C","NP"),("NP-FBCC","NP"))
PRIMARY = ("Global-safe","NP","C","NP-C","FBCC","NP-FBCC","D","NP-D")


def interval(values):
    return tuple(float(v) for v in np.quantile(values,[.025,.975]))


class Panel:
    def __init__(self,q,n,seed):
        self.group=q.group
        self.n=len(q)
        self.cluster,self.w,self.den=draws(q.identity,n,seed)
        self.sizes=np.bincount(self.cluster)
        self.n_g=np.bincount(q.group,minlength=3)
        require(self.n_g.min()>0,"missing validation group")

    def stats(self,mask):
        require(mask.shape==(self.n,) and mask.dtype==np.bool_,"decision shape")
        counts=np.bincount(self.cluster[mask],minlength=self.w.shape[1]).astype(np.int32)
        n=int(mask.sum())
        bygroup=np.bincount(self.group[mask],minlength=3)
        simulation=(self.w@counts)*100./self.den
        lo,hi=interval(simulation)
        result=dict(n=self.n,hits=n,rate=100*n/self.n,lo=lo,hi=hi,
                    macro=100*np.mean(counts/self.sizes),contrib=int((counts>0).sum()),
                    max_count=int(counts.max()),top5=int(np.sort(counts)[-5:].sum()),
                    low2=100*(n+bygroup[0])/(self.n+self.n_g[0]),
                    high2=100*(n+bygroup[2])/(self.n+self.n_g[2]))
        return result,simulation,bygroup


def paired(x,y,den):
    nx,ny=x["k"],y["k"]
    hit=int(np.count_nonzero(nx & ~ny))
    miss=int(np.count_nonzero(ny & ~nx))
    lo,hi=interval(x["ksim"]-y["ksim"])
    ulo,uhi=interval(x["usim"]-y["usim"])
    return dict(gained=hit,lost=miss,delta_tp=hit-miss,delta_tpir_pp=100*(hit-miss)/den,
                ci_low_pp=lo,ci_high_pp=hi,delta_fp=x["fp"]-y["fp"],
                delta_fpir_pp=x["fpir_pct"]-y["fpir_pct"],fp_ci_low_pp=ulo,fp_ci_high_pp=uhi,
                both_met=x["met"] and y["met"])


def vector_rates(values, cdf, limits):
    # cdf rows are inclusive replicate counts at complete tie groups, descending.
    ix=np.fromiter((np.searchsorted(row,b,side="right") for row,b in zip(cdf,limits)),
                   dtype=np.int64,count=len(limits))
    require((ix<len(values)).all(),"bootstrap endpoint")
    fp=np.where(ix>0,cdf[np.arange(len(ix)),ix-1],0)
    return fp,np.nextafter(values[ix],np.inf)


def two_sided_redraw(k,u,elig,kr,ur,t):
    """Re-estimate the common matched boundary for each draw of both identity populations."""
    rounds=len(u.w)
    orders=[]
    for a,b in zip(kr,ur,strict=True):
        order=np.argsort(-b,kind="stable")
        ends=np.r_[np.flatnonzero(np.diff(b[order])!=0),len(b)-1]
        ik=np.flatnonzero(elig)
        ik=ik[np.argsort(a[ik],kind="stable")]
        orders.append((b[order[ends]],u.cluster[order],ends,a[ik],k.cluster[ik]))
    fp_all=[];tp_all=[]
    for lo in range(0,rounds,64):
        sl=slice(lo,min(rounds,lo+64))
        current=(u.den[sl]*t)//100
        cdfs=[np.cumsum(u.w[sl][:,ic],axis=1,dtype=np.int32)[:,ends] for vals,ic,ends,_,_ in orders]
        while True:
            candidates=[vector_rates(rec[0],cdf,current) for rec,cdf in zip(orders,cdfs)]
            nxt=np.min([rec[0] for rec in candidates],axis=0)
            if np.array_equal(nxt,current):break
            require((nxt<=current).all(),"bootstrap common FP")
            current=nxt
        tp=[]
        for (_,_,_,ks,kc),(_,bounds) in zip(orders,candidates,strict=True):
            count=np.cumsum(k.w[sl][:,kc],axis=1,dtype=np.int32)
            count=np.pad(count,((0,0),(1,0)))
            j=np.searchsorted(ks,bounds,side="left")
            tp.append(count[:,-1]-count[np.arange(len(j)),j])
        fp_all.append(current)
        tp_all.append(np.column_stack(tp))
    f=np.concatenate(fp_all)
    h=np.vstack(tp_all)
    require((100*f<=t*u.den).all(),"bootstrap overspend")
    return f,h


def redraw_rows(run,fam,t,kp,up,k,kr,ur,methods):
    idx=[methods.index(m) for m in PRIMARY]
    f,h=two_sided_redraw(kp,up,k.eligible,kr[idx],ur[idx],t)
    save(run/"private"/f"two_population_{fam}.npz",fp=f,tp=h,n_k=kp.den,n_u=up.den)
    out=[]
    for name,control in PAIRS:
        if name not in PRIMARY or control not in PRIMARY:continue
        delta=(h[:,PRIMARY.index(name)]-h[:,PRIMARY.index(control)])*100./kp.den
        lo,hi=interval(delta)
        out.append(dict(family=fam,profile="PQ64",target=t,method=name,reference=control,draws=len(f),
            lo_pp=lo,median_pp=float(np.median(delta)),hi_pp=hi,positive_share=float(np.mean(delta>0)),
            fp_min=int(f.min()),fp_max=int(f.max()),draws_under_budget=int((f<up.den*t//100).sum())))
    return out


def summaries(prefix,kp,up,k,accept,fa,offset,guard,safety_row):
    x,ksim,khits=kp.stats(accept)
    y,usim,uhits=up.stats(fa)
    rank_fail=int((~k.eligible).sum())
    tf=int((k.eligible & ~accept).sum())
    require(not (accept & ~k.eligible).any() and rank_fail+tf+x["hits"]==len(k),"TP decomposition")
    b=budget(up.n,prefix["target"])
    met=y["hits"]<=b
    main=dict(**prefix,guard=guard,offset=offset,n_k=kp.n,n_u=up.n,fp_budget=b,fp=y["hits"],
          fpir_pct=y["rate"],fpir_lo=y["lo"],fpir_hi=y["hi"],target_met=met,
          tp=x["hits"],tpir_pct=x["rate"],tpir_lo=x["lo"],tpir_hi=x["hi"],rank_fail=rank_fail,threshold_fail=tf,
          fp_contributing_ids=y["contrib"],fp_max_one_id=y["max_count"],fp_top5=y["top5"],
          tpir_macro=x["macro"],fpir_macro=y["macro"],tpir_low2=x["low2"],fpir_low2=y["low2"],
          tpir_high2=x["high2"],fpir_high2=y["high2"],shortfall_warning=guard=="matched" and (b-y["hits"])*20>=b)
    traces=dict(k=accept,u=fa,ksim=ksim,usim=usim,fp=y["hits"],fpir_pct=y["rate"],met=met)
    groups=[]
    for g in range(3):
        groups.append(dict(**prefix,guard=guard,group=g,n_k=kp.n_g[g],n_u=up.n_g[g],tp=khits[g],
            fp=uhits[g],tpir_pct=100*khits[g]/kp.n_g[g],fpir_pct=100*uhits[g]/up.n_g[g],
            rank_fail=int((~k.eligible & (k.group==g)).sum())))
    if safety_row is not None:
        n=np.asarray([int(safety_row[f"n{j}"]) for j in range(3)])
        hits=np.asarray([int(safety_row[f"fp{j}"]) for j in range(3)])
        s=hits/n
        mix=100*((up.n_g/up.n-n/n.sum())@s)
        within=100*((up.n_g/up.n)@(uhits/up.n_g-s))
        prev=100*hits.sum()/n.sum()
        require(abs(mix+within-(y["rate"]-prev))<1e-10,"mixture decomposition")
        main.update(safety_fpir_pct=prev,mix_shift_pp=mix,within_shift_pp=within)
    return main,traces,groups


def evaluate(run,cfg,stage):
    from .contract import csvrows
    fixed=stage=="fixed"
    require(stage in ("fixed","matched"),"evaluation stage")
    panel_names=cfg["methods"]
    boot=cfg["bootstrap"]
    selected=read(run/"rules/selected.json")
    frozen=read(run/"rules/frozen.json")
    saf={(r["family"],r["profile"],int(r["target"]),r["method"],r["guard"]):r
         for r in csvrows(run/"summary/safety.csv")}
    mode="B" if fixed else "A"
    conditions=[];subgroups=[];contrasts=[];redraw=[];costs=[];interactions=[]
    guards=cfg["guards"] if fixed else ["matched"]
    for fam in cfg["family"]:
        origin_k=queries(run,"validation",fam,"Origin","Kd")
        origin_u=queries(run,"validation",fam,"Origin","fit")
        kp=Panel(origin_k,boot["replicates"],boot["validation_known_seed"])
        up=Panel(origin_u,boot["replicates"],boot["validation_unknown_seed"])
        for t in cfg["target_pct"]:
            pack={}
            for pf in cfg["profile"]:
                k=queries(run,"validation",fam,pf,"Kd")
                u=queries(run,"validation",fam,pf,"fit")
                require(all(np.array_equal(x.identity,y.identity) and np.array_equal(x.index,y.index)
                         for x,y in [(k,origin_k),(u,origin_u)]),"validation pairing")
                tag=key(fam,pf,t)
                path=run/"private"/f"margins_{tag}.npz"
                if fixed:
                    model=selected[tag]
                    kr=apply_all(model,k);ur=apply_all(model,u)
                    rm=np.stack([kr[m] for m in panel_names])
                    ru=np.stack([ur[m] for m in panel_names])
                    save(path,k=rm,u=ru)
                else:
                    arr=load(path)
                    rm,ru=arr["k"],arr["u"]
                pack[pf]=k,rm,ru
            if not fixed:
                count,cuts=common_boundaries([row for _,_,ru in pack.values() for row in ru],budget(up.n,t))
                if t==1:
                    q,rk,ru=pack["PQ64"]
                    redraw.extend(redraw_rows(run,fam,t,kp,up,q,rk,ru,panel_names))
            base={}
            for i,(pf,(k,rm,ru)) in enumerate(pack.items()):
                tag=key(fam,pf,t)
                pre=dict(family=fam,profile=pf,target=t)
                prev=None
                for guard in guards:
                    frame={}
                    for j,m in enumerate(panel_names):
                        if fixed:
                            off=frozen[tag][m][guard]["offset"]
                            ref=saf[(fam,pf,t,m,guard)]
                        else:
                            off=cuts[i*len(panel_names)+j];ref=None
                        hits=k.eligible&(rm[j]>=off)
                        fa=ru[j]>=off
                        if not fixed:require(fa.sum()==count,"unequal matched FP")
                        result,trace,group=summaries(dict(**pre,method=m),kp,up,k,hits,fa,off,guard,ref)
                        conditions.append(result);subgroups.extend(group);frame[m]=trace
                        if prev is not None:
                            require(not (hits & ~prev[m]["k"]).any() and not (fa & ~prev[m]["u"]).any(),"guard monotonicity")
                    if guard=="empirical":emp=frame
                    if guard=="cluster95":
                        for m in panel_names:
                            costs.append(dict(**pre,method=m,**paired(frame[m],emp[m],kp.n)))
                    for m,control in PAIRS:
                        contrast=paired(frame[m],frame[control],kp.n)
                        contrasts.append(dict(**pre,guard=guard,method=m,reference=control,**contrast))
                        if pf!="Origin":
                            oc=base[guard]
                            diffs=frame[m]["ksim"]-frame[control]["ksim"]-oc[m]["ksim"]+oc[control]["ksim"]
                            lo,hi=interval(diffs)
                            d0=int(oc[m]["k"].sum())-int(oc[control]["k"].sum())
                            interactions.append(dict(**pre,guard=guard,method=m,reference=control,
                                origin_delta_tp=d0,codec_delta_tp=contrast["delta_tp"],
                                delta_delta_tp=contrast["delta_tp"]-d0,
                                delta_delta_pp=(contrast["delta_tp"]-d0)*100/kp.n,lo_pp=lo,hi_pp=hi,
                                all_met=contrast["both_met"] and oc[m]["met"] and oc[control]["met"]))
                    if pf=="Origin":base[guard]=frame
                    prev=frame
                    save(run/"private"/f"decision_{mode}_{tag}_{guard}.npz",
                         k=np.packbits(np.stack([frame[m]["k"] for m in panel_names]),axis=1),
                         u=np.packbits(np.stack([frame[m]["u"] for m in panel_names]),axis=1))
            print(now(),mode,fam,t,"conditions",len(conditions),flush=True)
    require(len(conditions)==448*len(guards) and len(subgroups)==len(conditions)*3 and
            len(contrasts)==32*len(guards)*len(PAIRS) and len(interactions)==24*len(guards)*len(PAIRS),"matrix")
    files={}
    tables={"conditions":conditions,"contrasts":contrasts,"groups":subgroups,"interactions":interactions}
    if fixed:tables["guard_cost"]=costs
    else:tables["redraw"]=redraw
    for k,v in tables.items():
        files[k]=table(run/"summary"/f"{mode}_{k}.csv",v)
    return dict(mode=mode,rows=len(conditions),summary=files,n_k=kp.n,n_u=up.n,reps=boot["replicates"],
                matched_after_fixed=not fixed,official_used=False,selection_after_validation=False)

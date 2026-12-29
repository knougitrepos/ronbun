"""One-pass safety rules with count ceilings and identity-block resampling."""
import math
import numpy as np
from scipy.stats import binom
from .contract import read,write,require,table,now
from .allocation import queries,apply_all,key,cutoff,budget


def iid_cap(n,t):
    """Largest b with P(Bin(n,t/100) <= b) <= .05. -1 denotes insufficient data."""
    a=t/100.
    b=int(binom.ppf(.05,n,a))
    if binom.cdf(b,n,a)>.05:b-=1
    require(b<budget(n,t) and binom.cdf(b,n,a)<=.05 and binom.cdf(b+1,n,a)>.05,"iid inversion")
    return b


def draws(ids,reps,seed):
    unique,cluster,n=np.unique(ids,return_inverse=True,return_counts=True)
    m=len(unique)
    r=np.random.default_rng(seed)
    ix=r.integers(0,m,size=(reps,m))
    w=np.zeros((reps,m),np.int32)
    np.add.at(w,(np.arange(reps)[:,None],ix),1)
    require((w.sum(axis=1)==m).all(),"bootstrap count")
    return cluster,w,w@n.astype(np.int32)


def cap_cluster(desc,order,cluster,w,den,t,top):
    """Maximal attainable prefix under the iid cap with >=95% cluster draw coverage.

    One-sided order statistic of per-replicate cutoffs, clipped to a non-negative offset.
    Look only at endpoints of tied blocks; do not split a block.
    """
    prefix=np.r_[0,np.flatnonzero(desc[:top]!=desc[1:top+1])+1]
    support=order[:top]
    b=den*t//100
    required=math.ceil(len(den)*.95)
    def count(k):
        by_id=np.bincount(cluster[support[:k]],minlength=w.shape[1]).astype(np.int32)
        return int(np.count_nonzero((w@by_id)<=b))
    lo,hi=0,len(prefix)
    while hi-lo>1:
        mid=(hi+lo)//2
        if count(prefix[mid])>=required:lo=mid
        else:hi=mid
    k=int(prefix[lo])
    require(count(k)>=required and (hi==len(prefix) or count(prefix[hi])<required),"coverage search")
    return k


def offsets(res,t,cluster,w,den,ic):
    require(np.isfinite(res).all() and ic>=0 and ic<budget(len(res),t),"insufficient safety size")
    order=np.argsort(-res,kind="stable")
    desc=res[order]
    cap=budget(len(res),t)
    k=cap_cluster(desc,order,cluster,w,den,t,ic)
    out={}
    for kind,limit in (("empirical",cap),("iid95",ic),("cluster95",k)):
        shift=max(0.,cutoff(desc,limit))
        fp=res>=shift
        by=np.bincount(cluster[fp],minlength=w.shape[1]).astype(np.int32)
        in_budget=int(np.count_nonzero((w@by)*100<=den*t))
        require(fp.sum()<=limit and (kind!="cluster95" or in_budget>=math.ceil(.95*len(w))),"safety target")
        out[kind]=dict(offset=shift,limit=limit,fp=int(fp.sum()),boot_pass=in_budget,
                       contributing_ids=int((by>0).sum()),most_fp=int(by.max()))
    require(0<=out["empirical"]["offset"]<=out["iid95"]["offset"]<=out["cluster95"]["offset"],"guard order")
    return out


def calibrate(run,cfg):
    models=read(run/"rules/selected.json")
    boot=cfg["bootstrap"]
    frozen={}
    rows=[]
    ids0=None
    caps={t:iid_cap(10929,t) for t in cfg["target_pct"]}
    for fam in cfg["family"]:
        for pf in cfg["profile"]:
            u=queries(run,"safety",fam,pf,"safety")
            require(len(u)==10929 and len(np.unique(u.identity))==320,"safety cohort")
            if ids0 is None:
                ids0=u.identity
                cluster,w,den=draws(ids0,boot["replicates"],boot["safety_seed"])
            require(np.array_equal(ids0,u.identity),"pairing")
            for t in cfg["target_pct"]:
                block=key(fam,pf,t)
                x=apply_all(models[block],u)
                frozen[block]={}
                for name in cfg["methods"]:
                    r=x[name]
                    guards=offsets(r,t,cluster,w,den,caps[t])
                    frozen[block][name]=guards
                    for g,opt in guards.items():
                        hits=(r>=opt["offset"])
                        rows.append(dict(family=fam,profile=pf,target=t,method=name,guard=g,
                             n=len(u),nominal=budget(len(u),t),pre=int((r>=0).sum()),**opt,
                             **{f"fp{j}":int(hits[u.group==j].sum()) for j in range(3)},
                             **{f"n{j}":int((u.group==j).sum()) for j in range(3)}))
            print(now(),"SAFETY",fam,pf,len(rows),"/1344",flush=True)
    require(len(rows)==1344,"safety coverage")
    table(run/"summary/safety.csv",rows)
    digest=write(run/"rules/frozen.json",frozen)
    return dict(caps=caps,rule_count=len(rows),frozen=digest,n=10929,ids=320,heldout_used=False,
                official_used=False,formal_fpir_guarantee=False)

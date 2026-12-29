"""Empirical NP allocation at fixed Gd. Only INNER Kd and fit enter this module's training."""
from __future__ import annotations
import math
from dataclasses import dataclass, asdict
import numpy as np
from scipy.special import expit
from scipy.optimize import minimize
from threadpoolctl import threadpool_limits
from research.btnet_campaign import nested_calibration_v2 as nested
from .contract import load, write, table, require, now

BASES=("Global-safe","FBCC","C","D")
NAMES=("NP","NP-FBCC","NP-C","NP-D")
SPECS={"Constant":"Constant","FBCC":"FBCC","C":"Resolution+Norm","D":"Resolution+Norm+FIQA"}
FOLD_GRID=(0.,.25,.5,.75,1.)


@dataclass
class Queries:
    identity: np.ndarray
    group: np.ndarray
    fold: np.ndarray
    score: np.ndarray
    rank: np.ndarray
    feats: dict
    index: np.ndarray

    def take(self,m):
        return Queries(self.identity[m],self.group[m],self.fold[m],self.score[m],self.rank[m],
                       {k:v[m] for k,v in self.feats.items()},self.index[m])

    def __len__(self):
        return len(self.score)

    @property
    def eligible(self):
        return (self.rank>0)&(self.rank<=20)


def queries(run,scope,fam,pf,role):
    require((scope in ("inner","validation") and role in ("fit","Kd")) or
            (scope=="safety" and role=="safety"),"role/stage mismatch")
    p=run/"private"
    x=load(p/f"{scope}_{fam}_{role}_features.npz")
    y=load(p/f"{scope}_{fam}_{role}_{pf}.npz")
    require(np.array_equal(x["index"],y["index"]) and np.isfinite(y["score"]).all(),"query join")
    require((x["fold"]>=0).all() if scope=="inner" else
            (x["fold"]==(-1 if scope=="validation" else -2)).all(),"partition mismatch")
    require((y["rank"]>0).all() if role=="Kd" else (y["rank"]==0).all(),"invalid labels")
    return Queries(x["identity"],x["group"],x["fold"],y["score"].astype(np.float64),y["rank"],
                   {k:x[k] for k in ("fiqa_score","log2_res","raw_norm")},x["index"])


def budget(n,t):
    require(0<t<100 and n>0,"empty or invalid budget")
    return int(n)*int(t)//100


def cutoff(desc,b):
    """Inclusive decision using the next float above the first rejected score."""
    require(0<=b<len(desc),"cut range")
    return float(np.nextafter(np.float64(desc[b]),np.inf))


def common_boundaries(arrays,b):
    """Joint achievable count using only U. Stable under ties at each boundary."""
    ordered=[np.sort(np.asarray(x,dtype=np.float64)) for x in arrays]
    n=len(ordered[0])
    require(0<=b<n and all(len(v)==n and np.isfinite(v).all() for v in ordered),"unpaired U")
    while True:
        thresholds=[float(np.nextafter(v[n-1-b],np.inf)) for v in ordered]
        count=min(n-int(np.searchsorted(v,t,side="left")) for v,t in zip(ordered,thresholds))
        if count==b:return b,thresholds
        require(0<=count<b,"unreachable")
        b=count


def fit_shape(u,t,base):
    require((u.fold>=0).all() and not u.rank.any(),"inner U only")
    if base=="Global-safe":
        return dict(base=base,value=cutoff(np.sort(u.score)[::-1],budget(len(u),t)))
    terms=nested.fit_terms_on_fit(nested.METHOD_SPECS_V2[SPECS[base]],u.feats)
    x=nested.build_design_matrix(terms,u.feats)
    center=float(np.median(u.score))
    scale=max(float(np.std(u.score)),1e-6)
    y=(u.score-center)/scale
    q=1-t/100
    def obj(beta):
        r=y-x@beta
        regular=.001*(beta[1:]@beta[1:])/2
        loss=np.mean(.01*np.logaddexp(0.,r/.01)+(q-1)*r)+regular
        grad=-(x.T@(expit(r/.01)+q-1))/len(x)
        grad[1:]+=.001*beta[1:]
        return loss,grad
    init=np.zeros(x.shape[1])
    init[0]=np.quantile(y,q)
    opt=minimize(obj,init,jac=True,method="L-BFGS-B",options={"maxiter":2000,"ftol":1e-12,"gtol":1e-8})
    require(opt.success and np.isfinite(opt.x).all(),f"quantile fit {base} {t}: {opt.message}")
    return dict(base=base,terms=[asdict(term) for term in terms],coef=opt.x.tolist(),
                center=center,scale=scale,iterations=int(opt.nit))


def residual(q,shape):
    if "value" in shape:return q.score-shape["value"]
    x=nested.build_design_matrix(shape["terms"],q.feats)
    val=q.score-(shape["center"]+shape["scale"]*(x@np.asarray(shape["coef"])))
    require(np.isfinite(val).all(),"nonfinite prediction")
    return val


def curve(u,k,limit):
    """Pareto choices for one stratum. k is rank-eligible only. No splitting ties."""
    desc=np.sort(u)[::-1]
    require(0<=limit<len(u) and np.isfinite(desc).all() and np.isfinite(k).all(),"tail inputs")
    fp=np.r_[0,np.flatnonzero(desc[1:limit+1]!=desc[:limit])+1]
    cuts=np.nextafter(desc[fp],np.inf)
    tp=len(k)-np.searchsorted(np.sort(k),cuts,side="left")
    return fp,tp,cuts


def optimum(curves,counts,target):
    """Budget DP. Integer lexicographic objective, then least spend. No concavity assumption."""
    n=sum(counts)
    b=budget(n,target)
    # Any feasible total absolute deviation is at most 100*b + n*target.
    mult=100*b+n*target+1
    bad=-(2**60)
    best=np.full(b+1,bad,dtype=np.int64)
    best[0]=0
    back=[]
    for (fp,tp,_),m in zip(curves,counts,strict=True):
        reward=mult*tp-np.abs(100*fp-m*target)
        new=np.full_like(best,bad)
        take=np.full(b+1,-1,dtype=np.int32)
        if not back:
            new[fp]=reward
            take[fp]=np.arange(len(fp))
        else:
            # Equal objective at equal spend retains the smaller allocation in the later group.
            for i,f in enumerate(fp):
                prev=best[:b+1-f]
                val=prev+reward[i]
                update=(prev!=bad)&(val>new[f:])
                np.copyto(new[f:],val,where=update)
                np.copyto(take[f:],np.int32(i),where=update)
        best=new
        back.append(take)
    cost=int(np.argmax(best))
    result=[]
    for j in reversed(range(len(back))):
        ix=int(back[j][cost])
        require(ix>=0,"DP path")
        result.append(ix)
        cost-=int(curves[j][0][ix])
    require(cost==0,"DP total")
    return result[::-1]


def allocate(u,k,ur,kr,t):
    require((u.fold>=0).all() and (k.fold>=0).all() and (k.rank>0).all() and not u.rank.any(),
            "allocation requires inner role")
    counts=[];curves=[];eq=[];nk=[]
    for g in range(3):
        x=ur[u.group==g]
        pos=kr[(k.group==g)&k.eligible]
        require(len(x)>0 and (k.group==g).any(),"empty stratum")
        counts.append(len(x));nk.append(len(pos))
        limit=min(budget(len(u),t),len(x)-1,4*t*len(x)//100)
        curves.append(curve(x,pos,limit))
        eq.append(cutoff(np.sort(x)[::-1],budget(len(x),t)))
    indices=optimum(curves,counts,t)
    fp,tp,shift=[[int(c[j][i]) if j!=2 else float(c[j][i]) for c,i in zip(curves,indices)] for j in range(3)]
    require(sum(fp)<=budget(len(u),t) and
            np.array_equal(fp,np.bincount(u.group[ur>=np.take(shift,u.group)],minlength=3)) and
            np.array_equal(tp,np.bincount(k.group[k.eligible&(kr>=np.take(shift,k.group))],minlength=3)),
            "DP count replay")
    return dict(shift=shift,fp=fp,tp=tp,n_u=counts,n_eligible=nk,equal=eq)


def apply_all(block,q):
    r={key:residual(q,val) for key,val in block["shape"].items()}
    vals=dict(r)
    vals["Equal-U"]=r["Global-safe"]-np.take(block["plan"]["Global-safe"]["equal"],q.group)
    for base,name in zip(BASES,NAMES):
        shift=np.take(block["plan"][base]["shift"],q.group)
        vals[name+"-full"]=r[base]-shift
        vals[name]=r[base]-block["shrink"][base]*shift
    require(all(np.isfinite(x).all() for x in vals.values()),"invalid residual")
    return vals


def choose(fold_rates):
    rates=np.asarray(fold_rates,dtype=float)
    require(rates.shape==(4,5) and np.isfinite(rates).all(),"CV grid")
    best=int(np.argmax(rates.mean(axis=0)))
    gap=rates[:,[best]]-rates
    se=gap.std(axis=0,ddof=1)/math.sqrt(len(rates))
    ix=int(np.flatnonzero(gap.mean(axis=0)<=se+1e-15)[0])
    return FOLD_GRID[ix],best,se


def train_block(u,k,t):
    require(set(np.unique(u.fold))==set(np.unique(k.fold))==set(range(4)), "wrong folds")
    folds=[]
    for fold in range(4):
        tr=u.take(u.fold!=fold);va=u.take(u.fold==fold)
        pos=k.take(k.fold!=fold);pv=k.take(k.fold==fold)
        require(not np.intersect1d(tr.identity,va.identity).size and
                not np.intersect1d(pos.identity,pv.identity).size,"ID crossover")
        folds.append((tr,va,pos,pv))
    block=dict(shape={},plan={},shrink={})
    cv=[]
    for base in BASES:
        scores=[]
        for fold,(a,b,c,d) in enumerate(folds):
            shape=fit_shape(a,t,base)
            plan=allocate(a,c,residual(a,shape),residual(c,shape),t)
            bu=residual(b,shape);dk=residual(d,shape)
            sh=np.asarray(plan["shift"])
            ugrid=[bu-lam*sh[b.group] for lam in FOLD_GRID]
            used,bounds=common_boundaries(ugrid,budget(len(b),t))
            hits=[int((d.eligible & (dk-lam*sh[d.group]>=cut)).sum()) for lam,cut in zip(FOLD_GRID,bounds)]
            scores.append(np.asarray(hits)/len(d))
            for lam,count in zip(FOLD_GRID,hits):
                cv.append(dict(base=base,fold=fold,shrink=lam,n_u=len(b),n_k=len(d),
                               fp=used,budget=budget(len(b),t),tp=count,tpir_pct=count*100/len(d)))
        lam,best,se=choose(scores)
        for rec in cv[-20:]:
            rec.update(best=FOLD_GRID[best],chosen=lam,paired_se_pp=100*se[FOLD_GRID.index(rec["shrink"])])
        block["shrink"][base]=lam
        shape=block["shape"][base]=fit_shape(u,t,base)
        block["plan"][base]=allocate(u,k,residual(u,shape),residual(k,shape),t)
    block["shape"]["Constant"]=fit_shape(u,t,"Constant")
    return block,cv


def key(fam,pf,t):
    return f"{fam}_{pf}_{t}"


def select(run,cfg):
    allcv=[];trained={};parts=[]
    with threadpool_limits(limits=1,user_api="blas"):
        for fam in cfg["family"]:
            for pf in cfg["profile"]:
                u=queries(run,"inner",fam,pf,"fit")
                k=queries(run,"inner",fam,pf,"Kd")
                for t in cfg["target_pct"]:
                    prefix=dict(family=fam,profile=pf,target=t)
                    block,cv=train_block(u,k,t)
                    require(set(apply_all(block,u))==set(cfg["methods"]), "method coverage")
                    trained[key(fam,pf,t)]=block
                    allcv.extend({**prefix,**row} for row in cv)
                    for base,plan in block["plan"].items():
                        for g in range(3):
                            parts.append(dict(**prefix,base=base,group=g,shrink=block["shrink"][base],
                              n_u=plan["n_u"][g],eligible=plan["n_eligible"][g],full_fp=plan["fp"][g],
                              full_tp=plan["tp"][g],shift=plan["shift"][g],equal_shift=plan["equal"][g]))
                print(now(),"INNER FIT",fam,pf,len(trained),"/32",flush=True)
    require(len(trained)==32 and len(allcv)==2560 and len(parts)==384,"training matrix")
    table(run/"summary/cv.csv",allcv)
    table(run/"summary/allocation.csv",parts)
    pin=write(run/"rules/selected.json",trained)
    return dict(selected=pin,blocks=len(trained),fold_candidate_rows=len(allcv),safety_used=False,
                heldout_used=False,official_used=False,training_ids=dict(Kd=2000,fit=496))

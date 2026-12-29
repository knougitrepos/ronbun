"""Paired identity-cluster diagnostics conditional on the frozen Gd and learned functions."""
from __future__ import annotations
import numpy as np
from .contract import need


def percentile(v):
    need(np.isfinite(v).all(),"nonfinite bootstrap")
    a,b=np.quantile(v,[.025,.975])
    return float(a),float(b)


def resample(n,reps,seed):
    need(n>1 and reps>0,"insufficient clusters")
    rng=np.random.default_rng(seed)
    sample=rng.integers(n,size=(reps,n))
    weights=np.zeros((reps,n),dtype=np.float64)
    np.add.at(weights,(np.arange(reps)[:,None],sample),1)
    need((weights.sum(axis=1)==n).all(),"sampling")
    return weights


def components(cells):
    """Order: (14,14), (14,28), (15,14), (15,28). First index is the crop size."""
    a,b,c,d=np.moveaxis(np.asarray(cells,dtype=np.float64),-1,0)
    diff=dict(m14_14=a,m14_28=b,m15_14=c,m15_28=d,
              route_at14=b-a,route_at15=d-c,size_at14=c-a,size_at28=d-b,
              natural=d-a,route=((b-a)+(d-c))/2,size=((c-a)+(d-b))/2,
              interaction=(d-c)-(b-a))
    need(np.allclose(diff["natural"],diff["route"]+diff["size"],rtol=0,atol=2e-10),"step decomposition")
    return diff


class Population:
    def __init__(self,info,boot,role):
        self.sid=np.asarray(info["identity"])
        self.px=np.asarray(info["side"])
        self.n=len(self.px)
        need(set(self.px)=={14,15} and self.sid.shape==self.px.shape,"boundary design")
        self.ids,self.index=np.unique(self.sid,return_inverse=True)
        self.masks=[self.px==k for k in (14,15)]
        self.subids=[]
        self.den=[]
        for mask in self.masks:
            ids,idx,cnt=np.unique(self.sid[mask],return_inverse=True,return_counts=True)
            self.subids.append((idx,cnt))
            self.den.append(np.bincount(self.index[mask],minlength=len(self.ids)).astype(np.float64))
        self.both=(self.den[0]>0)&(self.den[1]>0)
        self.matched=int(self.both.sum())
        self.w=resample(len(self.ids),boot["reps"],boot["seed_"+role])
        self.ws=resample(self.matched,boot["reps"],boot["paired_"+role])
        self.den=np.column_stack([self.den[0],self.den[0],self.den[1],self.den[1]])
        self.bden=self.w@self.den
        need((self.bden>0).all(),"empty bootstrap arm")

    def rate(self,values,ix):
        idx,cnt=self.subids[ix]
        need(values.shape==idx.shape,"rate support")
        count=np.bincount(idx,weights=values,minlength=len(cnt))
        return float(100*np.mean(count/cnt)),int((count>0).sum()),int(count.max()),int(np.sort(count)[-5:].sum())

    def decompose(self,meta,values):
        need(values.shape==(2,self.n) and np.isfinite(values).all(),"paired metric shape")
        mass=np.column_stack([np.bincount(self.index[mask],weights=values[arm,mask],minlength=len(self.ids))
                              for mask in self.masks for arm in (0,1)])
        per_id=mass[self.both]/self.den[self.both]
        out=[]
        for estimand,estimate,sims,nid in (
                ("images",mass.sum(0)/self.den.sum(0),(self.w@mass)/self.bden,len(self.ids)),
                ("common_ids",per_id.mean(0),(self.ws@per_id)/self.matched,self.matched)):
            summary=components(estimate)
            dist=components(sims)
            record=dict(**meta,weighting=estimand,ids=nid,
                        n14=int(self.den[:,0].sum() if estimand=="images" else self.den[self.both,0].sum()),
                        n15=int(self.den[:,2].sum() if estimand=="images" else self.den[self.both,2].sum()))
            for key,value in summary.items():
                record[key]=float(value)
                record[key+"_lo"],record[key+"_hi"]=percentile(dist[key])
            out.append(record)
        return out


def change(x):
    need(x.ndim==2 and x.shape[0]==2 and x.dtype==bool,"binary changes")
    yes=int((x[1]&~x[0]).sum())
    no=int((x[0]&~x[1]).sum())
    need(yes-no==int(x[1].sum())-int(x[0].sum()),"paired count")
    return yes,no


def summarize(idx,meta,pop,k_hits,u_hits,ranks):
    """One size stratum. Per-arm counts plus signed within-image changes."""
    known=pop["Kd"]
    unknown=pop["fit"]
    k=k_hits[:,known.masks[idx]]
    u=u_hits[:,unknown.masks[idx]]
    rk=ranks[:,known.masks[idx]]
    nk,nu=k.shape[1],u.shape[1]
    cap=nu*int(meta["target"])//100
    out=dict(**meta,px=14+idx,nk=nk,nu=nu,fp_budget=cap)
    for arm,route in enumerate((14,28)):
        tp=int(k[arm].sum())
        fp=int(u[arm].sum())
        eligible=(rk[arm]>=1)&(rk[arm]<=20)
        rank_fail=int((~eligible).sum())
        fail=int((eligible&~k[arm]).sum())
        need(tp+rank_fail+fail==nk and not (k[arm]&~eligible).any(),"failure sum")
        tmacro,*_=known.rate(k[arm],idx)
        fmacro,contrib,most,top5=unknown.rate(u[arm],idx)
        fields=dict(tp=tp,fp=fp,tpir_pct=100*tp/nk,fpir_pct=100*fp/nu,met=fp<=cap,
                    rank_fail=rank_fail,threshold_fail=fail,tpir_id_pct=tmacro,fpir_id_pct=fmacro,
                    fp_id_count=contrib,fp_largest=most,fp_top5=top5)
        out.update({name+str(route):v for name,v in fields.items()})
    for name,events,n in (("tp",k,nk),("fp",u,nu)):
        pos,neg=change(events)
        out.update({name+"_added":pos,name+"_removed":neg,"delta_"+name:pos-neg,
                    "delta_"+name+"ir_pp":100*(pos-neg)/n})
    return out


def reachable(x,weights,budget):
    """Whole ties. For every attainable count, return the score of the first rejected group."""
    order=np.argsort(-x,kind="stable")
    values=x[order]
    start=np.r_[0,np.flatnonzero(values[:-1]!=values[1:])+1]
    idx=values[start]
    mass=np.add.reduceat(weights[order],start)
    before=np.cumsum(mass)-mass
    valid=(mass>0)&(before<=budget)
    out=np.full(budget+1,np.nan,dtype=np.float64)
    out[before[valid].astype(int)]=idx[valid]
    return out


def two_thresholds(u,counts,limit):
    need(u.shape==(2,len(counts)) and np.isfinite(u).all() and (counts>=0).all()
         and 0<=limit<counts.sum(),"matched FP domain")
    a,b=(reachable(x,counts,limit) for x in u)
    fp=int(np.flatnonzero(np.isfinite(a)&np.isfinite(b))[-1])
    cut=np.nextafter(np.array([a[fp],b[fp]]),np.inf)
    need(np.all(((u>=cut[:,None])@counts)==fp),"tie-safe FP equality")
    return fp,cut


def matched_redraw(k,u,ranks,kid,uid,boot,px,target):
    """For one observed size, redraw the two populations separately in each replicate."""
    k_ids,k_idx=np.unique(kid,return_inverse=True)
    u_ids,u_idx=np.unique(uid,return_inverse=True)
    reps=boot["reps"]
    kw=resample(len(k_ids),reps,boot["seed_Kd"]+100*px)
    uw=resample(len(u_ids),reps,boot["seed_fit"]+100*px)
    raw=np.empty((reps,6),dtype=np.int64)
    eligible=(ranks>0)&(ranks<=20)
    for i in range(reps):
        a=kw[i][k_idx].astype(np.int64)
        b=uw[i][u_idx].astype(np.int64)
        cap=int(b.sum()*target//100)
        count,thresholds=two_thresholds(u,b,cap)
        tp=(eligible&(k>=thresholds[:,None]))@a
        raw[i]=[int(a.sum()),int(b.sum()),cap,count,int(tp[0]),int(tp[1])]
    nk,nu,cap,fp,l,h=raw.T
    delta=(h-l)*100/nk
    lo,hi=percentile(delta)
    return dict(draws=reps,delta_lo_pp=lo,delta_hi_pp=hi,delta_median_pp=float(np.median(delta)),
                fpir_median_pct=float(np.median(fp*100/nu)),min_budget=int(cap.min()),
                max_budget=int(cap.max()),under_five_pct=int(((cap-fp)*20>=cap).sum()),
                zero_fp=int((fp==0).sum())),raw

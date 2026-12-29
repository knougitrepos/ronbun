"""Four fixed rotations. The learner sees a two-fold object only, then the calibrator sees one U fold."""
from __future__ import annotations
from fractions import Fraction
import math
import numpy as np
from .common import require, digest, load_npz
from research.btnet_np import allocation as a
from research.btnet_np import guard as g

BASES=('Constant','Global-safe','FBCC','C','D')
METHODS=BASES+('NP-C',)
GUARDS=('empirical','cluster95','reserve')
ALPHA=Fraction(1,100)
GRID=(0.,.25,.5,.75,1.)
def inputs(fam,profile,role,meta):
    x=load_npz(fam,role,'features',meta)
    y=load_npz(fam,role,profile,meta)
    require(np.array_equal(x['index'],y['index']) and (x['fold']>=0).all(),'not aligned')
    return a.Queries(x['identity'],x['group'],x['fold'],y['score'].astype(np.float64),
                     y['rank'],{k:x[k] for k in ('fiqa_score','log2_res','raw_norm')},x['index'])
def part(q,folds):
    subset=q.take(np.isin(q.fold,folds))
    require(set(subset.fold)==set(folds) and len(folds)==len(set(folds)),'fold request')
    return subset
def split_check(sp):
    require(len(sp['fit'])==2 and set(sp['fit']+[sp['temp'],sp['check']])==set(range(4))
            and sp['temp']==(sp['check']+1)%4,'rotation')
def qsignature(q):
    return dict(folds=sorted(map(int,set(q.fold))),n=len(q),ids=int(len(np.unique(q.identity))),
                index_sha=digest(q.index.tobytes()),id_sequence_sha=digest(q.identity.tobytes()))
def check_train(u,k):
    require(set(u.fold)==set(k.fold) and len(set(u.fold))==2 and min(u.fold)>=0 and max(u.fold)<4,'two train folds only')
    require(not u.rank.any() and np.all((k.rank>=1)&(k.rank<=3000)),'wrong training role')
    for q in (u,k):
        require(sum(len(np.unique(q.identity[q.fold==f])) for f in set(q.fold))==len(np.unique(q.identity)),'ID overlap')
def enough(q,cfg):
    return len(q)>=cfg['calibration_min']['n_unregistered'] and len(np.unique(q.identity))>=cfg['calibration_min']['ids']
def cap(n):return int(n)//100
def reserve_cap(n,sides):
    require(len(sides)==2 and n>0,'missing directions')
    ratios=[]
    for fp,count in sides:
        require(0<=fp<=count and count>0,'bad drift count')
        ratios.append(max(Fraction(0),Fraction(int(fp),int(count))-ALPHA))
    e=(ratios[0]+ratios[1])/2
    b=math.floor(int(n)*max(0,ALPHA-e))
    require(0<=b<=cap(n),'reserve outside budget')
    return dict(numerator=e.numerator,denominator=e.denominator,excess_pp=float(e*100),
                effective=b,held_back=cap(n)-b,directional_positive_pp=[float(x*100) for x in ratios])
def cut(r,b):
    require(len(r)>0 and 0<=b<len(r) and np.isfinite(r).all(),'bad residual or cap')
    return max(0.,a.cutoff(np.sort(r)[::-1],b))
def decisions(r,rule):
    if rule['reject_all']:return np.zeros(len(r),bool)
    return r>=rule['offset']
def choose_np(rates):
    z=np.asarray(rates,dtype=np.float64)
    require(z.shape==(2,5) and np.isfinite(z).all(),'inner CV')
    best=int(z.mean(axis=0).argmax())
    diff=z[:,[best]]-z
    se=diff.std(axis=0,ddof=1)/math.sqrt(2)
    ix=int(np.flatnonzero(diff.mean(axis=0)<=se+1e-15)[0])
    return ix,dict(best=GRID[best],chosen=GRID[ix],paired_se_pp=(100*se).tolist())
def basis(u,k):
    require(len(set(u.fold)) in (1,2) and set(k.fold)==set(u.fold),'invalid training subset')
    shapes={m:a.fit_shape(u,1,m) for m in BASES}
    plan=a.allocate(u,k,a.residual(u,shapes['C']),a.residual(k,shapes['C']),1)
    return dict(shapes=shapes,np_allocation=plan,source_U=qsignature(u),source_K=qsignature(k))
def residuals(model,q):
    res={m:a.residual(q,model['shapes'][m]) for m in BASES}
    shift=np.take(model['np_allocation']['shift'],q.group)
    res['NP-C']=res['C']-model['lambda']*shift
    require(all(np.isfinite(v).all() for v in res.values()),'invalid predicted residual')
    return res
def direction(src,dst,u,k):
    """The pseudo-transfer uses in-sample centering on src, then a disjoint fit-only dst."""
    us,ud=part(u,[src]),part(u,[dst])
    ks,kd=part(k,[src]),part(k,[dst])
    require(src!=dst and not np.intersect1d(us.identity,ud.identity).size
        and not np.intersect1d(ks.identity,kd.identity).size,'paired overlap')
    model=basis(us,ks)
    def residual_base(q):
        return {m:a.residual(q,model['shapes'][m]) for m in BASES}
    rs,rd=residual_base(us),residual_base(ud)
    def grid(q,rr):
        return [rr-lam*np.take(model['np_allocation']['shift'],q.group) for lam in GRID]
    train_grid,eval_grid=grid(us,rs['C']),grid(ud,rd['C'])
    pos_grid=grid(kd,a.residual(kd,model['shapes']['C']))
    shared,limits=a.common_boundaries(eval_grid,cap(len(ud)))
    hits=[int(np.sum(kd.eligible & (r>=th))) for r,th in zip(pos_grid,limits,strict=True)]
    def transport(x,y):
        offset=cut(x,cap(len(x)))
        fp=int(np.sum(x>=offset))
        require(fp<=cap(len(x)),'source budget')
        return dict(origin_fp=fp,offset=offset,destination_fp=int(np.sum(y>=offset)))
    res={m:transport(rs[m],rd[m]) for m in BASES}
    np_all=[transport(x,y) for x,y in zip(train_grid,eval_grid,strict=True)]
    return dict(src=int(src),dst=int(dst),source_n=len(us),n_u=len(ud),n_k=len(kd),
        np_common_fp=shared,np_hit_grid=hits,np_rate_grid=[v/len(kd) for v in hits],
        effects=res,np_effects=np_all,source_rule=model)
def learn(u,k,cfg):
    """No validation or temporary calibration object is supplied here."""
    check_train(u,k)
    i,j=sorted(map(int,set(u.fold)))
    usable=all(enough(part(u,[f]),cfg) for f in (i,j))
    pair=basis(u,k)
    if not usable:
        pair.update({'lambda':0.,'directions':[],'inner_insufficient':True})
        return pair
    ds=[direction(i,j,u,k),direction(j,i,u,k)]
    ix,selection=choose_np([x['np_rate_grid'] for x in ds])
    for d in ds:d['effects']['NP-C']=d['np_effects'][ix]
    pair.update({'lambda':GRID[ix],'selection':selection,'directions':ds,'inner_insufficient':False})
    return pair
def fail(reason,b=None):
    return dict(reject_all=True,reason=reason,limit=b,offset=None,fp=0,boot_pass=None,at_cut=0,
        boundary_multiplicity=None,tie_underfill=None,nonnegative_underfill=None)
def rule(res,limit,offset,boot):
    cl,w,den=boot
    false=res>=offset
    bins=np.bincount(cl[false],minlength=w.shape[1]).astype(np.int32)
    passed=int(np.count_nonzero((w@bins)*100<=den))
    thresh=np.sort(res)[::-1][limit]
    attainable=int((res>thresh).sum())
    fp=int(false.sum())
    require(fp<=attainable<=limit,'excess FP after ties')
    return dict(reject_all=False,reason='',limit=int(limit),offset=float(offset),fp=fp,
        boot_pass=passed,at_cut=int((res==offset).sum()),boundary_multiplicity=int((res==thresh).sum()),
        tie_underfill=limit-attainable,nonnegative_underfill=attainable-fp)
def guards(res,details,boot,ic,available=True):
    n=len(res)
    d=reserve_cap(n,details) if details else None
    if not available or not details:
        return d,{name:fail('insufficient inner or calibration sample') for name in GUARDS}
    cl,w,den=boot
    ce=cap(n)
    base=rule(res,ce,cut(res,ce),boot)
    if ic<0:
        cg=fail('no iid upper cap')
    else:
        legacy=g.offsets(res,1,cl,w,den,ic)
        ref=legacy['empirical']
        require((ref['fp'],ref['offset'])==(base['fp'],base['offset']),'legacy empirical drift')
        ref=legacy['cluster95']
        cg=rule(res,ref['limit'],ref['offset'],boot)
        require(cg['fp']==ref['fp'] and cg['boot_pass']==ref['boot_pass'] and
                cg['boot_pass']>=math.ceil(.95*len(den)),'legacy cluster drift')
    b=d['effective']
    reserve=(rule(res,b,cut(res,b),boot) if b>0 else fail('zero effective budget',0))
    require(reserve['fp']<=base['fp'] and cg['fp']<=base['fp'],'nonmonotone guard')
    return d,dict(empirical=base,cluster95=cg,reserve=reserve)
def calibrate(train,temp,cfg):
    require(not temp.rank.any() and len(set(temp.fold))==1 and not set(temp.fold)&set(train['source_U']['folds']),'temp role')
    seed=cfg['cluster_seed']+int(temp.fold[0])
    boot=g.draws(temp.identity,cfg['replicates'],seed)
    ic=g.iid_cap(len(temp),1) if enough(temp,cfg) else -1
    resid=residuals(train,temp)
    plans={}
    for name in METHODS:
        pairs=[(d['effects'][name]['destination_fp'],d['n_u']) for d in train['directions']]
        delta,rules=guards(resid[name],pairs,boot,ic,enough(temp,cfg))
        plans[name]=dict(margin=delta,rules=rules,preliminary_fp=int((resid[name]>=0).sum()))
    return dict(source=qsignature(temp),budget=cap(len(temp)),cluster_seed=seed,replicates=cfg['replicates'],
                iid_limit=ic,plans=plans)
def adopt(stat):
    """Integer, three-way decision only on the named primary row."""
    e,c,r=(stat[k] for k in GUARDS)
    gates=dict(no_reject=all(q['reject_folds']==0 for q in (e,c,r)),
               all_met=r['folds_met']==4,pooled_met=r['fp']*100<=r['n_u'],
               additional_vs_empirical=r['folds_met']>e['folds_met'],
               tp_retention=e['tp']>0 and r['tp']*100>=99*e['tp'],
               beats_cluster=(r['folds_met'],r['tp'])>(c['folds_met'],c['tp']))
    return dict(eligible=all(gates.values()),gates=gates,failed=[k for k,v in gates.items() if not v],
                minimum_tp=(99*e['tp']+99)//100,observed_tp=r['tp'],allowable_loss=e['tp']//100,
                actual_loss=e['tp']-r['tp'])

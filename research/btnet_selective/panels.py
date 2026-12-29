"""Pinned rotation bundles, event tables and fold-stratified identity resampling."""
from . import common as d
from .common import (c,FAMS,PFS,B,A,ROUTES,require,S,N,R,rows,digest)
import numpy as np
from research.btnet_np import allocation as npfit, guard as g
from research.btnet_reserve import methods as m, analysis as a
from research.btnet_reserve.preflight import FEATURES,SEARCH,schema

def load_role(proof,family,role):
    """The legacy archive is role-packed. Only requested inner inputs are accessible."""
    n=21533 if role=='fit' else 41982
    x=c.load_npz(family,role,'features',proof['inputs'])
    schema(x,FEATURES,n)
    f=x['fold']
    require(set(f)==set(range(4)) and (np.diff(x['source'])>0).all() and (np.diff(x['index'])>0).all(),
            'inner role schema')
    for r in rows(S/'02_folds.csv'):
        if r['role']!=role:continue
        take=f==int(r['fold'])
        ids=np.unique(x['identity'][take])
        require(len(ids)==int(r['ids']) and int(take.sum())==int(r['n']) and
            digest(ids.tobytes())==r['identity_positions_sha256'] and
            digest(x['source'][take].tobytes())==r['source_sequence_sha256'] and
            not np.isin(ids,x['identity'][~take]).any(),'ordered split or identity drift')
    return x
def combine(proof,fam,pf,role,x):
    y=c.load_npz(fam,role,pf,proof['inputs'])
    schema(y,SEARCH,len(x['index']))
    require(np.array_equal(x['index'],y['index']),'score-key join')
    require(((y['rank']>=1)&(y['rank']<=3000)).all() if role=='Kd' else not y['rank'].any(),'role rank')
    require(np.all(y['score']<=0) if pf=='PQ64' else np.all(np.abs(y['score'])<=1.00001),'score range')
    q=npfit.Queries(x['identity'],x['group'],x['fold'],y['score'].astype(np.float64),y['rank'],
                    {k:x[k]for k in ('fiqa_score','raw_norm','log2_res')},x['index'])
    require(np.array_equal(a.routes(q),x['branch']),'routing')
    return q
def rotations(proof,family,role):
    x=load_role(proof,family,role)
    for pf in PFS:
        yield pf,combine(proof,family,pf,role,x)
def only_training(q,sp):
    m.split_check(sp)
    fit=m.part(q,sp['fit'])
    temp=m.part(q,[sp['temp']])
    require(sp['check'] not in set(fit.fold)|set(temp.fold) and np.all(fit.rank==0)
            and np.all(temp.rank==0) and not np.intersect1d(fit.identity,temp.identity).size,'training gate')
    return fit,temp
def held(q,sp,source):
    v=m.part(q,[sp['check']])
    require(m.qsignature(v)==source,'validation keys')
    return v
def old_masks(key,meta,inputs,lock,ud,kd):
    rel='private/'+key+'.npz'
    require(inputs[rel]==lock['private'][key+'.npz'] and lock['bitorder']=='little','historical masks')
    arr=d.arrays(d.blob(R,rel,inputs))
    order=list(map(tuple,lock['mask_order']))
    require(order==a.ORDER and set(arr)=={'fa','tp'},'prior layout')
    grab=[order.index(item) for item in B[:-1]]
    out=[]
    for k,n in [('fa',len(ud)),('tp',len(kd))]:
        vals=np.unpackbits(arr[k],axis=1,bitorder='little')
        require(not vals[:,n:].any() and arr[k].shape==(18,(n+7)//8),'mask padding')
        out.append(vals[grab,:n].astype(bool))
    return out
def pack(panel):
    return dict(fp=np.packbits(panel['fp'],axis=1,bitorder='little'),
              tp=np.packbits(panel['tp'],axis=1,bitorder='little'),
              eligible=np.packbits(panel['k'].eligible,bitorder='little'))
def records(panel,order,extras):
    u,k=panel['u'],panel['k']
    hu,hk=a.routes(u),a.routes(k)
    out=[];branches=[]
    require(len(order)==len(panel['fp'])==len(panel['tp'])==len(extras),'dimensions')
    for i,(method,guard) in enumerate(order):
        fa,tp=panel['fp'][i],panel['tp'][i]
        data=a.event_stats(fa,tp,k.eligible)
        sig=dict(**panel['pre'],method=method,guard=guard)
        extra=extras[i]
        out.append(dict(**sig,**extra,**data,fp_budget=len(u)//100,met=bool(data['fp']*100<=len(u)),
                  positive_met=bool(data['fp']*100<=len(u) and data['tp'] and not extra['reject_all']),
                  u_hash=a.mask_signature(fa),k_hash=a.mask_signature(tp)))
        for b in ROUTES:
            here=hu==b;valid=hk==b
            branches.append(dict(**sig,branch=b,**a.event_stats(fa[here],tp[valid],k.eligible[valid])))
    panel['rows']=out
    return out,branches

def summaries(cells,order,z,kind):
    """Compute image rates, paired 95% CI, marginal contributions and gains/losses in the same draws."""
    require([cell['pre']['fold'] for cell in cells]==[0,1,2,3],'four rotations')
    tag={k:cells[0]['pre'][k] for k in ('family','profile')}
    nrows=len(order)
    boot={};raw={};n={};rank={0:0,**dict.fromkeys(ROUTES,0)}
    outcomes=[];region=[];delta=[];region_delta=[]
    for role,key,seed in [('u','fp',z['diagnostic_seed_u']),('k','tp',z['diagnostic_seed_k'])]:
        seen=set()
        total={b:np.zeros((z['replicates'],nrows+1),dtype=np.float64)for b in (0,*ROUTES)}
        for b in total:
            raw[key,b]=[]
        for cell in cells:
            q=cell[role];fold=cell['pre']['fold']
            require(not seen.intersection(q.identity),'identity shared between validation folds')
            seen.update(q.identity)
            inv,w,den=g.draws(q.identity,z['replicates'],seed+fold)
            w=w.astype(np.float64)
            br=a.routes(q)
            for b in total:
                keep=np.ones(len(q),bool) if b==0 else br==b
                sub=cell[key][:,keep]
                raw[key,b].append(sub)
                ii=inv[keep]
                if key=='tp':rank[b]+=int((~q.eligible[keep]).sum())
                by=np.stack([np.bincount(ii[h],minlength=w.shape[1])for h in sub]+
                            [np.bincount(ii,minlength=w.shape[1])],axis=1)
                total[b]+=w@by
        require(len(seen)==(496 if key=='fp' else 2000),'identity denominator')
        for b,draws in total.items():
            raw[key,b]=np.concatenate(raw[key,b],axis=1)
            n[key,b]=raw[key,b].shape[1]
            denom=draws[:,nrows]
            boot[key,b]=np.divide(100.*draws[:,:nrows],denom[:,None],
                       out=np.full((len(denom),nrows),np.nan),where=denom[:,None]>0)
    require(n['fp',0]==21533 and n['tp',0]==41982,'image denominators')
    def interval(x):
        val=x[np.isfinite(x)]
        return (*a.interval(val),len(val)) if len(val) else (None,None,0)
    for b in (0,*ROUTES):
        for i,(method,guard) in enumerate(order):
            pre=dict(**tag,method=method,guard=guard)
            if b:pre.update(branch=b)
            r=dict(**pre,n_u=n['fp',b],n_k=n['tp',b],rank_fail=rank[b])
            for key in ['fp','tp']:
                cnt=int(raw[key,b][i].sum())
                lo,hi,valid=interval(boot[key,b][:,i])
                r.update({key:cnt,key+'ir_pct':a.pct(cnt,n[key,b]),key+'ir_low':lo,
                          key+'ir_high':hi,key+'_valid_draws':valid})
            r['threshold_fail']=r['n_k']-r['tp']-rank[b]
            require(r['threshold_fail']>=0,'rank split')
            if not b:
                sub=[cell['rows'][i]for cell in cells]
                r.update(pooled_budget=n['fp',0]//100,sum_fold_budgets=sum(x['fp_budget']for x in sub),
                    pooled_met=100*r['fp']<=r['n_u'],folds_met=sum(x['met']for x in sub),
                    folds_positive_met=sum(x['positive_met']for x in sub),
                    reject_folds=sum(x['reject_all']for x in sub))
                outcomes.append(r)
            else:region.append(r)
        i=len(order)-1
        for j,(meth,guard) in enumerate(order[:-1]):
            contrast=dict(**tag,reference=meth,guard=guard,comparison='selective')
            if b:contrast['branch']=b
            for key in ['fp','tp']:
                add=int((raw[key,b][i]&~raw[key,b][j]).sum())
                removed=int((~raw[key,b][i]&raw[key,b][j]).sum())
                lo,hi,mass=interval(boot[key,b][:,i]-boot[key,b][:,j])
                diff=add-removed
                contrast.update({key+'_new':int(raw[key,b][i].sum()),key+'_ref':int(raw[key,b][j].sum()),
                    key+'_added':add,key+'_removed':removed,key+'_delta':diff,key+'ir_pp':a.pct(diff,n[key,b]),
                    key+'ir_lo_pp':lo,key+'ir_hi_pp':hi,key+'_valid_draws':mass})
            contrast['tp_ratio_pct']=a.pct(contrast['tp_new'],contrast['tp_ref'])
            if b:region_delta.append(contrast)
            else:delta.append(contrast)
    return dict(pooled=outcomes,pooled_branches=region,paired=delta,paired_branches=region_delta)

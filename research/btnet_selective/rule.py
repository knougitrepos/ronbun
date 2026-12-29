"""One training-only risk mask and one monotone, count-constrained guard. No mated utility."""
from .common import require,ROUTES
from research.btnet_reserve import methods as m
from research.btnet_reserve.analysis import routes
from research.btnet_np import allocation as a, guard as g
import numpy as np
import math

def group_counts(q,accepted=None):
    b=routes(q)
    if accepted is None:accepted=np.zeros(len(q),bool)
    out={}
    for j in ROUTES:
        ix=(b==j)
        out[j]=dict(n=int(ix.sum()),ids=len(np.unique(q.identity[ix])),fp=int((ix&accepted).sum()))
    return out

def risk_mask(directions,calibration,minimum):
    """Samples in the two held directions together form the pair of fit folds."""
    require(len(directions)==2,'two fit directions')
    total=sum(k['n'] for d in directions for k in d.values())
    false=sum(k['fp'] for d in directions for k in d.values())
    require(total>0 and 0<=false<=total,'unregistered population')
    hi=[];low=[];small=[];audit=[]
    for j in ROUTES:
        views=[d[j] for d in directions]
        require(all(0<=t['fp']<=t['n'] for t in views),'direction counts')
        n=sum(t['n']for t in views);f=sum(t['fp']for t in views)
        support=all(t['n']>=minimum['images'] and t['ids']>=minimum['ids']
                    for t in [*views,calibration[j]])
        risky=support and 100*f>n and f*total>false*n
        target=small if not support else hi if risky else low
        target.append(j)
        audit.append(dict(branch=j,fit_u=n,fit_fp=f,fold1_n=views[0]['n'],fold2_n=views[1]['n'],
              fold1_fp=views[0]['fp'],fold2_fp=views[1]['fp'],fold1_ids=views[0]['ids'],fold2_ids=views[1]['ids'],
              fit_pct=100*f/n if n else None,fit_global_pct=100*false/total,
              temp_n=calibration[j]['n'],temp_ids=calibration[j]['ids'],
              group='unsupported' if not support else 'high' if risky else 'regular'))
    return dict(high=hi,regular=low,unsupported=small,training_n=total,training_fp=false,rows=audit)

def draw_count(mask,boot):
    ids,w,den=boot
    counts=np.bincount(ids[mask],minlength=w.shape[1]).astype(np.int32)
    return int(np.sum(100*(w@counts)<=den))

def search(r,b,risk,E,C,boot):
    """Largest admissible complete prefix in H. All remaining decisions stay fixed."""
    require(len(r)==len(b)==len(boot[0]) and np.isfinite(r).all() and np.isfinite(C)
            and 0<=E<=C and set(b)<=set(ROUTES),'invalid residual or guards')
    hi=risk['high']; small=risk['unsupported']
    require(sorted(hi+risk['regular']+small)==sorted(ROUTES),'mask partition')
    sources=np.isin(b,hi)
    other=(~sources)&(r>=np.where(np.isin(b,small),C,E))
    ids,w,den=boot
    min_ok=(95*len(den)+99)//100
    cap=int(np.count_nonzero(r>=C))
    require(cap<=len(r)//100 and draw_count(r>=C,boot)>=min_ok,'cluster reference infeasible')
    order=np.flatnonzero(sources & (r>=E))
    order=order[np.argsort(-r[order],kind='stable')]
    fixed=int(other.sum())
    status='selective'
    threshold=None
    if not hi:
        status='fallback_empty_H'
    elif fixed>cap:
        status='fallback_fixed_count'
    elif draw_count(other,boot)<min_ok:
        status='fallback_fixed_draws'
    else:
        # Enumerate every complete block only until the count budget. Evaluate original common draws.
        room=min(cap-fixed,len(order))
        prefix=[0]+[k for k in range(1,room+1) if k==len(order) or r[order[k-1]]>r[order[k]]]
        base=w@np.bincount(ids[other],minlength=w.shape[1]).astype(np.int32)
        cumulative=np.cumsum(w[:,ids[order[:room]]],axis=1,dtype=np.int32)
        admissible=[k for k in prefix if k==0 or int(np.count_nonzero(
                   100*(base+cumulative[:,k-1])<=den))>=min_ok]
        k=max(admissible)
        threshold=E if k==len(order) else max(E,float(np.nextafter(r[order[k]],np.inf)))
        require(math.isfinite(threshold),'unbounded cut')
    offsets={str(j):float(C if status!='selective' or j in small else threshold if j in hi else E) for j in ROUTES}
    mask=r>=offset_array(b,offsets)
    n_pass=draw_count(mask,boot)
    require(int(mask.sum())<=cap and n_pass>=min_ok and not (mask&(r<E)).any(),'budget miss')
    if status=='selective':
        require(int(mask[sources].sum())==k and np.array_equal(mask&~sources,other),'prefix mismatch')
    else:require(np.array_equal(mask,r>=C),'forced fallback')
    return dict(mode=status,reject_all=False,offsets=offsets,high_threshold=threshold,
          bound=cap,actual=int(mask.sum()),draw_pass=n_pass,fixed_outside=fixed,
          high_at_empirical=len(order),high_retained=int((mask&sources).sum()),
          effective=bool(status=='selective' and any(offsets[str(j)]!=C for j in ROUTES if (b==j).any())
                     and any(offsets[str(j)]!=E for j in ROUTES if (b==j).any())),
          cal_at_cut=int((r==offset_array(b,offsets)).sum()),
          high_underfill=int(cap-mask.sum()),empirical=float(E),cluster95=float(C))

def offset_array(branch,offsets):
    require(set(offsets)==set(map(str,ROUTES)) and np.isin(branch,ROUTES).all(),'unknown branch')
    out=np.zeros(len(branch),dtype=np.float64)
    for j in ROUTES:out[branch==j]=offsets[str(j)]
    require(np.isfinite(out).all() and np.all(out>=0),'invalid bound')
    return out

def train_risk(source,temporary,sp,train,minimum):
    """No registration scores and no validation fold are arguments to this calculation."""
    m.split_check(sp)
    require(not source.rank.any() and not temporary.rank.any() and set(source.fold)==set(sp['fit']) and
        set(temporary.fold)=={sp['temp']} and sp['check'] not in set(source.fold)|set(temporary.fold)
        and not np.intersect1d(source.identity,temporary.identity).size,'role leakage')
    require(m.qsignature(source)==train['source_U'],'training identity or order')
    require({(q['src'],q['dst']) for q in train['directions']}=={tuple(sp['fit']),tuple(sp['fit'][::-1])},
            'unexpected cross-fit')
    data=[]
    for leg in train['directions']:
        first=m.part(source,[leg['src']]);second=m.part(source,[leg['dst']])
        require(not np.intersect1d(first.identity,second.identity).size and
                m.qsignature(first)==leg['source_rule']['source_U'],'crossfit identity')
        basis=leg['source_rule']['shapes']['FBCC']
        src=a.residual(first,basis)
        E0=m.cut(src,len(first)//100)
        verify=leg['effects']['FBCC']
        require(E0==verify['offset'] and int((src>=E0).sum())==verify['origin_fp'],'fit cut')
        dst=a.residual(second,basis)
        events=(dst>=E0)
        require(int(events.sum())==verify['destination_fp'] and len(dst)==leg['n_u'],'transport')
        data.append(group_counts(second,events))
    return risk_mask(data,group_counts(temporary),minimum)

def only_fbcc(state):
    # Strip NP optimization, training Kd details and unrelated methods before risk selection.
    learn=state['training']
    return dict(source_U=learn['source_U'],shapes={'FBCC':learn['shapes']['FBCC']},
        directions=[dict(src=d['src'],dst=d['dst'],n_u=d['n_u'],effects={'FBCC':d['effects']['FBCC']},
            source_rule=dict(source_U=d['source_rule']['source_U'],
                shapes={'FBCC':d['source_rule']['shapes']['FBCC']})) for d in learn['directions']])

def calibrate(train,temp,sp,learn,cal,cfg):
    m.split_check(sp)
    require(m.qsignature(temp)==cal['source'] and cal['cluster_seed']==cfg['cluster_seed']+sp['temp']
            and cal['replicates']==cfg['replicates'],'temp provenance')
    records=cal['plans']['FBCC']['rules']
    if (any(records[j]['reject_all'] for j in ['empirical','cluster95']) or
        not all(m.enough(q,cfg) for q in [temp,*(m.part(train,[j])for j in sp['fit'])])):
        return dict(risk=None,guard=dict(reject_all=True,mode='reject_support',offsets=None,effective=False,
                  actual=0,bound=0,draw_pass=None))
    risk=train_risk(train,temp,sp,learn,cfg['minimum_each_training_direction_and_temp'])
    residual=a.residual(temp,learn['shapes']['FBCC'])
    boot=g.draws(temp.identity,cal['replicates'],cal['cluster_seed'])
    ic=g.iid_cap(len(temp),1)
    original=g.offsets(residual,1,*boot,ic)
    for name in ('empirical','cluster95'):
        old=records[name]
        require(all(old[x]==original[name][x] for x in ('offset','limit','fp','boot_pass')),'baseline mismatch')
    result=search(residual,routes(temp),risk,records['empirical']['offset'],records['cluster95']['offset'],boot)
    return dict(risk=risk,guard=result)

def gate(rows):
    # Only FT PQ64 FBCC fixed thresholds participate. Never inspect A or secondary results here.
    primary=[q for q in rows if (q['family'],q['profile'],q['method'])==('FT','PQ64','FBCC')]
    detail={}
    for flag in ('empirical','cluster95','selective'):
        part=[q for q in primary if q['guard']==flag]
        require(sorted(q['fold']for q in part)==[0,1,2,3],'four folds')
        total=lambda k:sum(int(q[k]) for q in part)
        detail[flag]=dict(tp=total('tp'),fp=total('fp'),nu=total('n_u'),nk=total('n_k'),
            met=sum(100*q['fp']<=q['n_u'] for q in part),
            valid=all(not q['reject_all'] and q['tp']>0 for q in part),active=sum(q['effective']for q in part))
    e,c,v=detail.values()
    require(all(q['nu']==21533 and q['nk']==41982 for q in detail.values()),'primary denominator')
    gates=dict(four_folds=v['met']==4,pooled=100*v['fp']<=v['nu'],positive_no_reject=all(q['valid']for q in detail.values()),
               active=v['active']>=1,improve_empirical=v['met']>e['met'],retain_99pct=e['tp']>0 and
               100*v['tp']>=99*e['tp'],recover_cluster=v['tp']>c['tp'])
    return dict(metrics=detail,checks=gates,failed=[x for x,y in gates.items()if not y],
          result='KEEP_FOR_FOLLOWUP' if all(gates.values()) else 'NOT_ADOPTED',
          required_tp=(99*e['tp']+99)//100,new_tp_loss=e['tp']-v['tp'],tp_recovered=v['tp']-c['tp'],
          A_used=False,secondary_selection=False,independent_confirmation=False)

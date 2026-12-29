"""Prespecified score transformations, fixed decisions, and paired ID-bootstrap summaries."""
import numpy as np
from .common import BR, METHODS, GUARDS, require, pin_dict
from research.btnet_np import allocation as a, guard as g, evaluate as e

def base(block):
    b=dict(shape={m:block['shape'][m] for m in METHODS[:-1]},
           shift=block['plan']['C']['shift'],shrink=block['shrink']['C'])
    require(b['shrink'] in a.FOLD_GRID and len(b['shift'])==3 and np.isfinite(b['shift']).all(),'NP-C')
    return b
def residuals(b,q):
    z={m:a.residual(q,sh) for m,sh in b['shape'].items()}
    z['NP-C']=z['C']-b['shrink']*np.take(b['shift'],q.group)
    require(set(z)==set(METHODS) and all(x.shape==(len(q),) and np.isfinite(x).all()
              and x.dtype==np.float64 for x in z.values()),'six finite residuals')
    return z
def rule_hash(key,b,m,guard,opt):
    return pin_dict(dict(block=key,method=m,guard=guard,params=b['shape']['C' if m=='NP-C' else m],
        adjustment=[b['shrink'],b['shift']] if m=='NP-C' else None,record=opt,
        predicate='float64 residual >= offset, rank in 1..20 for Kd'))
def exhaustive_limits(r,boot,ic):
    """Independent ascending through all feasible caps. Do not split ties."""
    ids,weights,den=boot
    order=np.argsort(-r,kind='stable')
    desc=r[order]
    draws=weights[:,ids[order[:ic]]].cumsum(axis=1)
    coverage=np.sum(100*draws<=den[:,None],axis=0)
    ix=np.flatnonzero((coverage*100>=95*len(den)) & (desc[:ic]!=desc[1:ic+1]))
    return {'empirical':len(r)//100,'cluster95':int(ix[-1])+1 if ix.size else 0}
def safety_one(r,boot,ic,prior):
    opt=g.offsets(r,1,*boot,ic)
    order=np.sort(r)[::-1]
    limits=exhaustive_limits(r,boot,ic)
    verified={}
    diagnostics={}
    for guard in GUARDS:
        choice=opt[guard]
        limit=limits[guard]
        z=choice['offset']
        u=order[limit]
        require(choice==prior[guard] and choice['limit']==limit and np.isfinite(z)
            and z==max(0.,np.nextafter(u,np.inf)) and choice['fp']==int((r>=z).sum())<=limit,
            'frozen offset or safety count drift')
        require(guard=='empirical' or choice['boot_pass']*100>=95*len(boot[2]),'coverage')
        verified[guard]=choice
        diagnostics[guard]=dict(first_excluded_value=float(u),excluded_block_size=int((r==u).sum()),
            tie_straddles_limit=bool(limit>0 and order[limit-1]==u),at_offset=int((r==z).sum()),
            unconstrained_positive=int((r>=0).sum()),used_fp=choice['fp'],
            fp_unused_nominal=len(r)//100-choice['fp'],actual_pct=100*choice['fp']/len(r))
    return verified,diagnostics
def events(ru,rk,eligible,off):
    require(np.isfinite(off) and off>=0 and np.isfinite(ru).all() and np.isfinite(rk).all()
        and rk.shape==eligible.shape and eligible.dtype==np.bool_,'decision inputs')
    return dict(u=ru>=off,k=eligible & (rk>=off),ut=ru==off,kt=eligible & (rk==off))
def fixed_row(index,f,pf,m,guard,rule,masked,k,kp,up,branch_u,branch_k):
    opt=rule['guards'][m][guard]
    prefix=dict(family=f,profile=pf,target=1,method=m)
    row,trace,_=e.summaries(prefix,kp,up,k,masked['k'],masked['u'],opt['offset'],guard,None)
    row.pop('shortfall_warning')
    row.update(index=index,safety_n=10929,safety_cap=opt['limit'],safety_fp=opt['fp'],
               safety_rate=100*opt['fp']/10929,safety_pass_draws=opt['boot_pass'],
               tie_u=int(masked['ut'].sum()),tie_k_top20=int(masked['kt'].sum()),
               zero_both=bool(not row['tp'] and not row['fp']),positive_tp=bool(row['tp']),
               finite_threshold=bool(np.isfinite(opt['offset'])),observed_met_positive=bool(row['target_met'] and row['tp']),
               rule_sha256=rule['hashes'][m][guard])
    require(row['target_met']==(100*row['fp']<=up.n) and row['fp_budget']==122,'integer budget')
    by=[]
    for b in BR:
        u=branch_u==b
        t=branch_k==b
        nu,nk=int(u.sum()),int(t.sum())
        fp,tp=int(masked['u'][u].sum()),int(masked['k'][t].sum())
        by.append(dict(index=index,**prefix,guard=guard,branch=b,n_u=nu,n_k=nk,fp=fp,tp=tp,
                     fpir_pct=100*fp/nu if nu else '',tpir_pct=100*tp/nk if nk else '',
                     rank_fail=int((t & ~k.eligible).sum()),threshold_fail=int((t & k.eligible & ~masked['k']).sum())))
    for col in ('n_u','n_k','fp','tp','rank_fail','threshold_fail'):
        require(sum(v[col] for v in by)==row[col],'branch additivity '+col)
    return row,trace,by
def paired_contrast(f,pf,method,guard,control,base_guard,frame,idx):
    x=frame[method,guard]
    y=frame[control,base_guard]
    diff=e.paired(x,y,len(x['k']))
    d_fp=int((x['u'] & ~y['u']).sum())
    a_fp=int((y['u'] & ~x['u']).sum())
    require(diff['delta_fp']==d_fp-a_fp,'paired FP')
    if method==control:
        require(diff['gained']==d_fp==0,'guard containment')
    nx,ny=int(x['k'].sum()),int(y['k'].sum())
    return dict(family=f,profile=pf,target=1,method=method,guard=guard,reference=control,
                reference_guard=base_guard,index=idx[method,guard],reference_index=idx[control,base_guard],
                fp_new=x['fp'],fp_ref=y['fp'],tp_new=nx,tp_ref=ny,added_fp=d_fp,removed_fp=a_fp,**diff,
                tp_ratio_pct=100*nx/ny if ny else '',retained_99=bool(ny and 100*nx>=99*ny))
def decision(new,old):
    require(new['n_u']==old['n_u']==12221 and new['n_k']==old['n_k']==20563,'primary denominator')
    gates=dict(cluster_meets=100*new['fp']<=12221,empirical_misses=100*old['fp']>12221,
          positive_tp_both=min(new['tp'],old['tp'])>0,
          finite_rules=bool(old['finite_threshold'] and new['finite_threshold']),
          retains_99pct=bool(old['tp']>0 and 100*new['tp']>=99*old['tp']))
    return dict(primary=['FT','PQ64','FBCC'],comparison='cluster95 minus empirical',criteria=gates,
      failed=[k for k,ok in gates.items() if not ok],result='SUPPORT_REPLACEMENT' if all(gates.values()) else 'NOT_ADOPTED',
      min_tp=(99*old['tp']+99)//100,tp_loss=old['tp']-new['tp'],tp_loss_allowed=old['tp']//100,
      fp_saved=old['fp']-new['fp'],fp_budget=122,reserve='NOT_ADOPTED',winner_selection=False,
      exploratory=True,formal_guarantee=False,official=False)

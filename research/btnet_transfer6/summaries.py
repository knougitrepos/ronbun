"""Fixed paired outcomes. Stratify by branch after drawing each identity once per replicate position."""
from . import common as x
from .common import A,B,ROUTES,METHODS,PAIRS,Y,read,rows,table,log,require,listing,PRE,sha
from .apply import unpack,lockB,read_B,f5blob
from research.btnet_np import guard as g
from research.btnet_np.allocation import key
import time,numpy as np

def interval(values):
    valid=values[np.isfinite(values)]
    return (*(map(float,np.percentile(valid,[2.5,97.5])) if valid.size else [None,None]),int(valid.size))
def fraction(n,d):return 100*n/d if d else None
def idpanel(ident,n,seed):
    ids,w,den=g.draws(ident,n,seed)
    return ids,w.astype(np.float64)
def project(f,pf,order,core,events,data,draws):
    cells=len(order)
    bu,bk=data['u_branch'],data['k_branch']
    pos=(data['rank']>=1)&(data['rank']<=20)
    require(len(pos)==len(bk) and len(core)==cells,'projection lengths')
    out={k:[] for k in ('overall','branches','paired','paired_branches')}
    mask={k:unpack(events[k],len(bu if k in ('fp','ut')else bk))for k in ('fp','tp','ut','kt')}
    require(all(m.shape[0]==cells for m in mask.values()) and not (mask['tp']&~pos).any(),'rank predicate')
    for br in [0,*ROUTES]:
        h=dict(family=f,profile=pf)
        if br:h.update(branch=br)
        counts={};n={};boots={};pop={};arrays={};totals={};ties={}
        for k,role,tie,branch in [('fp','u','ut',bu),('tp','k','kt',bk)]:
            at=(branch==br) if br else np.ones(len(branch),bool)
            n[k]=int(at.sum())
            bits=mask[k][:,at];arrays[k]=bits
            totals[k]=bits.sum(axis=1).astype(int)
            ties[k]=mask[tie][:,at].sum(axis=1).astype(int)
            ii,w=draws[role];who=ii[at];num=w.shape[1]
            per=np.stack([np.bincount(who[m],minlength=num)for m in bits],axis=1)
            sizes=np.bincount(who,minlength=num)
            pop[k]=int((sizes>0).sum());counts[k]=per
            Den=w@sizes
            boots[k]=np.divide(100*(w@per),Den[:,None],out=np.full((len(Den),cells),np.nan),where=Den[:,None]>0)
        rf=int((~pos & ((bk==br) if br else True)).sum())
        for i,(method,guard)in enumerate(order):
            c=core[i]
            require((c['family'],c['profile'],c['method'],c['guard'])==(f,pf,method,guard),'row order')
            rr=dict(**h,method=method,guard=guard,n_u=n['fp'],ids_u=pop['fp'],n_k=n['tp'],ids_k=pop['tp'],
               ties_u=int(ties['fp'][i]),ties_k_top20=int(ties['tp'][i]),rank_fail=rf,threshold_fail=n['tp']-rf-int(totals['tp'][i]))
            for k in ('fp','tp'):
                w=int(totals[k][i])
                lo,hi,num=interval(boots[k][:,i])
                rr.update({k:w,k+'ir_pct':fraction(w,n[k]),k+'ir_low':lo,k+'ir_high':hi,k+'_valid_draws':num,
                        k+'_ids':int((counts[k][:,i]>0).sum()),k+'_max_per_id':int(counts[k][:,i].max())})
            require(rr['threshold_fail']>=0,'failure categories')
            if not br:
                for k,v in rr.items():
                    if k in c:require(str(v)==str(c[k]),'locked value '+k)
                rr.update({k:v for k,v in c.items() if k not in rr})
            out['branches' if br else 'overall'].append(rr)
        for i,(method,guard)in enumerate(order[:-1]):
            pair=dict(**h,reference=method,guard=guard,comparison='selective',n_u=n['fp'],n_k=n['tp'])
            for k in ('fp','tp'):
                v,o=arrays[k][-1],arrays[k][i]
                gained=int((v&~o).sum());lost=int((o&~v).sum());delta=gained-lost
                lo,hi,sz=interval(boots[k][:,-1]-boots[k][:,i])
                require(delta==int(v.sum())-int(o.sum()),'paired difference')
                pair.update({k+'_new':int(v.sum()),k+'_ref':int(o.sum()),k+'_added':gained,k+'_removed':lost,
                     k+'_delta':delta,k+'ir_pp':fraction(delta,n[k]),k+'ir_lo_pp':lo,k+'ir_hi_pp':hi,k+'_valid_draws':sz})
            pair.update(tp_ratio_pct=fraction(pair['tp_new'],pair['tp_ref']),
              retain_99pct=bool(pair['tp_ref'] and 100*pair['tp_new']>=99*pair['tp_ref']))
            out['paired_branches' if br else 'paired'].append(pair)
    return out
def two_locks(z,seal):
    pack,B0,bpin=lockB(z,seal)
    A0,apin=x.load_receipt('A_locked','A_LOCKED','06_A.json',seal)
    require(A0['B_pin']==bpin and A0['decision_changed'] is False,'A phase')
    return pack,B0,bpin,A0,apin
def aggregate(z,env,io,seal,then):
    pack,B0,bpin,A0,apin=two_locks(z,seal)
    sheets={}
    totals={tag:rows(Y/'summary'/(tag+'_core.csv'))for tag in ('B','A')}
    s=z['bootstrap']; common=None
    for j,(f,pf)in enumerate(PAIRS):
        data=read_B(f,pf,B0)
        if common is None:
            common={k:data[k]for k in ('u_id','k_id','u_branch','k_branch')}
            draw={r:idpanel(common[r+'_id'],s['replicates'],s['validation_'+k+'_seed'])for r,k in [('u','unknown'),('k','known')]}
        require(all(np.array_equal(v,data[k])for k,v in common.items()),'paired units')
        secondary=f5blob('private/A_'+key(f,pf,1)+'.npz',A0)
        for tag,order,ev in [('B',B,data),('A',A,secondary)]:
            selected=[r for r in totals[tag] if (r['family'],r['profile'])==(f,pf)]
            for k,v in project(f,pf,order,selected,ev,data,draw).items():sheets.setdefault(tag+'_'+k,[]).extend(v)
        log('summaries',j+1,4,f+' '+pf+' overall, branch and paired ID intervals.',elapsed_s=round(time.monotonic()-then,3))
    paths=[]
    for name,values in sheets.items():
        p=Y/'summary'/(name+'.csv')
        table(p,values);paths.append(p)
    count={k:len(v)for k,v in sheets.items()}
    require(count=={tag+'_'+k:(n-int('paired' in k))*(16 if 'branches' in k else 4) for tag,n in [('A',7),('B',13)]
           for k in ('overall','branches','paired','paired_branches')},'matrix')
    h=x.receipt('summary',dict(preseal=PRE,code=seal,env=env,files=listing(paths),B_pin=bpin,A_pin=apin,
       matrix=count,replicates=s['replicates'],access=io.record(),elapsed_s=time.monotonic()-then),'SUMMARIZED','07_summary.json')
    print('SUMMARIZED',h,count)

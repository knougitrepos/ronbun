"""Independent development-only checks of risk masks, calibration, locked decisions and inference statistics."""
from . import common as d
from .common import Y,U,R,S,N,require,read,rows,write,now,log,sha,pinned,ROUTES,B,A,FAMS,PFS,PAIR,marker
import time,itertools,numpy as np
from research.btnet_np import allocation as a
from research.btnet_reserve import methods as legacy

def eq(x,y,tol=1e-10):
    if y is None:require(x in (None,''),'missing should be blank')
    else:require(abs(float(x)-float(y))<=tol,f'arithmetic mismatch {x!r} {y!r}')
def unpack(z,n,arms):
    require(z.dtype==np.uint8 and z.shape==(arms,(n+7)//8),'bit matrix dimensions')
    encoded=np.unpackbits(z,axis=1,bitorder='little')
    require(not encoded[:,n:].any(),'unexpected padding')
    return encoded[:,:n].astype(bool)
def index_draws(q,seed):
    uid,ix,count=np.unique(q.identity,return_counts=True,return_inverse=True)
    samples=np.random.default_rng(seed).integers(0,len(uid),(2000,len(uid)))
    return ix,samples,count[samples].sum(axis=1)
def branch(q):
    b=np.rint(np.exp2(q.feats['log2_res']))
    return np.take(ROUTES,np.searchsorted([7,14,28],b,side='left'))
def direct(q,shape):
    return a.residual(q,shape)
def ci_check(row,key1,key2,s):
    s=s[np.isfinite(s)]
    pair=np.percentile(s,[2.5,97.5]) if len(s) else [None,None]
    for name,val in zip([key1,key2],pair,strict=True):eq(row[name],val)
def manual_guard(q,prior,spec):
    """Verify the actual rule and that the next larger complete tie group would be infeasible."""
    tr=prior['training'];tmp=prior['calibration']
    sp=spec['split'];policy=spec['guard']
    only=q.take(np.isin(q.fold,sp['fit']))
    temp=q.take(q.fold==sp['temp'])
    require(not set(only.identity)&set(temp.identity) and sp['check'] not in set(temp.fold)|set(only.fold),'rotation guard')
    old=tmp['plans']['FBCC']['rules']
    if policy['reject_all']:
        require(any(old[k]['reject_all']for k in d.GUARDS) or
           any(len(w)<1000 or np.unique(w.identity).size<100 for w in
               [temp]+[only.take(only.fold==v)for v in sp['fit']]),'unexplained abstention')
        return
    oa,oc=[old[g]['offset']for g in d.GUARDS]
    n=np.zeros((2,4),np.int64);h=n.copy();ids=n.copy()
    for i,e in enumerate(tr['directions']):
        train=only.take(only.fold==e['src'])
        dst=only.take(only.fold==e['dst'])
        require(not np.isin(train.identity,dst.identity).any(),'identity overlap')
        shape=e['source_rule']['shapes']['FBCC']
        train_res=direct(train,shape)
        boundary=max(0.,float(np.nextafter(np.sort(train_res)[-(1+len(train)//100)],np.inf)))
        scores=direct(dst,shape);b=branch(dst)
        for j,k in enumerate(ROUTES):
            n[i,j]=(b==k).sum()
            ids[i,j]=np.unique(dst.identity[b==k]).size
            h[i,j]=((b==k)&(scores>=boundary)).sum()
    bt=branch(temp);risk=[];sparse=[]
    for j,k in enumerate(ROUTES):
        nh,fh=n[:,j].sum(),h[:,j].sum()
        if min(n[:,j])<100 or min(ids[:,j])<20 or (bt==k).sum()<100 or np.unique(temp.identity[bt==k]).size<20:
            sparse.append(k)
        elif fh*100>nh and fh*n.sum()>h.sum()*nh:risk.append(k)
        r=spec['risk']['rows'][j]
        require(r['branch']==k and r['fit_u']==nh and r['fit_fp']==fh,'training evidence')
    require(risk==spec['risk']['high'] and sparse==spec['risk']['unsupported'],'training risk selection')
    res=direct(temp,tr['shapes']['FBCC'])
    ix,samples,den=index_draws(temp,26122601+sp['temp'])
    def coverage(hits):
        h=np.bincount(ix[hits],minlength=samples.shape[1])
        return int(np.sum(h[samples].sum(axis=1)<=den//100))
    cap=int((res>=oc).sum())
    require(cap==policy['bound'] and cap<=len(temp)//100 and coverage(res>=oc)>=1900,'cluster baseline')
    high=np.isin(bt,risk)
    locked=(~high)&(res>=np.where(np.isin(bt,sparse),oc,oa))
    def feasible(mask):return int(mask.sum())<=cap and coverage(mask)>=1900
    cuts=policy['offsets']
    eligible=bool(risk) and feasible(locked)
    require(eligible==(policy['mode']=='selective'),'fallback')
    if not eligible:
        require(all(cuts[str(k)]==oc for k in ROUTES),'fallback values')
        mask=res>=oc
    else:
        t=policy['high_threshold']
        require(t>=oa and all(cuts[str(k)]==(oc if k in sparse else t if k in risk else oa)
                             for k in ROUTES),'selective offsets')
        mask=locked|(high&(res>=t))
        reject=res[high&(res>=oa)&(res<t)]
        if len(reject):
            nxt=reject.max()
            require(t==np.nextafter(nxt,np.inf) and not feasible(locked|(high&(res>=nxt))),'maximal tie-safe choice')
        else:require(t==oa,'unnecessary adjustment')
    require(feasible(mask) and policy['actual']==mask.sum() and policy['draw_pass']==coverage(mask),'actual calibration')
def independent_boundaries(arrays):
    """Brute-force intersection of attainable false counts."""
    n=len(arrays[0])
    room=set(range(n//100+1))
    for values in arrays:
        z=np.sort(values)[::-1]
        room.intersection_update({0}|set(np.flatnonzero(z[:n//100]!=z[1:n//100+1])+1))
    return int(max(room))
def read_tables(kind):
    return {name:rows(Y/'summary'/f'{kind}_{name}.csv')for name in
           ('folds','branches','pooled','pooled_branches','paired','paired_branches')}
def sub(table,prefix):
    return [r for r in table if all(r[k]==str(v)for k,v in prefix.items())]
def verify_rate(r,n,m,f,t,eligible):
    for key,val in dict(n_u=n,n_k=m,fp=f,tp=t,rank_fail=m-eligible,threshold_fail=eligible-t,
                     fpir_pct=100*f/n if n else None,tpir_pct=100*t/m if m else None).items():eq(r[key],val)
def bootstrap_group(cells,order,table,prefix):
    """Re-sum event counts by direct indexing, without the producer's weight matrix."""
    for b in [0,*ROUTES]:
        rates={};bits={};eligible=0
        for k,name,seed in [('u','fp',26122731),('k','tp',26122741)]:
            numerator=np.zeros((len(order),2000),np.int64);den=np.zeros(2000,np.int64)
            masks=[]
            for cell in cells:
                ids,indices=cell[k+'_draw']
                keep=cell[k+'_br']==b if b else np.ones(len(ids),bool)
                masks.append(cell[name][:,keep])
                den+=np.bincount(ids[keep],minlength=indices.shape[1])[indices].sum(axis=1)
                for i,bit in enumerate(cell[name]):
                    numerator[i]+=np.bincount(ids[keep&bit],minlength=indices.shape[1])[indices].sum(axis=1)
                if k=='k':eligible+=int((cell['rank']&keep).sum())
            bits[name]=np.concatenate(masks,axis=1)
            rates[name]=np.divide(100.*numerator,den,out=np.full_like(numerator,np.nan,dtype=float),where=den>0)
        q=prefix if not b else dict(**prefix,branch=b)
        name='pooled_branches' if b else 'pooled'
        rr=sub(table[name],q)
        pairs=sub(table['paired_branches' if b else 'paired'],q)
        n,m=bits['fp'].shape[1],bits['tp'].shape[1]
        require(len(rr)==len(order) and len(pairs)==len(order)-1,'summary dimension')
        for i,(method,guard)in enumerate(order):
            row=rr[i]
            require((row['method'],row['guard'])==(method,guard),'pooled order')
            verify_rate(row,n,m,int(bits['fp'][i].sum()),int(bits['tp'][i].sum()),eligible)
            if not b:
                relevant=sub(table['folds'],dict(**prefix,method=method,guard=guard))
                eq(row['folds_met'],sum(100*int(x['fp'])<=int(x['n_u'])for x in relevant))
                require(row['pooled_met']==str(int(row['fp'])<=n//100),'pooled goal')
            for key in ['fp','tp']:
                ci_check(row,key+'ir_low',key+'ir_high',rates[key][i])
                eq(row[key+'_valid_draws'],np.isfinite(rates[key][i]).sum())
                if i==len(order)-1:continue
                pair=pairs[i]
                require(pair['reference']==method and pair['guard']==guard,'pair key')
                delta=rates[key][-1]-rates[key][i]
                ci_check(pair,key+'ir_lo_pp',key+'ir_hi_pp',delta)
                x,y=bits[key][-1],bits[key][i]
                eq(pair[key+'_added'],np.count_nonzero(x>y));eq(pair[key+'_removed'],np.count_nonzero(x<y))
                eq(pair[key+'_new'],x.sum());eq(pair[key+'_ref'],y.sum());eq(pair[key+'_delta'],x.sum()-y.sum())
                eq(pair[key+'ir_pp'],100*(int(x.sum())-int(y.sum()))/len(x)if len(x)else None)

def verify_group(f,pf,z,source,meta,tables,order,old):
    keys=dict(family=f,profile=pf)
    u,k=[legacy.inputs(f,pf,name,source['inputs'])for name in ('fit','Kd')]
    for q in [u,k]:
        require(sum(np.unique(q.identity[q.fold==i]).size for i in range(4))==np.unique(q.identity).size,'role ID')
    cells={'B':[],'A':[]}
    total=0
    for v in range(4):
        tag=f'{f}_{pf}_v{v}';prefix=dict(**keys,fold=v)
        spec=read(Y/'rules'/(tag+'.json'));prior=d.legacy('rules/'+tag+'.json',meta)
        require(spec['split']==prior['split']==z['splits'][v] and spec['training_rule_pin']==meta['rules/'+tag+'.json']['sha256'],'spec')
        manual_guard(u,prior,spec)
        uv=u.take(u.fold==v);kv=k.take(k.fold==v)
        u_br,k_br=branch(uv),branch(kv)
        eligible=(kv.rank>=1)&(kv.rank<21)
        train=prior['training'];plans=prior['calibration']['plans']
        def basis(q):
            results={m:direct(q,train['shapes'][m])for m in d.METHODS[:-1]}
            results['NP-C']=results['C']-train['lambda']*np.array(train['np_allocation']['shift'])[q.group]
            return results
        ur,kr=basis(uv),basis(kv)
        policy=spec['guard']
        rejected=policy['reject_all']
        if not rejected:
            def convert(br):return np.array([policy['offsets'][str(b)]for b in br])
            offu,offk=convert(u_br),convert(k_br)
            ur['selective']=ur['FBCC']-(offu-policy['empirical'])
            kr['selective']=kr['FBCC']-(offk-policy['empirical'])
        matched=independent_boundaries(list(ur.values()))
        ud=index_draws(uv,26122731+v)[:2];kd=index_draws(kv,26122741+v)[:2]
        for kind in ['B','A']:
            count=len(order[kind])
            bits=d.arrays((Y/'private'/f'{kind}_{tag}.npz').read_bytes())
            fp=unpack(bits['fp'],len(uv),count);tp=unpack(bits['tp'],len(kv),count)
            require(np.array_equal(np.unpackbits(bits['eligible'],bitorder='little',count=len(kv)),eligible)
                    and not tp[:,~eligible].any(),'rank-20 gate')
            cells[kind].append(dict(fp=fp,tp=tp,rank=eligible,u_draw=ud,k_draw=kd,u_br=u_br,k_br=k_br))
            tt=tables[kind]
            records=sub(tt['folds'],prefix)
            regions=sub(tt['branches'],prefix)
            require(len(records)==count and len(regions)==4*count,'fold shape')
            for j,(method,guard) in enumerate(order[kind]):
                row=records[j]
                require((row['method'],row['guard'])==(method,guard),'record order')
                if j==count-1 and rejected:
                    require(not fp[j].any() and not tp[j].any() and row['reject_all']=='True','failed closed')
                else:
                    label=method
                    if kind=='A':
                        tu=tk=np.nextafter(np.sort(ur[method])[::-1][matched],np.inf)
                        require(int(fp[j].sum())==matched==int(row['common_fp']) and float(row['cut'])==tu,'A shared count')
                    elif guard=='selective':
                        tu,tk=offu,offk
                    else:
                        tu=tk=plans[method]['rules'][guard]['offset']
                        oldrec=old[f,pf,str(v),method,guard]
                        require(row['u_hash']==oldrec['u_bit_sha'] and row['k_hash']==oldrec['k_bit_sha'],'historical events')
                    require(np.array_equal(fp[j],ur[label]>=tu) and np.array_equal(tp[j],eligible&(kr[label]>=tk)),
                         'predicate '+str((kind,tag,j)))
                    eq(row['u_equal'],(ur[label]==tu).sum());eq(row['k_equal'],(eligible&(kr[label]==tk)).sum())
                verify_rate(row,len(uv),len(kv),int(fp[j].sum()),int(tp[j].sum()),int(eligible.sum()))
                require(int(row['fp_budget'])==len(uv)//100 and row['met']==str(bool(fp[j].sum()<=len(uv)//100)),'target')
                for b,s in zip(ROUTES,regions[4*j:4*j+4],strict=True):
                    require(s['branch']==str(b) and s['method']==method and s['guard']==guard,'route keys')
                    verify_rate(s,int((u_br==b).sum()),int((k_br==b).sum()),int(fp[j,u_br==b].sum()),
                                int(tp[j,k_br==b].sum()),int(eligible[k_br==b].sum()))
                total+=len(uv)+len(kv)
    for k in cells:bootstrap_group(cells[k],order[k],tables[k],keys)
    return total

def audit(z,source,meta,seal,env,io,clock):
    from .run import locked,assert_phase,ORDER_A
    locked(seal)
    e=read(Y/'checks/evaluation.json');b=read(Y/'checks/B_locked.json')
    require(sha(Y/'checks/evaluation.json')==read(U/'06_computed.json')['receipt']==(Y/'COMPUTED').read_text().strip() and
       sha(Y/'checks/B_locked.json')==e['B_receipt']==(Y/'B_LOCKED').read_text().strip() and not b['A_used']
       and e['code']==b['code']==seal,'evaluation lock')
    pinned(b['files']);pinned(e['A_files'])
    old={(x['family'],x['profile'],x['fold'],x['method'],x['guard']):x for x in d.old_rows('B_folds',meta)}
    prior=d.old_rows('B_pooled',meta)
    require(len(prior)==72,'historical matrix')
    data={t:read_tables(t)for t in ['A','B']}
    order={'B':B,'A':ORDER_A}
    total=0
    for i,(f,pf) in enumerate(itertools.product(FAMS,PFS),1):
        total+=verify_group(f,pf,z,source,meta,data,order,old)
        log('audit',i,4,f'{f} {pf} decisions, calibration and cluster intervals checked',elapsed=round(time.monotonic()-clock,2))
    require(total==4*(21533+41982)*20,'audit denominator')
    gate=read(Y/'checks/decision.json')
    active=sub(data['B']['pooled'],dict(family='FT',profile='PQ64',method='FBCC'))
    emp,cl,new=active
    fs=sub(data['B']['folds'],dict(family='FT',profile='PQ64',method='FBCC'))
    oldtp,newtp=int(emp['tp']),int(new['tp'])
    checks=dict(four_folds=int(new['folds_met'])==4,pooled=int(new['fp'])<=215,
       positive_no_reject=all(q['reject_all']=='False' and int(q['tp'])>0 for q in fs),
       active=any(q['effective']=='True' for q in fs if q['guard']=='selective'),
       improve_empirical=int(new['folds_met'])>int(emp['folds_met']),
       retain_99pct=oldtp>0 and oldtp-newtp<=oldtp//100,recover_cluster=newtp>int(cl['tp']))
    require(gate==b['decision'] and gate['checks']==checks and (gate['result']=='KEEP_FOR_FOLLOWUP')==all(checks.values()),'decision')
    receipt=dict(status='PASS',at=now(),elapsed_s=time.monotonic()-clock,env=env,code=seal,evaluation=e['B_receipt'],
        computed=sha(Y/'checks/evaluation.json'),calibrations=16,prior_controls=192,checked_decisions=total,
        B=208,A=112,branch_rows=1280,pooled_ci_and_pair_arrays_checked=True,replicates=2000,
        differences=0,main=gate,io=assert_phase(io,'audit'),independent_aggregation=True,
        limitation='Uses existing residual engine. Separate cap feasibility, sorted boundary, direct resampling and event replay.')
    pin=write(Y/'checks/audit.json',receipt)
    write(U/'07_audit.json',dict(at=now(),status='PASS',receipt=pin,total_event_checks=total))
    print('AUDIT PASS',pin,total,flush=True)

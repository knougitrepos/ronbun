"""Independent counts, shifts, tie blocks and direct empirical-cluster prefix checks. No refitting."""
from __future__ import annotations
from collections import Counter
from fractions import Fraction
import math, sys, time, traceback
import numpy as np
from scipy.stats import binom
from threadpoolctl import threadpool_limits
from . import common as c
OUT=c.OUT
TAB=OUT/'summary'
CHECK=OUT/'checks'
COUNT=Counter()
def ok(yes,kind):
    if not yes:raise AssertionError(kind)
    COUNT[kind]+=1
def exact_num(row,k,x):
    if x is None:ok(row[k]=='','missing '+k)
    else:ok(int(row[k])==int(x),'integer '+k)
def close(row,k,x):
    if x is None:ok(row[k]=='','missing '+k)
    else:ok(math.isclose(float(row[k]),float(x),rel_tol=0,abs_tol=1e-10),'scalar '+k)
def keytable(p,n,fields):
    rows=c.rows(p)
    out={tuple(r[k] for k in fields.split()):r for r in rows}
    ok(len(rows)==len(out)==n,'table keys')
    return out
def subset(x,folds):
    mask=np.isin(x['fold'],folds)
    return {q:v[mask] for q,v in x.items()}
def verify_id(d,x):
    ok(d['folds']==sorted(map(int,np.unique(x['fold']))) and d['n']==len(x['fold'])
        and d['ids']==len(np.unique(x['identity'])) and d['index_sha']==c.digest(x['index'].tobytes())
        and d['id_sequence_sha']==c.digest(x['identity'].tobytes()),'role seal')
def model_scores(model,x,lam):
    # Independent matrix construction: direct hinge expansion from the frozen numeric terms.
    raw=x['score'].astype(np.float64)
    result={}
    for method,b in model['shapes'].items():
        if 'value' in b:pred=b['value']
        else:
            xx=[np.ones(len(raw))]
            for t in b['terms']:
                v=(x[t['feature']]-t['center'])/t['scale']
                if t['kind']=='linear':xx.append(v)
                else:
                    v=np.minimum(np.maximum(v,t['clip_bounds'][0]),t['clip_bounds'][1])
                    xx+=[v,*[np.where(v>k,v-k,0.) for k in t['knots']]]
            coeff=np.array(b['coef'])
            design=np.ascontiguousarray(np.stack(xx).T)
            pred=b['center']+b['scale']*np.matmul(design,coeff)
        result[method]=raw-pred
    result['NP-C']=result['C']-float(lam)*np.asarray(model['np_allocation']['shift'])[x['group']]
    return result
def boundary(r,b):
    return max(0.,math.nextafter(float(np.partition(r,len(r)-b-1)[len(r)-b-1]),math.inf))
def direct_draws(x,reps,seed):
    ids,count=np.unique(x,return_counts=True)
    picks=np.random.default_rng(seed).integers(0,len(ids),size=(reps,len(ids)))
    return np.asarray([np.bincount(t,minlength=len(ids)) for t in picks],dtype=np.int32),np.sum(count[picks],axis=1)
def cluster_ceiling(order,ids,w,den):
    # Scan *all* attainable prefix lengths directly, rather than the original binary search.
    n=len(ids)
    limit=max([k for k in range(n//100+1) if binom.cdf(k,n,.01)<=.05],default=-1)
    if limit<0:return None
    cl=np.unique(ids,return_inverse=True)[1]
    cs=np.cumsum(w[:,cl[order[:limit]]],axis=1)
    return cs
def directions(learn,u,k,methods):
    lam=learn['lambda']
    ratios={name:[] for name in methods}
    grid=[0,.25,.5,.75,1.]
    cvs=[]
    ok(len(learn['directions'])==2,'directions')
    for d in learn['directions']:
        i,j=d['src'],d['dst']
        ok({i,j}==set(learn['source_U']['folds']),'drift source')
        model=d['source_rule']
        s=subset(u,[i]);t=subset(u,[j]);ks=subset(k,[i])
        verify_id(model['source_U'],s);verify_id(model['source_K'],ks)
        x=model_scores(model,s,lam);y=model_scores(model,t,lam)
        for name in methods:
            o=boundary(x[name],len(x[name])//100)
            n=len(y[name]);fp=int(np.count_nonzero(y[name]>=o))
            record=d['effects'][name]
            ok(o==record['offset'] and fp==record['destination_fp'] and n==d['n_u'] and
               np.count_nonzero(x[name]>=o)==record['origin_fp'],'transport')
            ratios[name].append(max(Fraction(0),Fraction(fp,n)-Fraction(1,100)))
        kt=subset(k,[j])
        ro=model_scores(model,kt,lam)
        ug=[y['C']-z*np.array(model['np_allocation']['shift'])[t['group']] for z in grid]
        kg=[ro['C']-z*np.array(model['np_allocation']['shift'])[kt['group']] for z in grid]
        common=shared(ug)
        cv=[]
        for ix,ar in enumerate(ug):
            cut=math.nextafter(float(np.sort(ar)[-1-common]),math.inf)
            tp=int(np.count_nonzero((kg[ix]>=cut)&(kt['rank']<=20)))
            ok(tp==d['np_hit_grid'][ix] and common==d['np_common_fp'],'training-only lambda scores')
            cv.append(tp/len(kt['rank']))
        cvs.append(cv)
    best=max(range(5),key=lambda j:cvs[0][j]+cvs[1][j])
    gaps=[(cvs[0][best]-a,cvs[1][best]-b) for a,b in zip(*cvs)]
    ok(lam==grid[next(i for i,(a,b) in enumerate(gaps) if (a+b)<=abs(a-b)+2e-15)],'two-way SE coefficient')
    return {name:sum(r)/2 for name,r in ratios.items()}
def shared(arrays):
    b=len(arrays[0])//100
    sorted_arrays=[np.sort(y)[::-1] for y in arrays]
    return max(x for x in range(b+1) if x==0 or all(y[x-1]>y[x] for y in sorted_arrays))
def counts(r,u,k,eligible):
    for col,v in [('n_u',len(u)),('n_k',len(k)),('fp',u.sum()),('tp',k.sum()),
                  ('rank_fail',len(k)-eligible.sum()),('threshold_fail',eligible.sum()-k.sum())]:
        exact_num(r,col,v)
    close(r,'fpir_pct',100*int(u.sum())/len(u) if len(u) else None)
    close(r,'tpir_pct',100*int(k.sum())/len(k) if len(k) else None)
def audit():
    cfg=c.settings()
    c.bootstrap_runtime()
    ac=c.Access().install()
    start=time.monotonic()
    m=c.selected_pins()
    done=c.read(CHECK/'compute.json')
    frozen=c.read(CHECK/'B_frozen.json')
    ok(done['status']=='COMPUTED_PENDING_AUDIT' and not done['cuda_initialized'] and not done['io']['denied'] and
       set(done['io']['prior_files'])==c.META|c.INPUTS,'execution scope')
    ok(c.sha(CHECK/'B_frozen.json')==done['B_sha'] and not frozen['A_read'] and
       c.sha(CHECK/'decision.json')==frozen['decision_sha'] and c.sha(TAB/'A_inner_diagnostic.csv')==done['A_sha'],'B before A')
    ok(c.sha(c.SUP/'04_code_seal.json')==done['started']['code_seal'] and
       c.read(c.SUP/'04_code_seal.json')['new_code']==c.source_code(),'code pin')
    for file,info in frozen['files'].items():ok(c.sha(TAB/file)==info['sha256'],'table digest')
    fk='family profile fold method'
    b=keytable(TAB/'B_folds.csv',288,fk+' guard')
    bb=keytable(TAB/'B_branches.csv',1152,fk+' guard branch')
    pool=keytable(TAB/'B_pooled.csv',72,'family profile method guard')
    diffs=keytable(TAB/'B_differences.csv',72,'family profile method first reference')
    a=keytable(TAB/'A_inner_diagnostic.csv',96,fk)
    mar=keytable(TAB/'margins.csv',96,fk)
    order=[(q,g) for q in cfg['methods'] for g in cfg['guards']]
    ok(frozen['mask_order']==[list(z) for z in order],'mask order')
    for fam in cfg['models']:
        features={r:c.load_npz(fam,r,'features',m['files']) for r in ('fit','Kd')}
        for pf in cfg['profiles']:
            inputs=[]
            for role in ('fit','Kd'):
                sc=c.load_npz(fam,role,pf,m['files'])
                ok(np.array_equal(sc['index'],features[role]['index']),'index')
                inputs.append(dict(features[role],score=sc['score'],rank=sc['rank']))
            u,k=inputs
            all_fa=[];all_tp=[];elig=[];boot=[]
            for sp in cfg['splits']:
                v=sp['check'];cal=sp['temp']
                key=(fam,pf,str(v))
                path=f'{fam}_{pf}_v{v}'
                rf=OUT/'rules'/(path+'.json')
                info=c.read(CHECK/(path+'.json'))
                ok(c.sha(rf)==info['rule_sha']==frozen['rule_hashes'][rf.name] and c.sha(CHECK/(path+'.csv'))==info['counts_sha'],'rule seal')
                block=c.read(rf)
                learn=block['training'];temp=block['calibration']
                ok(block['split']==sp and sorted(sp['fit']+[cal,v])==list(range(4)),'frozen roles')
                vs=subset(u,[v]);vk=subset(k,[v]);cc=subset(u,[cal])
                verify_id(learn['source_U'],subset(u,sp['fit']));verify_id(learn['source_K'],subset(k,sp['fit']))
                verify_id(temp['source'],cc);verify_id(info['held_U'],vs);verify_id(info['held_K'],vk)
                direction=directions(learn,u,k,cfg['methods'])
                rc,uv,kv=[model_scores(learn,xx,learn['lambda']) for xx in (cc,vs,vk)]
                eligible=(vk['rank']>0)&(vk['rank']<=20)
                elig.append(eligible)
                common=shared(list(uv.values()))
                nu=len(cc['rank'])
                w,den=direct_draws(cc['identity'],cfg['replicates'],cfg['cluster_seed']+cal)
                if cfg['KEEP_RAW_RESULTS']:
                    arc=OUT/'private'/(path+'.npz')
                    ok(c.sha(arc)==frozen['private'][arc.name]['sha256'],'packed digest')
                    with np.load(arc,allow_pickle=False) as data:
                        bits=[np.unpackbits(data[x],axis=1,count=nv,bitorder='little') for x,nv in
                              [('fa',len(vs['rank'])),('tp',len(vk['rank']))]]
                aa=[];tt=[]
                for meth in cfg['methods']:
                    cut=math.nextafter(float(np.sort(uv[meth])[-1-common]),math.inf)
                    counts(a[key+(meth,)],uv[meth]>=cut,(kv[meth]>=cut)&eligible,eligible)
                    plan=temp['plans'][meth]
                    e=direction[meth]
                    limit=max(0,(nu*(Fraction(1,100)-e)).__floor__())
                    ok(e==Fraction(plan['margin']['numerator'],plan['margin']['denominator']),'reserve fraction')
                    exact_num(mar[key+(meth,)],'effective',limit)
                    x=rc[meth]
                    ix=np.argsort(-x,kind='stable')
                    cum=cluster_ceiling(ix,cc['identity'],w,den)
                    ok(cum is not None,'iid support')
                    ceiling=max([0]+[q+1 for q in range(cum.shape[1]) if x[ix[q]]>x[ix[q+1]]
                        and np.sum(100*cum[:,q]<=den)*100>=95*len(den)])
                    for guard,mx in [('empirical',nu//100),('cluster95',ceiling),('reserve',limit)]:
                        rule=plan['rules'][guard]
                        reject=guard=='reserve' and mx==0
                        delta=math.inf if reject else boundary(x,mx)
                        ok(rule['limit']==mx and rule['reject_all']==reject and
                            rule['offset']==(None if reject else delta),'calibration boundary')
                        row=b[key+(meth,guard)]
                        exact_num(row,'cal_fp',int((x>=delta).sum()))
                        exact_num(row,'cal_limit',mx)
                        fa=uv[meth]>=delta;tp=eligible&(kv[meth]>=delta)
                        counts(row,fa,tp,eligible)
                        ok((row['met']=='True')==(100*int(fa.sum())<=len(fa)),'fold feasibility')
                        for q,name in [(fa,'u_bit_sha'),(tp,'k_bit_sha')]:
                            ok(row[name]==c.digest(np.packbits(q,bitorder='little').tobytes()),'mask hash')
                        for branch in (7,14,28,112):
                            h=vk['branch']==branch
                            counts(bb[key+(meth,guard,str(branch))],fa[vs['branch']==branch],tp[h],eligible[h])
                        aa.append(fa);tt.append(tp)
                if cfg['KEEP_RAW_RESULTS']:
                    ok(np.array_equal(bits[0],aa) and np.array_equal(bits[1],tt),'mask replay')
                all_fa.append(np.array(aa));all_tp.append(np.array(tt))
                bt=[]
                for obj,x,seed in [(vs,aa,'diagnostic_seed_u'),(vk,tt,'diagnostic_seed_k')]:
                    ids,inv,ncount=np.unique(obj['identity'],return_counts=True,return_inverse=True)
                    picks=np.random.default_rng(cfg[seed]+v).integers(0,len(ids),size=(cfg['replicates'],len(ids)))
                    # Sum events indexed by sampled identity directly, independent of the production weight matrix.
                    ev=np.stack([np.bincount(inv[z],minlength=len(ids))[picks].sum(axis=1) for z in x])
                    bt.append((ev,ncount[picks].sum(axis=1)))
                boot.append(bt)
            fa=np.concatenate(all_fa,axis=1);tp=np.concatenate(all_tp,axis=1)
            rates=[100*sum(t[j][0] for t in boot).astype(np.float64)/sum(t[j][1] for t in boot) for j in (0,1)]
            for idx,(meth,guard) in enumerate(order):
                sr=pool[fam,pf,meth,guard]
                counts(sr,fa[idx],tp[idx],np.concatenate(elig))
                exact_num(sr,'folds_met',sum(100*int(x[idx].sum())<=x.shape[1] for x in all_fa))
                exact_num(sr,'reject_folds',sum(b[fam,pf,str(v),meth,guard]['reject_all']=='True' for v in range(4)))
                for side,samps in zip(('fpir','tpir'),rates):
                    lo,hi=np.percentile(samps[idx],[2.5,97.5])
                    close(sr,side+'_low',lo);close(sr,side+'_high',hi)
            for key,rec in diffs.items():
                if key[:2]!=(fam,pf):continue
                a1=order.index((key[2],key[3]));a2=order.index((key[2],key[4]))
                for code,flags,dr in zip(('fp','tp'),(fa,tp),rates):
                    x=int(flags[a1].sum())-int(flags[a2].sum())
                    exact_num(rec,'delta_'+code,x)
                    close(rec,'delta_'+code+'ir_pp',x*100/flags.shape[1])
                    lo,hi=np.percentile(dr[a1]-dr[a2],[2.5,97.5])
                    close(rec,'d'+code+'ir_low',lo);close(rec,'d'+code+'ir_high',hi)
    primary=tuple(cfg['primary'])
    tmp=[pool[primary+(guard,)] for guard in ('empirical','cluster95','reserve')]
    emp,cg,candidate=tmp
    def pair(q):return (int(q['folds_met']),int(q['tp']))
    gates=dict(no_reject=all(int(q['reject_folds'])==0 for q in tmp),
        all_met=pair(candidate)[0]==4,pooled_met=100*int(candidate['fp'])<=int(candidate['n_u']),
        additional_vs_empirical=pair(candidate)[0]>pair(emp)[0],
        tp_retention=int(emp['tp'])>0 and int(candidate['tp'])>=math.ceil(Fraction(99*int(emp['tp']),100)),
        beats_cluster=pair(candidate)>pair(cg))
    recorded=c.read(CHECK/'decision.json')
    ok(recorded['gates']==gates and recorded['eligible']==all(gates.values()),'primary predeclared gates')
    ok(not ac.denied and ac.reads==c.INPUTS|{'run_manifest.json','COMPLETED'},'audit scope')
    receipt=dict(status='PASS',end=c.now(),wall_s=round(time.monotonic()-start,3),total_checks=sum(COUNT.values()),
        checks=dict(COUNT),role_hashes=16,inner_B=288,inner_A=96,cluster_prefix_checks=96,prior_input_read=ac.record(),
        numeric_tolerance_pct=1e-10,exact_counts=True,bit_replay=cfg['KEEP_RAW_RESULTS'],
        fit_repeated=False,scope='fixed-rule and direct event replay, independent prefix enumeration and identity-indexed draws, no retrieval or fitting')
    c.write(CHECK/'audit.json',receipt)
    c.log('audit',288,288,'All B event counts, prior seals, inner-only A and interval checks passed.',checks=receipt['total_checks'])
    print('AUDIT',receipt['status'],receipt['total_checks'],receipt['wall_s'])
if __name__=='__main__':
    try:
        with threadpool_limits(limits=1,user_api='blas'):audit()
    except Exception:
        c.write(c.SUP/('audit_error_'+str(time.time_ns())+'.json'),dict(status='HOLD',time=c.now(),stack=traceback.format_exc()))
        raise

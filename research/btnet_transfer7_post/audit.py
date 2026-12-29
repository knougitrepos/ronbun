"""Separate mask replay and count checks. Only current-run private events and outputs."""
import numpy as np
from research.btnet_transfer7.common import (Y,NU,NK,ROUTES,SELECT,METHODS,KEYS,order,read,rows,load,table,log,require)
from research.btnet_transfer7.methods import cuts_valid

def audit(z):
    s=Y/'summary'
    tab=lambda name:rows(s/(name+'.csv'))
    full=tab('all_conditions');route=tab('branches');nd=tab('nondup_same_cut')
    def ident(r):return (r['protocol'],r['family'],r['profile'],int(r['target_pct']),r['method'],r['guard'])
    master={ident(r):r for r in full}
    nested={(*ident(r),r['branch']):r for r in route}
    aux={ident(r):r for r in nd}
    core={ident(r):r for a in ('B','A') for r in tab(a+'_core')}
    cuts={ident(r):r for a in ('B','A') for r in tab(a+'_thresholds')}
    require(core.keys()==cuts.keys()==master.keys()==aux.keys()and len(master)==776 and len(nested)==3104,'independent coverage')
    mapping=load(Y/'private/mapping.npz')
    bu,bk=mapping['bu'],mapping['bk']
    snapshots=read(Y/'rules/frozen.json')
    count=0;comparisons=0;held={}
    def inspect(r,u,k,ranks,eu,ek):
        n=len(u);m=len(k);rf=np.count_nonzero(ranks>=21)
        f=int(u.sum());t=int(k.sum())
        require((f,t,n,m,rf,m-rf-t,int(eu.sum()),int(ek.sum()))==
            tuple(int(r[j])for j in ('fp','tp','n_u','n_k','rank_fail','threshold_fail','tie_u','tie_k_top20')),'tally')
        if r['scope']!='branch':
            require((r['target_met']=='True')==(100*f<=n*int(r['target_pct'])),'target')
        else:require(r['target_met']==r['budget']=='','no subgroup guarantee')
        for k,x,n0 in [('fpir_pct',f,n),('tpir_pct',t,m)]:
            if n0:require(abs(float(r[k])-100*x/n0)<1e-10,'rate')
            else:require(r[k]=='','missing rate')
        if 'u_wilson_lo' in r:
            require(float(r['u_wilson_lo'])-1e-9<=float(r['fpir_pct'])<=float(r['u_wilson_hi'])+1e-9
                and int(r['k_valid'])>0 and 0<=float(r['k_cluster_lo'])<=float(r['k_cluster_hi'])<=100,'CI format')
    for j,key in enumerate(KEYS):
        f,p,t=key.split('_');t=int(t);block=snapshots[key]
        rank=load(Y/'private'/f'rank_{f}_{p}.npz')['rank']
        raw=load(Y/'private'/f'residual_{key}.npz')
        for pr in ('B','A'):
            y=load(Y/'private'/f'{pr}_{key}.npz')
            controls=order(key,pr);au=[];cut=[]
            for i,(m,g) in enumerate(controls):
                ix=(pr,f,p,t,m,g)
                ref=master[ix];q=cuts[ix]
                require(all(ref[k]==v for k,v in core[ix].items()),'core forward')
                sel=(m=='selective' or g=='selective')
                b=METHODS.index('FBCC'if sel else m)
                u=raw['U'][b];k=raw['K'][b]
                if sel:
                    o=block['candidate'];e=o['empirical']
                    cu=np.empty(NU);ck=np.empty(NK)
                    for r in ROUTES:
                        cu[bu==r]=o['offsets'][str(r)];ck[bk==r]=o['offsets'][str(r)]
                    if pr=='A':u=u-(cu-e);k=k-(ck-e)
                if pr=='A':
                    cu=ck=float.fromhex(q['hex'])
                    require(float(q['offset'])==cu and int(q['common'])==int(ref['fp']),'A metadata')
                    au.append(u);cut.append(cu)
                elif not sel:
                    cu=ck=block['guards'][m][g]['offset']
                    require(cu==float.fromhex(q['hex'])==float(q['offset']),'unchanged fixed rule')
                fp=np.logical_not(u<cu);tp=np.logical_and(rank<21,np.logical_not(k<ck))
                eu=np.equal(u,cu);ek=np.equal(k,ck)&(rank<21)
                for a,name in zip([fp,tp,eu,ek],['fp','tp','eq_u','eq_k'],strict=True):
                    require(np.array_equal(np.packbits(a,bitorder='little'),y[name][i]),'bit replay '+name)
                inspect(ref,fp,tp,rank,eu,ek)
                du,dk=mapping['du'],mapping['dk']
                inspect(aux[ix],fp[du],tp[dk],rank[dk],eu[du],ek[dk])
                for r in ROUTES:
                    su,sk=bu==r,bk==r
                    inspect(nested[(*ix,str(r))],fp[su],tp[sk],rank[sk],eu[su],ek[sk])
                count+=1
                if pr=='B' and key=='FT_PQ64_1':held[m,g]=(fp,tp)
            if pr=='A':cuts_valid(au,NU*t//100,int(q['common']),cut)
        if (j+1)%8==0:log('audit',j+1,32,'all bits, branch masks and tied-prefix feasibility')
    paired=tab('paired');branch=tab('paired_branches');direct=tab('compression')
    for r in paired+branch+direct:
        head=(r['protocol'],r['family'],r['profile'],int(r['target_pct']))
        if 'left'in r:
            left=(*head,r['left'],r['left_guard']);right=(*head,r['right'],r['right_guard'])
        else:
            left=ident(r);right=(*head[:2],'Origin',*left[3:])
        def lookup(i):
            return master[i]if r.get('branch','ALL')=='ALL'else nested[(*i,r['branch'])]
        a,b=lookup(left),lookup(right)
        for k,den,point in [('fp','n_u','fpir_pp'),('tp','n_k','tpir_pp')]:
            v0=int(a[k]);v1=int(b[k]);delta=v0-v1
            require(delta==int(r['delta_'+k])==int(r[k+'_added'])-int(r[k+'_removed'])
                and v0==int(r[k+'_left']) and v1==int(r[k+'_right']) and
                abs(100*delta/int(a[den])-float(r[point]))<1e-10,'paired arithmetic')
        require(int(r['tp_retained_from_right'])+int(r['tp_removed'])==int(b['tp']),'retention')
        comparisons+=1
    effects=tab('interactions')
    for r in effects:
        for k in ['fp','tp']:
            def gap(p):
                head=(r['protocol'],r['family'],p,int(r['target_pct']))
                return int(master[(*head,r['left'],r['left_guard'])][k])-int(master[(*head,r['right'],r['right_guard'])][k])
            require(gap(r['profile'])-gap('Origin')==int(r['delta_'+k])==
                int(r['pq_delta_'+k])-int(r['origin_delta_'+k]),'interaction')
    # Validate primary cluster and image draws with independent count constructions.
    from .stats import image_difference
    spec=z['statistics'];n=spec['replicates']
    reps=np.random.default_rng(spec['seedK']).multinomial(3000,np.full(3000,1/3000),n)
    gid=mapping['gid']
    den=reps.astype(float)@np.bincount(gid,minlength=3000)
    checks=0
    for r in paired:
        if (r['protocol'],r['family'],r['profile'],r['target_pct'])!=('B','FT','PQ64','1'):continue
        a=held[r['left'],r['left_guard']];b=held[r['right'],r['right_guard']]
        ds=(reps.astype(float)@(np.bincount(gid[a[1]],minlength=3000)-np.bincount(gid[b[1]],minlength=3000)))*100/den
        kl,kh=np.quantile(ds,[.025,.975])
        require(np.allclose([kl,kh],[float(r['k_id_lo_pp']),float(r['k_id_hi_pp'])],atol=1e-10,rtol=0),'paired cluster bounds')
        fields=['protocol','family','profile','target_pct','left','left_guard','right','right_guard','branch']
        ul,uh,_=image_difference(a[0].astype(np.int8)-b[0].astype(np.int8),n,spec['seedU'],'|'.join(r[x]for x in fields))
        require([ul,uh]==[float(r['u_img_lo_pp']),float(r['u_img_hi_pp'])],'U same-seed replay')
        checks+=1
    require(count==776 and comparisons==2620 and len(effects)==300 and checks==12,'audit coverage')
    out=[]
    for r in direct:
        a=master[ident(r)];b=master[(*ident(r)[:2],'Origin',*ident(r)[3:])]
        dr=int(a['rank_fail'])-int(b['rank_fail']);dt=int(a['threshold_fail'])-int(b['threshold_fail'])
        require(dr+dt==-int(r['delta_tp']),'loss identity')
        out.append(dict(**{k:r[k]for k in ['protocol','family','profile','target_pct','method','guard','delta_fp','delta_tp']},
             delta_rank_fail=dr,delta_threshold_fail=dt,origin_tp=b['tp'],pq_tp=a['tp'],origin_fp=b['fp'],pq_fp=a['fp']))
    return [table(s/'loss_decomposition.csv',out)],dict(conditions=count,decisions=count*(NU+NK),
        comparisons=comparisons,interactions=len(effects),primary_interval_checks=checks,branches=len(nested),
        mapped_nondup=len(aux),matched_maxima=len(KEYS),mismatches=0,raw_source_reopened=False,
        scope='Current-run residual and mask replay. Independent K paired CI count construction, U identical seed replay; no new search or refit.')

"""Check local role aliases only in their own namespace. No original identifiers are imported."""
from .common import (S, BR, ROLES, FAMS, PFS, require, digest, rows, SCORES)
from research.btnet_reserve.preflight import FEATURES, SEARCH, schema
from research.btnet_np.allocation import Queries
import numpy as np

ROSTER={k:v for k,v in FEATURES.items() if k not in ['raw_norm','fiqa_score']}
def exact(a,b,label):
    require(np.array_equal(a,b),label)
def routing(x):
    side=np.exp2(x['log2_res'])
    require(np.isfinite(side).all() and (side>=1).all() and np.allclose(side,side.round(),atol=1e-8,rtol=0),'long side')
    side=side.round()
    b=np.select([side<=7,side<=14,side<=28],[7,14,28],112)
    exact(b,x['branch'],'max+ceil')
    exact(np.select([b<=14,b==28],[0,1],2),x['group'],'NP strata')
def unique_partition(x,role,cfg):
    nids,n=cfg['roles'][role]
    schema(x,ROSTER,n)
    exact(x['index'],np.arange(n),'index')
    require((np.diff(x['source'])>0).all() and 0<=x['source'][0]<=x['source'][-1]<220888,'source order')
    exact(np.unique(x['identity']),np.arange(nids),'role-local identities')
    routing(x)
    ids,f=x['identity'],x['fold']
    require(set(f)==({-1,0,1,2,3} if role in ROLES else {-2}),'fold universe')
    if role in ROLES:
        require(sum(np.unique(ids[f==j]).size for j in range(-1,4))==nids,'identity crossing')
        for label,mask in [('inner',f>=0),('validation',f==-1)]:
            require([np.unique(ids[mask]).size,int(mask.sum())]==cfg['roles'][label+'_'+role],'split size '+role)
def partition_record(role,subset,x,mask):
    ids,n=np.unique(x['identity'][mask],return_counts=True)
    return dict(role=role,subset=subset,ids=len(ids),n=int(mask.sum()),max_images_one_id=int(n.max()),
          **{f'r{b}':int(np.count_nonzero(mask & (x['branch']==b))) for b in BR},
          ordered_source_positions_sha256=digest(x['source'][mask].tobytes()))
def ledger(prior,cfg,phase,pre_artifacts,previous_safety=None):
    roles=['safety'] if phase=='safety' else ['safety','Gd',*ROLES]
    recorded=[]
    fold_rows={(r['role'],int(r['fold'])):r for r in rows(S/'02_folds.csv')}
    selected={}
    used=[]
    for role in roles:
        x=prior.data('private/roster_'+role+'.npz',pre_artifacts)
        unique_partition(x,role,cfg)
        used.append(x['source'])
        f=x['fold']
        if role in ROLES:
            masks=[('inner',f>=0),('validation',f==-1)]
            for fold in range(4):
                old=fold_rows[role,fold]
                keep=f==fold
                require(digest(np.unique(x['identity'][keep]).tobytes())==old['identity_positions_sha256']
                   and digest(x['source'][keep].tobytes())==old['source_sequence_sha256']
                   and int(keep.sum())==int(old['n']),'stage2 membership')
                masks.append((f'inner_{fold}',keep))
        else:masks=[(role,f==-2)]
        recorded.extend(partition_record(role,label,x,mask) for label,mask in masks)
        take=f==(-2 if role in ('safety','Gd') else -1)
        selected[role]={k:a[take] for k,a in x.items()}
    seq=np.concatenate(used)
    require(len(seq)==np.unique(seq).size,'overlap in role source positions')
    if phase=='validation':
        require(recorded[0]==previous_safety and len(seq)==168661,'unchanged safety membership')
        require(np.isin(selected['Kd']['identity'],selected['Gd']['identity']).all(),'gallery mate')
        prev=prior.csv('summary/partition.csv',pre_artifacts)
        expected={(r['role'],r['subset']):r for r in prev}
        require(len(prev)==len(expected)==len(recorded)==14,'partition coverage')
        for rec in recorded:
            require({k:str(v) for k,v in rec.items()}==expected[rec['role'],rec['subset']],'membership pin')
    return selected,recorded,seq
def as_queries(x,y,pf,role):
    n=len(x['index'])
    schema(y,SEARCH,n)
    exact(x['index'],y['index'],'score join')
    require(np.all((y['rank']>=1)&(y['rank']<=3000)) if role=='Kd' else not y['rank'].any(),'rank bounds')
    require((np.abs(y['score'])<=1.00001).all() if pf=='Origin' else (y['score']<=0).all(),'score convention')
    return Queries(x['identity'],x['group'],x['fold'],y['score'].astype(np.float64),y['rank'],
          {k:x[k] for k in ('fiqa_score','log2_res','raw_norm')},x['index'])
def queries(prior,phase,rosters,step):
    roles=ROLES if phase=='validation' else ['safety']
    expected={r:len(rosters[r]['index']) for r in roles}
    require(step['result']['rows']==expected and step['result']['scope']==phase and
        not step['result']['torch_cuda_initialized'],'prior query scope')
    checks=prior.csv(f'checks/{phase}_retrieval.csv',step)
    signatures={}
    for r in checks:
        if r['profile'] not in PFS:continue
        k=(r['family'],r['role'],r['profile'])
        require(k not in signatures and r['scope']==phase and int(r['queries'])==expected[r['role']]
                and int(r['checked'])>0,'score checks')
        signatures[k]=r['digest']
    require(len(signatures)==len(roles)*4,'required scores')
    paired={}
    q={}
    for fam in FAMS:
        for role in roles:
            stem=f'private/{phase}_{fam}_{role}_'
            x=prior.data(stem+'features.npz',step)
            schema(x,FEATURES,expected[role])
            for name,values in rosters[role].items():exact(x[name],values,'roster field '+name)
            require((x['raw_norm']>0).all(),'nonpositive norm')
            exact(x['fiqa_score'],paired.setdefault(role,x['fiqa_score']),'FIQA alignment')
            for pf in PFS:
                rel=stem+pf+'.npz'
                y=prior.data(rel,step)
                require(signatures[fam,role,pf]==prior.used[rel]['sha256'],'retrieval digest')
                q[fam,pf,role]=as_queries(x,y,pf,role)
    require(SCORES[phase].issubset(prior.used),'missing validation file')
    return q

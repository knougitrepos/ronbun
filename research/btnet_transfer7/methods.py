"""Pure numerical functions for locked rule application, no optimizer."""
import numpy as np
from .common import require,METHODS,ROUTES,GUARDS,KEYS,SELECT,order

def routing(px):
    x=np.asarray(px)
    require(x.ndim==1 and x.dtype.kind in 'iu' and np.all(x>0),'physical resolution')
    return np.select([x<=7,x<=14,x<=28],[7,14,28],112).astype(np.int16)

def strata(branch):
    require(branch.ndim==1 and np.isin(branch,ROUTES).all(),'branch')
    return np.select([branch<=14,branch==28],[0,1],2).astype(np.int8)

def trend(shape,features):
    """Same float64 operation order as btnet_np.allocation.residual."""
    n=len(features['fiqa_score'])
    if 'value'in shape:
        require(np.isfinite(shape['value']),'global')
        return float(shape['value'])
    columns=[np.ones(n,dtype=np.float64)]
    for term in shape['terms']:
        x=features[term['feature']]
        require(x.dtype==np.float64 and x.shape==(n,) and np.isfinite(x).all() and term['scale']>0,'covariate')
        z=(x-term['center'])/term['scale']
        if term['kind']=='spline':
            z=np.clip(z,*term['clip_bounds'])
            require(len(term['knots'])==2,'spline')
            columns.extend([z,*[np.maximum(z-k,0.0)for k in term['knots']]])
        else:
            require(term['kind']=='linear','unknown term')
            columns.append(z)
    coef=np.asarray(shape['coef'],dtype=np.float64)
    require(coef.shape==(len(columns),)and shape['scale']>0 and np.isfinite(coef).all(),'coefficient')
    return shape['center']+shape['scale']*(np.column_stack(columns)@coef)

def residual(block,feat,score,branch):
    require(score.ndim==1 and score.shape==branch.shape==feat['fiqa_score'].shape and np.isfinite(score).all(),'score')
    idx=strata(branch)
    score=score.astype(np.float64)
    out={m:score-trend(block['shape'][m],feat) for m in METHODS[:5]}
    out['NP-C']=out['C']-block['shrink']['C']*np.take(block['plan']['C']['shift'],idx)
    for name,col in [('Equal-U','equal'),('NP-full','shift')]:
        out[name]=out['Global-safe']-np.take(block['plan']['Global-safe'][col],idx)
    x=np.stack([out[m]for m in METHODS])
    require(x.dtype==np.float64 and np.isfinite(x).all(),'residuals')
    return x

def route_delta(br,c):
    require(c and c['mode']=='selective'and not c['reject_all']and c['effective'],'invalid selected')
    require(set(c['offsets'])=={str(j)for j in ROUTES} and np.isin(br,ROUTES).all(),'routes')
    z=np.full(br.shape,np.nan,dtype=np.float64)
    for j in ROUTES:z[br==j]=c['offsets'][str(j)]
    require(np.isfinite(z).all()and np.all(z>=c['empirical']),'unsafe offset')
    return z

def common_cut(arr,limit):
    """Jump over indivisible ties to the greatest common attainable count."""
    require(arr.ndim==2 and arr.shape[0]>0 and arr.dtype==np.float64 and np.isfinite(arr).all()
        and 0<=limit<arr.shape[1],'shared budget')
    sorted_u=np.sort(arr,axis=1)
    n=arr.shape[1]
    b=limit
    while True:
        vals=sorted_u[:,n-1-b]
        cuts=np.nextafter(vals,np.float64(np.inf))
        require(np.isfinite(cuts).all(),'nonfinite cut')
        q=min(n-int(np.searchsorted(row,c,side='left')) for row,c in zip(sorted_u,cuts,strict=True))
        if q==b:return b,cuts
        require(0<=q<b,'invalid common count')
        b=q

def eligible(rank):
    require(rank.ndim==1 and rank.dtype.kind in 'iu' and np.all((rank>=1)&(rank<=3000)),'ranks')
    return rank<=20

def event_panel(key,protocol,block,u,k,bu,bk,rank):
    require(key in KEYS and (block.get('candidate') is not None)==(key in SELECT),'selective coverage')
    require(all(arr.shape==(len(METHODS),n) and np.isfinite(arr).all()and arr.dtype==np.float64 for arr,n in
        [(u,len(bu)),(k,len(bk))]) and rank.shape==bk.shape,'input arrays')
    valid=eligible(rank);pairs=order(key,protocol)
    cap=len(bu)*int(key.rsplit('_',1)[1])//100
    out={k:[]for k in ('fp','tp','eq_u','eq_k')};controls=[]
    if key in SELECT:
        c=block['candidate']
        du=route_delta(bu,c);dk=route_delta(bk,c)
    if protocol=='A':
        if key in SELECT:
            j=METHODS.index('FBCC')
            u=np.vstack([u,u[j]-(du-c['empirical'])])
            k=np.vstack([k,k[j]-(dk-c['empirical'])])
        common,cuts=common_cut(u,cap)
    for i,(m,g)in enumerate(pairs):
        if protocol=='B':
            j=METHODS.index(m)
            if g=='selective':
                cu,ck=du,dk
                meta=dict(offset=None,common=None,safety_fp=c['actual'],safety_pass=c['draw_pass'])
            else:
                opt=block['guards'][m][g];cu=ck=opt['offset']
                require(np.isfinite(cu) and cu>=0,'nonfinite guard')
                meta=dict(offset=cu,common=None,safety_fp=opt['fp'],safety_pass=opt['boot_pass'])
        else:
            j=i;cu=ck=cuts[i]
            meta=dict(offset=float(cu),common=common,safety_fp=None,safety_pass=None)
        out['fp'].append(u[j]>=cu)
        out['tp'].append(valid&(k[j]>=ck))
        out['eq_u'].append(u[j]==cu)
        out['eq_k'].append(valid&(k[j]==ck))
        controls.append(meta)
    panel={name:np.stack(data)for name,data in out.items()}
    if protocol=='A':
        require(np.all(panel['fp'].sum(axis=1)==common) and common<=cap,'common realized FP')
    else:
        for q in ('fp','tp'):
            a=panel[q][:2*len(METHODS)]
            require(not np.any(a[1::2]&~a[::2]),'cluster subset')
            if key in SELECT:require(not np.any(panel[q][-1]&~a[pairs.index(('FBCC','empirical'))]),'selective subset')
    return panel,controls

def pack(events):
    return {k:np.packbits(v,axis=1,bitorder='little') for k,v in events.items()}
def unpack(events,nu,nk):
    out={}
    require(set(events)=={'fp','tp','eq_u','eq_k'},'pack keys')
    for k,x in events.items():
        n=nu if k in ('fp','eq_u')else nk
        require(x.dtype==np.uint8 and x.ndim==2 and x.shape[1]==(n+7)//8,'packed type')
        b=np.unpackbits(x,axis=1,bitorder='little')
        require(not b[:,n:].any(),'padding')
        out[k]=b[:,:n].astype(bool)
    return out

def cuts_valid(arr,lim,actual,cut):
    """Proof of maximality by independently marking every feasible prefix from sorted transitions."""
    common=np.ones(lim+1,dtype=bool)
    for series,c in zip(arr,cut,strict=True):
        desc=np.sort(series)[::-1]
        common[1:]&=desc[:lim]!=desc[1:lim+1]
        require(int((series>=c).sum())==actual and c==float(np.nextafter(desc[actual],np.inf)),'threshold reconstruction')
    require(int(np.flatnonzero(common)[-1])==actual,'maximal feasible count')

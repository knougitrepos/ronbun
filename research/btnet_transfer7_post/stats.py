"""Paired, conditional descriptive statistics on locked decisions only."""
import math,hashlib
import numpy as np
from research.btnet_transfer7.common import (Y,FAMS,PFS,LEVELS,ROUTES,KEYS,SELECT,METHODS,GUARDS,NK,NU,require,order,
    read,rows,sha,table,log,digest)
from research.btnet_transfer7.events import decisions,mapping
def cluster_weights(groups,n,reps,seed):
    require(groups.dtype.kind in 'iu' and np.array_equal(np.unique(groups),np.arange(n)),'cluster coverage')
    return np.random.default_rng(seed).multinomial(n,np.full(n,1/n),size=reps).astype(np.float64)
def person_sum(ids,mask,mat,n):
    return np.stack([np.bincount(ids[mask],weights=x[mask].astype(np.float64),minlength=n)for x in mat])
def clustered_draws(ids,mask,mat,w):
    n=w.shape[1]
    den=np.bincount(ids[mask],minlength=n)@w.T
    num=person_sum(ids,mask,mat,n)@w.T
    return np.divide(100*num,den,out=np.full_like(num,np.nan),where=den>0)
def limits(draw):
    good=draw[np.isfinite(draw)]
    if not good.size:return None,None,0
    x,y=np.percentile(good,[2.5,97.5],method='linear')
    return float(x),float(y),int(good.size)
def wilson(num,n):
    if n==0:return None,None
    z=1.959963984540054
    p=num/n;d=1+z*z/n
    mid=(p+z*z/(2*n))/d
    margin=z*math.sqrt(p*(1-p)/n+z*z/(4*n*n))/d
    return (0. if num==0 else 100*max(0.,mid-margin),100. if num==n else 100*min(1.,mid+margin))
def image_difference(delta,reps,seed,key):
    if not len(delta):return None,None,0
    require(delta.dtype.kind=='i' and np.all(np.abs(delta)<=2),'discrete differences')
    counts=np.bincount(delta+2,minlength=5)
    seq=np.frombuffer(hashlib.sha256(key.encode('utf8')).digest()[:16],dtype='<u4').tolist()
    draws=np.random.default_rng([seed,*seq]).multinomial(len(delta),counts/len(delta),size=reps)
    return limits(100*(draws@np.arange(-2,3,dtype=np.float64))/len(delta))

def pairs(key,pr):
    names=order(key,pr)
    spec=[]
    for g in (GUARDS if pr=='B'else ('matched',)):
        for a,b in [('NP-C','C'),('NP-C','FBCC'),('D','C'),('NP-full','Equal-U')]:
            spec.append((names.index((a,g)),names.index((b,g))))
        if key in SELECT:
            ix=names.index(('FBCC','selective')if pr=='B'else ('selective','matched'))
            spec.extend([(ix,names.index(('FBCC',g))),(names.index(('NP-C',g)),ix)])
    return spec
def masks(mp):
    return [('ALL',np.ones(NU,dtype=bool),np.ones(NK,dtype=bool))]+[
        (str(j),mp['bu']==j,mp['bk']==j)for j in ROUTES]
def add_ci(r,draw):
    fp,n=int(r['fp']),int(r['n_u']);lo,hi=wilson(fp,n)
    a,b,c=limits(draw)
    return dict(**r,u_wilson_lo=lo,u_wilson_hi=hi,k_cluster_lo=a,k_cluster_hi=b,k_valid=c)
def summary_difference(tags,du,dk,draw,z):
    name='|'.join(str(v)for v in tags.values())
    u=du.astype(np.int64);k=dk.astype(np.int64)
    require(np.all(du>=-2)and np.all(du<=2)and np.all(dk>=-2)and np.all(dk<=2),'effect codes')
    uf=int(u.sum());kt=int(k.sum())
    lo,hi,n=image_difference(du,z['replicates'],z['seedU'],name)
    kl,kh,nk=limits(draw)
    return dict(**tags,n_u=len(u),n_k=len(k),delta_fp=uf,fpir_pp=100*uf/len(u)if len(u)else None,
        u_img_lo_pp=lo,u_img_hi_pp=hi,u_valid=n,delta_tp=kt,tpir_pp=100*kt/len(k)if len(k)else None,
        k_id_lo_pp=kl,k_id_hi_pp=kh,k_valid=nk)
def contrast(tags,a,b,um,km,z):
    du=(a[0]-b[0])[um];dk=(a[1]-b[1])[km]
    d=summary_difference(tags,du,dk,a[2]-b[2],z)
    fu=int(a[0][um].sum());fr=int(b[0][um].sum());tu=int(a[1][km].sum());tr=int(b[1][km].sum())
    d.update(fp_left=fu,fp_right=fr,fp_added=int((du==1).sum()),fp_removed=int((du==-1).sum()),
        tp_left=tu,tp_right=tr,tp_added=int((dk==1).sum()),tp_removed=int((dk==-1).sum()),
        tp_retained_from_right=int(np.count_nonzero(a[1][km]&b[1][km])),
        count_ratio_pct=100*tu/tr if tr else None)
    return d
def panel_rows(z):
    spec=z['statistics'];mp=mapping();ms=masks(mp);cid=mp['gid']
    w=cluster_weights(cid,3000,spec['replicates'],spec['seedK'])
    allrows=rows(Y/'summary/counts.csv')
    by=rows(Y/'summary/branches_count.csv')
    idx={(r['protocol'],r['family'],r['profile'],int(r['target_pct']),r['method'],r['guard'],r['branch']):r for r in allrows+by}
    require(len(idx)==len(allrows)+len(by)==3880,'unique cells')
    absolute=[];branches=[];paired=[];pbranch=[];direct=[];did=[]
    counter=0
    for f in FAMS:
        for t in LEVELS:
            for pr in ('B','A'):
                baselines={}
                for p in PFS:
                    key=f'{f}_{p}_{t}'
                    events=decisions(key,pr);names=order(key,pr);cmp=pairs(key,pr)
                    fu=events['fp'].astype(np.int8);tk=events['tp'].astype(np.int8)
                    for branch,um,km in ms:
                        draws=clustered_draws(cid,km,tk,w)
                        here={}
                        for i,(m,g) in enumerate(names):
                            r=idx[pr,f,p,t,m,g,branch]
                            rec=add_ci(r,draws[i])
                            target=absolute if branch=='ALL'else branches
                            target.append(rec)
                            here[i]=fu[i],tk[i],draws[i]
                            if branch!='ALL':continue
                            if p=='Origin':
                                baselines[m,g]=here[i]
                            else:
                                tags=dict(protocol=pr,family=f,profile=p,reference_profile='Origin',target_pct=t,method=m,guard=g)
                                direct.append(contrast(tags,here[i],baselines[m,g],um,km,spec))
                        for i,j in cmp:
                            m,g=names[i];b,h=names[j]
                            tags=dict(protocol=pr,family=f,profile=p,target_pct=t,left=m,left_guard=g,right=b,right_guard=h,branch=branch)
                            a=here[i];r=here[j]
                            dest=paired if branch=='ALL'else pbranch
                            dest.append(contrast(tags,a,r,um,km,spec))
                            if p!='Origin' and branch=='ALL':
                                oa=baselines[m,g];ob=baselines[b,h]
                                deltas=[(a[k]-r[k])-(oa[k]-ob[k])for k in range(3)]
                                row=summary_difference(dict(**tags,reference_profile='Origin'),*deltas,spec)
                                row.update(pq_delta_fp=int(a[0].sum()-r[0].sum()),origin_delta_fp=int(oa[0].sum()-ob[0].sum()),
                                   pq_delta_tp=int(a[1].sum()-r[1].sum()),origin_delta_tp=int(oa[1].sum()-ob[1].sum()),
                                   common_fp_pq=int(a[0].sum())if pr=='A'else None,common_fp_origin=int(oa[0].sum())if pr=='A'else None)
                                did.append(row)
                    counter+=1
            log('inference_stats',counter,64,f+' '+str(t)+'% conditional intervals')
    require([len(v) for v in (absolute,branches,paired,pbranch,direct,did)]==[776,3104,408,1632,580,300],'statistics coverage')
    return absolute,branches,paired,pbranch,direct,did

def inference_stats(z):
    absolute,branches,paired,pbranch,direct,did=panel_rows(z)
    paths=[]
    for f,records in [('all_conditions',absolute),('branches',branches),('paired',paired),
                        ('paired_branches',pbranch),('compression',direct),('interactions',did)]:
        paths.append(table(Y/'summary'/(f+'.csv'),records))
    return paths,dict(full=len(absolute),branch=len(branches),paired=len(paired),paired_branches=len(pbranch),change=len(direct),
       interaction=len(did),statistics=z['statistics'],official_U_ID_inference=False,fit_variability=False)

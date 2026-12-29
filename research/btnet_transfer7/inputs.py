"""Resolve only original scalars in role order, using archived key conventions."""
import math,csv,json
import numpy as np
from .common import (U,Y,N,G,G2,G4,D,W,EMB,Q,FAMS,PFS,LEVELS,KEYS,SELECT,METHODS,ROUTES,
    NU,NK,require,external,read,rows,write,info,sha,digest,save,log,locked_inputs,table)
from .methods import routing,eligible,residual,trend
from .lineage import coverage

def fixed_copy(src):
    sel,guard,w=[read(external(p,src))for p in (N/'rules/selected.json',N/'rules/frozen.json',W/'rules/frozen.json')]
    coverage(sel,guard,w)
    out={}
    for key in KEYS:
        regs={m:{g:guard[key][m][g]for g in ('empirical','cluster95')}for m in METHODS}
        item=dict(base=sel[key],guards=regs,candidate=None)
        if key in SELECT:item['candidate']=w['blocks'][key]['candidate']
        out[key]=item
    return out

def validate_join(role,pos,mapping,labels,ids):
    require(np.array_equal(pos,np.arange(len(pos))),'source order '+role)
    if role=='U':
        require((labels==-1).all() and ids is None,'opaque U')
        return
    require(np.array_equal(np.unique(labels),np.arange(3000)) and len(ids)==3000 and
        set(ids.values())==set(range(3000)),'mated IDs '+role)
    if role=='K':require(mapping==ids,'G to K gallery indices')

def ledger(src):
    ref={r['role']:r for r in rows(external(G2/'summary/branch_counts.csv',src))if r['phase']=='after'}
    data={};keys={};gallery=None;stats={}
    for role,n in [('G',60294),('K',NK),('U',NU)]:
        pos=[];px=[];branch=[];labels=[];mask=[];ids={}if role!='U'else None
        with external(G2/'official'/(role+'.csv'),src).open(encoding='utf-8-sig',newline='')as f:
            for i,r in enumerate(csv.DictReader(f)):
                require(r['role']==r['source_role']==role and r['repeated_in_full_source']in ('0','1'),'role/duplicate flag')
                pos.append(int(r['source_position']))
                px.append(max(int(r['width']),int(r['height'])))
                branch.append(int(r['branch']));labels.append(int(r['gallery_index']))
                mask.append(r['repeated_in_full_source']=='0')
                if role!='U':
                    require(r['source_id'] and ids.setdefault(r['source_id'],labels[-1])==labels[-1],'K membership')
                if role!='G':
                    join=r['uid'],r['relative_path'],r['sha256']
                    require(join not in keys,'duplicate quality key')
                    keys[join]=(role,i)
        require(len(pos)==n,'role size')
        labs=np.asarray(labels,dtype=np.int32)
        validate_join(role,np.asarray(pos),gallery,labs,ids)
        if role=='G':gallery=ids
        size=np.asarray(px);br=routing(size)
        require(np.array_equal(br,branch),'long side branch '+role)
        stat={str(j):int((br==j).sum())for j in ROUTES}
        require(all(stat[str(j)]==int(ref[role][str(j)])for j in ROUTES),'branch totals')
        flag=np.asarray(mask,dtype=bool)
        if role!='G':require(int(flag.sum())=={'K':60295,'U':121518}[role],'frozen duplicate mask')
        data[role]=dict(branch=br,nodup=flag,px=size)
        if role=='K':data[role]['cluster']=labs
        stats[role]=dict(n=n,branches=stat,external_ids=3000 if ids is not None else None,
             nonduplicate=int(flag.sum()),order=True)
    return data,keys,stats

def quality_join(src,keys):
    q=np.load(external(Q/'quality.npy',src),allow_pickle=False)
    require(q.shape==(463341,) and np.isfinite(q).all(),'quality shape')
    scores={'K':np.full(NK,np.nan),'U':np.full(NU,np.nan)}
    count=0;used=set()
    with external(Q/'population.csv',src).open(encoding='utf-8-sig',newline='') as f, external(Q/'image_hashes.jsonl',src).open(encoding='utf8')as hs:
        for i,(p,row)in enumerate(zip(csv.DictReader(f),hs,strict=True)):
            t=json.loads(row)
            require(t['image_id']==p['image_id'],'quality source ordering')
            token=(t['image_id'],p['image_path'],t['sha256'])
            if token in keys:
                role,idx=keys[token]
                require(token not in used,'duplicate cached quality match')
                used.add(token);scores[role][idx]=q[i]
            count+=1
    require(count==len(q)and len(used)==len(keys)==NU+NK and all(np.isfinite(x).all()for x in scores.values()),'quality coverage')
    return scores

def cached(src,fam,meta,quality):
    out={}
    for role in ('G','U','K'):
        def field(s):return np.load(external(EMB[fam]/f'{role}_{s}.npy',src),allow_pickle=False)
        br=meta[role]['branch'];px=meta[role]['px']
        require(np.array_equal(field('branch'),br),'embedding row order')
        if role=='G':
            require(np.array_equal(field('branch_order'),np.argsort(-br,kind='stable')),'gallery ordering')
            continue
        norm=field('raw_norm')
        require(norm.dtype==np.float32 and norm.shape==br.shape and np.isfinite(norm).all() and np.all(norm>0),'raw norm')
        out[role]=dict(fiqa_score=quality[role],raw_norm=norm.astype(np.float64),log2_res=np.log2(px))
    return out

def prior_alignment(src,fam,feats,meta):
    """Check an independent existing ordering witness, never use its 744 fit rules for transfer."""
    old=read(external(D/'frozen_rules'/f'{fam}_nested_160_rules.json',src))
    require(old['sealed_before_test_eval'] and not old['threshold_fit_on_test'] and not old['formal_fpir_guarantee'],'historical boundary')
    q=D/'raw'/f'{fam}_predicted_thresholds_160.npz'
    hist=read(external(D/'run_manifest.json',src))
    require(sha(q)==hist['outputs']['raw_files'][q.name],'old thresholds')
    diff=0.;count=0
    with np.load(q,allow_pickle=False)as cache:
        require(len(cache.files)==320,'legacy shape')
        for r in ('K','U'):
            x={**feats[r],'log2_res':np.array([math.log2(int(i))for i in meta[r]['px']])}
            for p in PFS:
                for level in LEVELS:
                    for method,z in old['rules'][p][str(level)].items():
                        require((z['model'],z['profile'],z['target_pct'],z['method'],z['fit_non_mated_count'])==
                            (fam,p,level,method,33754),'separate historical cohort')
                        if method=='Global-safe':v=np.full(len(x['fiqa_score']),z['safety_offset'])
                        else:
                            obj=dict(terms=z['terms'],coef=z['coefficients'],center=z['score_center'],scale=z['score_scale'])
                            v=trend(obj,x)+z['safety_offset']
                        name=method.replace('+','_plus_').replace('-','_')
                        y=cache[f'{p}_fpir{level}_{name}_{r.lower()}_tau']
                        require(v.shape==y.shape and np.isfinite(y).all(),'cache schema')
                        diff=max(diff,float(np.max(np.abs(v-y))))
                        count+=1
    require(count==320 and diff<=2e-12,'legacy covariate alignment')
    return dict(family=fam,vectors=count,max_abs=diff,tolerance=2e-12,historical_thresholds_applied_to_scores=False,
                legacy_fit=33754,new_rule_fit=21533)

def scores(src,f,p):
    def take(role,n,dtype):
        x=np.load(external(G/'raw'/f/f'test_{p}_{role}.npy',src),allow_pickle=False)
        require(x.shape==(n,) and x.dtype==dtype and np.isfinite(x).all(),'score schema')
        return x
    rank=take('k_ranks',NK,np.int64)
    eligible(rank)
    return dict(U=take('u_max',NU,np.float32),K=take('k_scores',NK,np.float32)),rank.astype(np.int16)

def inputs(z):
    src=locked_inputs()
    blocks=read(Y/'rules/frozen.json')
    require(blocks==fixed_copy(src),'exact rule copy before access')
    meta,idx,tally=ledger(src)
    log('inputs',1,11,'four branches and exact G-K alignment, all roles')
    q=quality_join(src,idx)
    del idx
    log('inputs',2,11,'182159 pre-existing query quality triples resolved')
    s4=read(external(G4/'g4_crossval_summary.json',src))
    paths=[]
    witness=[];summary=[]
    # Only ordinal K gallery clusters are retained, no labels for U or names/paths for any role.
    k,u=meta['K'],meta['U']
    paths.append(save(Y/'private/mapping.npz',bk=k['branch'],bu=u['branch'],gid=k['cluster'],dk=k['nodup'],du=u['nodup']))
    for f in FAMS:
        features=cached(src,f,meta,q)
        witness.append(prior_alignment(src,f,features,meta))
        for p in PFS:
            raw,rank=scores(src,f,p)
            paths.append(save(Y/'private'/f'rank_{f}_{p}.npz',rank=rank))
            top=int(eligible(rank).sum())
            if p=='Origin':require(top==s4[f]['A1b']['top20_count'],'prior origin count')
            for level in LEVELS:
                key=f'{f}_{p}_{level}';b=blocks[key]['base']
                data={r:residual(b,features[r],raw[r],meta[r]['branch'])for r in ('U','K')}
                paths.append(save(Y/'private'/f'residual_{key}.npz',**data))
                summary.append(dict(key=key,n_u=NU,n_k=NK,rank_eligible=top,base=digest(b),candidate=key in SELECT,
                    guards=digest(blocks[key]['guards']),score='cosine'if p=='Origin'else'negative_squared_l2_adc'))
            log('inputs',2+len(summary)//4,11,f+' '+p+' residuals sealed per target')
    paths.append(table(Y/'summary/inputs.csv',summary))
    paths.append(table(Y/'summary/legacy_alignment.csv',witness))
    paths.append(table(Y/'summary/A0_historical_only.csv',[
      dict(family=f,target_pct=t,**s4[f]['A0']['ops'][str(t)],auc_pct=s4[f]['A0']['auc_pct'],
        protocol='G4 historical A0, grid, not retested')for f in FAMS for t in (30,*LEVELS)]))
    stamp=Y/'checks/population.json'
    write(stamp,dict(tally=tally,used_prior_quality=NU+NK,features_reextracted=False,
          alignment=witness,U_clusters=False,score_order='source_position',source=sha(U/'02_lineage.json')))
    paths.append(stamp);log('inputs',11,11,'all input and historical checks passed')
    return paths,dict(alignment=witness,blocks=len(blocks),population=tally,real_images=0,training=False)

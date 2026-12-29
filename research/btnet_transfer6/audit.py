"""A second calculation of counts, decisions, historical bits and percentile endpoints from locked outputs only."""
from . import common as x
from .common import (f3,f5,V,Y,rows,sha,read,listing,table,require,PRE,A,B,PAIRS,ROUTES,METHODS,log)
from . import summaries as st
from research.btnet_np.allocation import key
from research.btnet_frozen_dev.audit import unpack as hist_unpack
import time,numpy as np

def eq(got,want):
    if want is None:require(got in ('',None),'absent denominator')
    else:require(np.isfinite(float(got)) and abs(float(got)-want)<=1.e-10,f'value {got} against {want}')
def frac(u,k):return 100*u/k if k else None
def history(z,rec):
    require(sha(V/'run_manifest.json')==(V/'COMPLETED').read_text('ascii').strip()==z['stage3_pin'],'history')
    origin=read(V/'run_manifest.json')
    require(origin['status']=='completed' and origin['run_id']==V.name and origin['one_pass'] and origin['keep_raw_results'],'old status')
    pin=sha(V/'checks/evaluation.json')
    ev=read(V/'checks/evaluation.json')
    require(pin==(V/'EVALUATED').read_text('ascii').strip()==origin['files']['checks/evaluation.json']['sha256']
        and ev['status']=='PASS' and ev['visit_count']==1 and rec['NP_files']==ev['inputs'],'identical NP sources')
    for nm in ['conditions','branches','partition']:
        p='summary/'+nm+'.csv'
        require(x.info(V/p)==origin['files'][p]==ev['artifacts'][p],'prior table '+p)
    require(rows(Y/'summary/partition.csv')==rows(V/'summary/partition.csv'),'same partition')
    bits='private/events.npz'
    require(origin['files'][bits]==ev['artifacts'][bits],'historical events pin')
    data=f3.npread(f5.blob(V,bits,ev['artifacts']))
    hist={name:hist_unpack(data,name,12221 if name in ('u','ut') else 20563) for name in ('u','k','ut','kt','eligible')}
    cond=rows(V/'summary/conditions.csv')
    panel=rows(V/'summary/branches.csv')
    require(len(cond)==48 and len(panel)==192,'stage 3 dimensions')
    return data,hist,cond,panel,pin
def bitset(p,name,n,m):
    b=p[name]
    require(b.shape==(m,(n+7)//8)and b.dtype==np.uint8,'bit lengths')
    # Arithmetic byte expansion independent of the writer and normal decoder.
    out=((b[:,:,None]>>np.arange(8,dtype=np.uint8))&1).astype(bool).reshape(m,-1)
    require(not out[:,n:].any(),'padding')
    return out[:,:n]
def check_offset(block,dev,safe):
    legs=block['directions']
    supp=[];hi=[]
    nr=int(len(safe['branch']))
    require(nr==10929 and len(set(safe['cluster']))==320,'safety denominator')
    obs=[]
    for i in (0,1):
        off=float(legs[i]['offset'])
        source,dest=dev[f'l{i}_source'],dev[f'l{i}_destination']
        require(max(0.,np.nextafter(np.sort(source)[-(len(source)//100+1)],np.inf))==off,'in-sample centre')
        hits=dest>=off
        require(np.array_equal(hits,dev[f'l{i}_accepted']),'OOF events')
        obs.append((dev[f'l{i}_route'],dev[f'l{i}_cluster'],hits))
    require(sum(len(r[0])for r in obs)==21533,'cross directions')
    F=sum(int(v.sum())for _,_,v in obs)
    for b in ROUTES:
        route=int(b)
        enough=True
        for br,ix in [(q[0],q[1]) for q in obs]+[(safe['branch'],safe['cluster'])]:
            part=(br==route)
            enough=bool(enough and part.sum()>=100 and len(np.unique(ix[part]))>=20)
        n=sum(int((br==route).sum())for br,_,_ in obs)
        fp=sum(int(v[br==route].sum()) for br,_,v in obs)
        if not enough:supp.append(b)
        elif 100*fp>n and 21533*fp>F*n:hi.append(b)
    return hi,supp
def controls(block,safe,dev,past):
    hi,low=check_offset(dev,past,safe)
    sel=block['candidate']
    require(hi==block['risk']['high'] and low==block['risk']['unsupported'],'risk')
    require(not sel['reject_all'],'sufficient support in current full data')
    accepted=bitset(safe,'accepted',10929,13)
    for i,(name,g)in enumerate(B):
        y=safe['residual'][METHODS.index(name)]
        if g=='selective':
            offset=[sel['offsets'][str(int(q))]for q in safe['branch']]
            actual=sel['actual']
        else:
            offset=block['guards'][name][g]['offset'];actual=block['guards'][name][g]['fp']
        require(np.array_equal(y>=offset,accepted[i]) and int(accepted[i].sum())==actual,'safety projection')
    sample=np.random.default_rng(26122601).integers(0,320,(2000,320))
    n=np.bincount(safe['cluster'],minlength=320)[sample].sum(1)
    hit=np.bincount(safe['cluster'][accepted[-1]],minlength=320)[sample].sum(1)
    require(int((100*hit<=n).sum())==sel['draw_pass']>=1900 and sel['actual']<=sel['bound'],'safety count')

def oracle(block,dat,tag,order,core,events):
    masks={}
    for k,n in [('fp',12221),('tp',20563),('ut',12221),('kt',20563)]:
        masks[k]=bitset(events,k,n,len(order))
    rank=dat['rank'];ok=(rank>0)&(rank<=20)
    opt=block['candidate']
    values={}
    for which,b in [('u','u_branch'),('k','k_branch')]:
        vals=dat['res_'+which]
        out=[]
        for m,g in order:
            if g=='selective' or m=='selective':
                off=np.array([opt['offsets'][str(int(i))]for i in dat[b]])
                r=vals[METHODS.index('FBCC')]
                out.append(r-(off-opt['empirical']) if tag=='A' else r)
            else:out.append(vals[METHODS.index(m)])
        values[which]=(out,off)
    if tag=='A':
        ordinal=[np.sort(q)[::-1]for q in values['u'][0]]
        chosen=next(b for b in range(122,-1,-1)if all(b==0 or s[b-1]>s[b]for s in ordinal))
    for i,(m,g)in enumerate(order):
        r=core[i]
        if tag=='A':
            cut=float(np.nextafter(ordinal[i][chosen],np.inf))
            require(float(r['cut'])==cut and int(r['common_fp'])==chosen,'A maximal common')
        for which,tie,ev in [('u','ut','fp'),('k','kt','tp')]:
            v=values[which][0][i]
            off=cut if tag=='A' else values[which][1]if g=='selective' else block['guards'][m][g]['offset']
            select=ok if which=='k' else True
            require(np.array_equal((v>=off)&select,masks[ev][i]) and np.array_equal((v==off)&select,masks[tie][i]),'residual predicate')
            require(int(r[ev])==int(masks[ev][i].sum()),'raw events')
    return masks
def old_bits(j,dat,events,past,hist,cur,old,branches,split):
    for k in ('u_id','k_id','u_branch','k_branch'):require(np.array_equal(dat[k],past[k]),'fixed IDs or branch')
    for i,(m,g)in enumerate(B[:-1]):
        idx=j*12+i
        for k,field in [('u','fp'),('k','tp'),('ut','ut'),('kt','kt')]:
            require(np.array_equal(events[field][i],hist[k][idx]),'historical decisions '+k)
        require(np.array_equal(dat['rank']<=20,hist['eligible'][idx]),'historical ranks')
        a=cur[i];b=old[idx]
        for k in ['family','profile','guard','method','fp','tp','rank_fail','threshold_fail','n_k','n_u','safety_fp']:
            require(a[k]==b[k],'historical field '+k)
        require(a['rule_sha']==b['rule_sha256'] and a['ties_u']==b['tie_u'] and a['ties_k_top20']==b['tie_k_top20'],'ties or guard')
        for k in ('fpir','tpir'):
            for dest,src in [('low','lo'),('high','hi'),('pct','pct')]:eq(a[k+'_'+dest],float(b[k+'_'+src]))
        for branch_id in range(4):
            r=branches[branch_id*len(B)+i]
            o=split[idx*4+branch_id]
            require(all(r[k]==o[k] for k in ('branch','fp','tp','rank_fail','threshold_fail','n_u','n_k')),'branch comparator')
def endpoint(x,r,base,paired=False):
    v=x[np.isfinite(x)]
    a,b=np.percentile(v,[2.5,97.5]) if v.size else (None,None)
    require(int(r[base+'_valid_draws'])==len(v),'available draws')
    eq(r[base+('ir_lo_pp'if paired else 'ir_low')],a)
    eq(r[base+('ir_hi_pp'if paired else 'ir_high')],b)
def check_intervals(dat,ev,ss,draws):
    # Direct ID row-index selection avoids the weight-matrix code in summaries.
    n=len(ev['fp'])
    for k,name,cl in [('u','fp',248),('k','tp',1000)]:
        ids=dat[k+'_id'];br=dat[k+'_branch'];rep=draws[k]
        require(np.array_equal(np.unique(ids),np.arange(cl)),'cluster coverage')
        for step,b in enumerate((0,*ROUTES)):
            ind=(br==b) if b else np.ones(len(ids),bool)
            values=ss['branches'][(step-1)*n:step*n]if b else ss['overall']
            comps=ss['paired_branches'][(step-1)*(n-1):step*(n-1)]if b else ss['paired']
            require(len(values)==n and len(comps)==n-1,'matrix')
            yy=ev[name][:,ind]
            bins=ids[ind]
            sizes=np.bincount(bins,minlength=cl)
            den=sizes[rep].sum(axis=1)
            sims=[]
            for i,row in enumerate(values):
                hits=int(yy[i].sum())
                require(int(row[name])==hits and int(row['n_'+k])==int(ind.sum()) and int(row['ids_'+k])==int((sizes>0).sum()),'counts')
                if b:require(int(row['branch'])==b,'branch order')
                eq(row[name+'ir_pct'],frac(hits,len(bins)))
                if k=='k':
                    rf=int((dat['rank'][ind]>20).sum())
                    require(int(row['rank_fail'])==rf and int(row['threshold_fail'])==int(ind.sum())-hits-rf,'loss split')
                cnt=np.bincount(bins[yy[i]],minlength=cl)
                require(int(row[name+'_ids'])==int((cnt>0).sum()) and int(row[name+'_max_per_id'])==cnt.max(),'concentration')
                sim=np.divide(100.*cnt[rep].sum(axis=1),den,out=np.full(len(den),np.nan),where=den>0)
                endpoint(sim,row,name)
                sims.append(sim)
            for i,row in enumerate(comps):
                add=int((yy[-1]>yy[i]).sum());rm=int((yy[-1]<yy[i]).sum())
                require(row['reference']==values[i]['method'] and row['guard']==values[i]['guard'] and
                      [int(row[name+'_'+v])for v in ('added','removed','delta','new','ref')]==
                      [add,rm,add-rm,int(yy[-1].sum()),int(yy[i].sum())],'paired membership')
                eq(row[name+'ir_pp'],frac(add-rm,len(bins)))
                if k=='k':eq(row['tp_ratio_pct'],frac(int(yy[-1].sum()),int(yy[i].sum())))
                endpoint(sims[-1]-sims[i],row,name,True)
def gate_replay(main,actual):
    v=[r for r in main if r['method']=='FBCC']
    e,c,s=v
    keep=(99*int(e['tp'])+99)//100
    r=[True,int(s['fp'])<=122,all(x['reject_all']=='False' and int(x['tp'])>0 and x['finite_rule']=='True' for x in v),
        s['effective']=='True',int(e['fp'])>=123,int(s['tp'])>=keep and int(e['tp'])>0,int(s['tp'])>=int(c['tp'])+1]
    require(list(actual['criteria'].values())==r and keep==actual['minimum_tp'] and
       actual['result']==('TRANSFER_SUPPORTED'if all(r)else 'NOT_ADOPTED') and not actual['diagnostic_used'],'adoption gate')
def audit(z,env,io,seal,then):
    pack,B0,bpin,A0,apin=st.two_locks(z,seal)
    sums,spin=x.load_receipt('summary','SUMMARIZED','07_summary.json',seal)
    require(sums['B_pin']==bpin and sums['A_pin']==apin,'summary inputs')
    p,hist,conditions,baseline,pin=history(z,B0)
    tables={k:rows(Y/'summary'/(k+'.csv'))for k in sums['matrix']}
    draws={k:np.random.default_rng(seed).integers(0,count,(2000,count))for k,count,seed in [('u',248,26122603),('k',1000,26122602)]}
    progress=[]
    for j,(f,pf)in enumerate(PAIRS):
        tag=key(f,pf,1);block=pack['blocks'][tag]
        dat=st.read_B(f,pf,B0)
        safe=f3.read_np(Y/'private'/('safety_'+tag+'.npz'))
        dev=f3.read_np(Y/'private'/('inner_'+tag+'.npz'))
        item=read(Y/'rules/inner.json')['blocks'][tag]
        controls(block,safe,item,dev)
        for tag0,order,input0 in [('B',B,dat),('A',A,st.f5blob('private/A_'+tag+'.npz',A0))]:
            ss={name:[r for r in tables[tag0+'_'+name] if r['family']==f and r['profile']==pf]
                    for name in ('overall','branches','paired','paired_branches')}
            ev=oracle(block,dat,tag0,order,ss['overall'],input0)
            if tag0=='B':
                old_bits(j,dat,ev,p,hist,ss['overall'],conditions,ss['branches'],baseline)
                if j==0:gate_replay(ss['overall'],B0['decision'])
            check_intervals(dat,ev,ss,draws)
        progress.append(dict(family=f,profile=pf,B=13,A=7,branches=80,historical=12,held_reopens=0,passed=True))
        log('audit',j+1,4,tag+' previous bit equality, direct ID intervals and outcome sums checked',elapsed_s=round(time.monotonic()-then,3))
    path=Y/'summary/verification.csv';table(path,progress)
    t=x.receipt('audit',dict(files=listing([path]),code=seal,preseal=PRE,env=env,at_summary=spin,B_pin=bpin,A_pin=apin,
      historical_control_receipt=pin,historical_masks=48,controls_branches=192,all_decision_events=80*(12221+20563),
      conditional_interval_pairs=2*(80+72)*5,discrepancies=0,visits=1,access=io.record(),main=B0['decision'],
      scope='Independent aggregation and raw residual/bit replay. No recalculation of search, basis, or second visit to original held data.',
      elapsed_s=time.monotonic()-then),'AUDITED','07_audit.json')
    print('AUDIT PASS',t)

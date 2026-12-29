"""Only synthetic scores, IDs, labels and test receipts, no real retrieval data."""
import itertools,math
import numpy as np
import pytest
from research.btnet_selective import common as d,rule as r,panels as pn,run,audit
from research.btnet_np import allocation as a,guard as g
from research.btnet_reserve import methods as m
from research.btnet_reserve import analysis as old

def test_locked_design():
    z=d.config()
    assert z['risk'].startswith('strict') and z['hypotheses']==1 and z['replicates']==2000
    assert len(d.A)==7 and len(d.B)==13
    assert z['adoption']['retain_tp_empirical']==[99,100]
    for s in z['splits']:m.split_check(s)

@pytest.mark.parametrize('stage',['preflight','freeze','validate','audit'])
def test_excluded_inputs(stage):
    io=d.IO(stage)
    for name in ('summary/partition.csv','private/roster_fit.npz','private/validation_FT_fit_features.npz',
                 'private/safety_FT_safety_PQ64.npz','summary/B_conditions.csv','rules/frozen.json'):
        assert not io.ok(d.N/name)
    assert not io.ok(d.N/'../official/records.csv') and not io.ok(d.H/'raw.jpg')
    assert not io.ok(d.R/'rules/FT_PQ64_v0.json',True)
    assert io.ok(d.Y/'summary/table.csv',True)
    assert io.ok(d.N/'private/inner_FT_Kd_PQ64.npz')==(stage in ('validate','audit'))
    assert io.ok(d.N/'private/inner_Parent_fit_features.npz')==(stage!='preflight')
    assert io.ok(d.R/'summary/B_folds.csv')==(stage in ('validate','audit'))
    assert io.ok(d.R/'private/FT_Origin_v2.npz')==(stage=='validate')
    with pytest.raises(PermissionError):io.hook('socket.connect',())
    with pytest.raises(PermissionError):io.hook('subprocess.Popen',())

def test_exclusive(tmp_path):
    p=tmp_path/'f.json'
    d.write(p,dict(v=1))
    with pytest.raises(FileExistsError):d.write(p,dict(v=2))
    assert d.read(p)['v']==1
def counted(fp=(0,10,0,1),n=400):
    return {b:dict(fp=x,n=n if b!=7 else 0,ids=45 if b!=7 else 0)
            for x,b in zip(fp,d.ROUTES)}
def classify(a1,a2,tmp=None):
    return r.risk_mask([a1,a2],tmp if tmp else counted(),dict(images=100,ids=20))
def test_risk_not_hardcoded():
    assert classify(counted(),counted())['high']==[14]
    assert classify(counted((0,0,35,2)),counted())['high']==[28]
    assert classify(counted((0,1,1,30)),counted((0,1,1,16)))['high']==[112]
    assert classify(counted((0,4,4,4)),counted((0,4,4,4)))['high']==[]
    assert classify(counted((0,7,7,7)),counted((0,7,7,7)))['high']==[]
    assert classify(counted((0,10,10,0)),counted((0,10,10,0)))['high']==[14,28]
    assert classify(counted((0,5,35,0)),counted((0,5,35,0)))['high']==[28]

@pytest.mark.parametrize('leg',[0,1,2])
@pytest.mark.parametrize('field,low',[('n',99),('ids',19)])
def test_minimum_each(leg,field,low):
    z=[counted()for _ in range(3)]
    z[leg][14][field]=low
    risk=classify(*z)
    assert 14 in risk['unsupported'] and 14 not in risk['high']
    z[leg][14][field]=low+1
    assert 14 in classify(*z)['high']

def toyboot(n):
    return np.arange(n),np.ones((100,n),np.int32),np.full(100,n,np.int32)
def setup():
    b=np.full(1000,112);b[:6]=14;b[6:10]=28;b[10:20]=7
    z=np.full(1000,-.2)
    z[:10]=[.1,.3,.5,.7,.9,1.1,.15,.2,.25,.45]
    risk=dict(high=[14],regular=[28,112],unsupported=[7])
    return z,b,risk,toyboot(len(b))
def test_smallest_possible_including_ties():
    z,b,risk,boot=setup()
    y=r.search(z,b,risk,0,.44,boot)
    assert y['bound']==5 and y['actual']==5
    assert y['offsets']['14']==np.nextafter(.9,np.inf)
    assert y['offsets']['28']==0 and y['offsets']['7']==.44
    assert y['effective']
    z[5]=.9
    t=r.search(z,b,risk,0,.44,boot)
    assert t['actual']==4 and t['high_underfill']==1
    assert not (z[b==14]>=t['offsets']['14']).any()
def test_fixed_outside_fallback():
    z,b,risk,boot=setup()
    y=r.search(z,b,risk,0,.95,boot)
    assert y['mode']=='fallback_fixed_count' and set(y['offsets'].values())=={.95}
    risk.update(high=[],regular=[14,28,112])
    y=r.search(z,b,risk,.1,1.,boot)
    assert y['mode']=='fallback_empty_H'
def test_cluster_sampling_fallback():
    z,b,risk,boot=setup()
    # Repeated draws of a low-risk identity break the cluster condition although the count fits.
    i,w,n=boot
    w[:10,6]=20;w[:10,20:39]=0
    assert (w.sum(axis=1)==1000).all()
    y=r.search(z,b,risk,0,.44,boot)
    assert y['mode']=='fallback_fixed_draws'
    w[:]=1;w[:5,6]=20;w[:5,20:39]=0
    assert r.search(z,b,risk,0,.44,boot)['draw_pass']==95
def test_no_margin_and_empty():
    z,b,risk,boot=setup()
    result=r.search(z,b,risk,.1,.1,boot)
    assert not result['effective'] and result['cal_at_cut']==1
    z[:]=-.2
    assert r.search(z,b,risk,0.,.45,boot)['actual']==0
    z[1]=np.nan
    with pytest.raises(ValueError):r.search(z,b,risk,0.,.45,boot)

@pytest.mark.parametrize('seed',range(7))
def test_sparse_transport_search_against_enumeration(seed):
    rng=np.random.default_rng(seed)
    labels=np.repeat(np.arange(180),25)
    z=np.round(rng.normal(size=4500),2)
    b=rng.choice([14,28,112],len(z))
    z[b==14]+=2
    draws=g.draws(labels,200,947+seed)
    ids,w,n=draws
    ref=g.offsets(z,1,*draws,g.iid_cap(len(z),1))
    e,c=[ref[name]['offset'] for name in d.GUARDS]
    high=b==14
    y=r.search(z,b,dict(high=[14],regular=[28,112],unsupported=[7]),e,c,draws)
    options=[e]+list(np.nextafter(np.unique(z[high&(z>=e)]),np.inf))
    eligible=[]
    for t in options:
        keep=z>=np.where(high,t,e)
        nfp=w@np.bincount(ids[keep],minlength=w.shape[1])
        if keep.sum()<=(z>=c).sum() and (100*nfp<=n).sum()>=190:
            eligible.append(t)
    if eligible:assert y['high_threshold']==min(eligible)
    else:assert y['mode'].startswith('fallback')

def query(fold,role,n=1200,start=0):
    i=np.arange(n);b=np.take([14,28,112],i%3)
    return a.Queries(i%120+fold*120,(i%3).astype(np.int8),np.full(n,fold,np.int8),
        np.cos(i+fold*.1),np.zeros(n,int) if role=='u' else np.take([1,20,21],i%3),
        dict(log2_res=np.log2(b),fiqa_score=np.ones(n),raw_norm=np.ones(n)),i+start)

def test_split_and_input_rejection():
    q=query(1,'u')
    k=query(2,'u')
    sp={'check':0,'fit':[2,3],'temp':1}
    with pytest.raises(ValueError):r.train_risk(q,k,sp,{},dict(images=100,ids=20))
    with pytest.raises(ValueError):r.train_risk(query(3,'k'),k,sp,{},dict(images=100,ids=20))
    with pytest.raises(ValueError):r.offset_array(np.array([14,15]),dict.fromkeys(map(str,d.ROUTES),0.))
    with pytest.raises(ValueError):m.split_check({'check':0,'fit':[0,1],'temp':2})
def test_paired_masks_boundaries_rank_and_common_fp():
    u,k=query(2,'u'),query(2,'k')
    guard=dict(offsets=dict.fromkeys(map(str,d.ROUTES),0.),empirical=0.,reject_all=False)
    scores=np.zeros(len(u)),np.zeros(len(k))
    fp,tp,cu,ck=run.new_events(u,k,guard,scores)
    assert fp.all() and tp.sum()==ck==800 and cu==1200
    hi={t:k.score.copy() for t in d.METHODS};lo={t:u.score.copy() for t in d.METHODS}
    lo['C'][:20]=2.
    guard['offsets']['14']=.03
    cell,full,part=run.matched_panel(dict(pre=dict(family='F',profile='p',fold=2),u=u,k=k,guard=guard,ur=lo,kr=hi))
    assert len(full)==7 and all(x['common_fp']==0 for x in full)
    assert all(x['rank_fail']==400 for x in full) and len(part)==28
    bits=pn.pack(cell)
    assert np.array_equal(audit.unpack(bits['fp'],len(u),7),cell['fp'])
    with pytest.raises(ValueError):audit.unpack(bits['tp'],1209,7)

def acceptance(ev,cv,sv,newtp=990):
    z=[]
    for method,hits in zip(d.GUARDS+('selective',),[ev,cv,sv]):
        for j,y in enumerate(hits):
            z.append(dict(family='FT',profile='PQ64',method='FBCC',fold=j,n_u=[4792,6321,5683,4737][j],
               n_k=[10145,11464,10104,10269][j],guard=method,fp=y,reject_all=False,
               tp=250 if method=='empirical' else 240 if method=='cluster95' else 245 if j!=0 else newtp-735,
               effective=method=='selective'))
    return z
def test_exact_adoption():
    e=[48,60,55,45];c=[39,33,40,30];s=[47,63,56,47]
    q=acceptance(e,c,s)
    assert r.gate(q)['result']=='KEEP_FOR_FOLLOWUP'
    assert r.gate(acceptance(e,c,s,989))['failed']==['retain_99pct']
    assert 'four_folds'in r.gate(acceptance(e,c,[48,63,56,47]))['failed']
    assert 'improve_empirical'in r.gate(acceptance(s,c,s))['failed']
    q[-1]['reject_all']=True
    assert r.gate(q)['result']=='NOT_ADOPTED'
    q[-1]['reject_all']=False
    for t in q:t['effective']=False
    assert r.gate(q)['failed']==['active']

def test_empty_branch_per_fold_and_direct_resampling():
    cfg=d.config()
    panels=[];rng=np.random.default_rng(455)
    order=[('FBCC','empirical'),('FBCC','selective')]
    checks=[]
    for v in range(4):
        u=query(v,'u',[4792,6321,5683,4737][v])
        k=query(v,'k',[10145,11464,10104,10269][v])
        u.identity=np.arange(len(u))%124+v*124;k.identity=np.arange(len(k))%500+v*500
        if v==3:u.feats['log2_res'][0]=np.log2(7)
        hit=(rng.random((2,len(k)))<.5)&k.eligible
        fp=rng.random((2,len(u)))<.01
        panel=dict(pre=dict(family='test',profile='sim',fold=v),u=u,k=k,fp=fp,tp=hit)
        pn.records(panel,order,[dict(reject_all=False),dict(reject_all=False)])
        panels.append(panel)
        checks.append(dict(u_draw=audit.index_draws(u,26122731+v)[:2],k_draw=audit.index_draws(k,26122741+v)[:2],
            u_br=audit.branch(u),k_br=audit.branch(k),rank=k.eligible,tp=hit,fp=fp))
    out=pn.summaries(panels,order,cfg,'B')
    out['folds']=[row for p in panels for row in p['rows']]
    serialized={k:[{n:str(v) if v is not None else '' for n,v in row.items()}for row in rr] for k,rr in out.items()}
    audit.bootstrap_group(checks,order,serialized,dict(family='test',profile='sim'))
    assert 0<out['pooled_branches'][0]['fp_valid_draws']<2000
    assert out['pooled_branches'][0]['tpir_pct'] is None

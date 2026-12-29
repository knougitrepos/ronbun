"""Synthetic-only and static route tests for the single-use transfer cohort."""
import numpy as np
import pytest
from research.btnet_transfer6 import common as x,policy as p,apply as ap,calibrate as cal,audit as au,summaries as st,run
from research.btnet_np.allocation import Queries
from research.btnet_np import guard as g
from research.btnet_selective import rule as old
from research.btnet_frozen_dev import metrics as mt
from research.btnet_reserve.analysis import routes

def query(n,ids,fold=-1,mated=False,skip=0):
    i=np.arange(n)
    br=np.take(np.array([14,28,112]),i%3)
    return Queries(identity=(i%ids+skip).astype('int32'),fold=np.full(n,fold,dtype='int8'),
           rank=(1+i%79).astype('int16') if mated else np.zeros(n,'int16'),group=(i%3).astype('int8'),
           score=np.random.default_rng(n).normal(size=n),feats={'log2_res':np.log2(br)},index=i.astype('int32'))
def fake():
    b=dict(shape={m:dict(base=m,value=0.)for m in x.METHODS[:-1]},shift=[.04,.01,-.05],shrink=.5)
    opts={m:{guard:dict(offset=val,fp=0,boot_pass=2000)for guard,val in [('empirical',1.7),('cluster95',2.6)]}for m in x.METHODS}
    keys={m:{w:mt.rule_hash('FT_PQ64_1',b,m,w,d)for w,d in pairs.items()}for m,pairs in opts.items()}
    candidate=dict(offsets={'7':2.6,'14':3.5,'28':1.7,'112':1.7},effective=True,reject_all=False,actual=0,draw_pass=1999,
                   empirical=1.7,cluster95=2.6)
    return dict(base=b,guards=opts,hashes=keys,candidate=candidate,candidate_sha='dummy')
def stringify(items):
    return [{k:'' if v is None else str(v)for k,v in t.items()}for t in items]

def test_entry_dry(capsys):
    run.main([])
    assert 'PLAN ONLY' in capsys.readouterr().out
@pytest.mark.parametrize('args',[['evaluate'],['other','a'*64],['safety','q'*64],['audit','2'*63],['all'],['evaluate','a'*64,'extra']])
def test_refuse_automatic(args):
    with pytest.raises(ValueError):run.request(args)
def test_entry_consumed(tmp_path):
    a=tmp_path/'entry.json'
    token=ap.exclusive(a,dict(already=True))
    with pytest.raises(ValueError):ap.exclusive(a,dict(already=False))
    assert x.sha(a)==token
def test_locked_sources():
    z=x.cfg_check()
    assert z['target_pct']==1 and z['replicates']==2000 and z['KEEP_RAW_RESULTS']
    assert p.policy.risk_mask is old.risk_mask and p.policy.search is old.search
    assert [q['folds']for q in z['risk_halves']]==[[0,1],[2,3]]
@pytest.mark.parametrize('stage',['preflight','inner','safety','evaluate','matched','summary','audit','synthetic'])
def test_phase_allow_list(stage):
    a=x.Access(stage)
    n=x.N/'private/validation_FT_fit_PQ64.npz'
    assert not a.ok(n)
    a.ready=True
    assert a.ok(n)==(stage=='evaluate')
    assert a.ok(x.N/'private/safety_FT_safety_features.npz')==(stage=='safety')
    assert a.ok(x.N/'private/inner_FT_fit_features.npz')==(stage=='inner')
    assert not a.ok(x.N/'private/inner_FT_Kd_features.npz')
    assert a.ok(x.V/'private/events.npz')==(stage=='audit')
    assert not a.ok(x.V/'rules/frozen.json',writing=True)
    assert not a.ok(x.N/'private/outside.npz')and not a.ok(x.H/'publish/other.json')
    assert not a.ok('F:/other/results.npz')and not a.ok('C:/other/unknown.pt')
    assert a.ok(x.Y/'checks/example.json',True)
def test_previous_reads_once():
    a=x.Access('evaluate');a.ready=True
    args=(str(x.N/'private/validation_FT_fit_PQ64.npz'),'r',0)
    a.hook('open',args)
    with pytest.raises(PermissionError):a.hook('open',args)
def test_pair_no_overlap():
    one,two=query(300,30,0),query(400,30,2,skip=30)
    ev,raw=p.transfer_leg(one,two,dict(base='FBCC',value=0.))
    assert ev['source_fp']==3 and ev['destination_fp']==int((two.score>=ev['offset']).sum())
    assert set(ev['by_route'])==set(x.ROUTES)
    assert np.array_equal(raw['route'],routes(two))
@pytest.mark.parametrize('mode',['id','fold','held','mated','invalid_shape'])
def test_pair_errors(mode):
    u=query(310,30,0)
    k=query(390,30,0 if mode=='fold' else -1 if mode=='held' else 1,mated=mode=='mated',skip=0 if mode=='id' else 30)
    with pytest.raises(ValueError):p.transfer_leg(u,k,dict(base='C' if mode=='invalid_shape' else 'FBCC',value=0.))
def test_edges_max_ceil():
    u=query(10,5)
    u.feats={'log2_res':np.log2([1,7,8,13,14,15,27,28,29,147])}
    assert routes(u).tolist()==[7,7,14,14,14,28,28,28,112,112]
def directions(n=100,ids=20,fp=3):
    return [dict(by_route={b:dict(n=n,ids=ids,fp=fp if b==14 else 0)for b in x.ROUTES})for _ in range(2)]
def safetysim():
    u=query(2000,200,-2)
    u.feats={'log2_res':np.log2(np.take(x.ROUTES,np.arange(2000)%4))}
    boot=g.draws(u.identity,2000,26122601)
    r=u.score.copy();r[:15]=2.
    return u,r,boot
@pytest.mark.parametrize('n,ids,fp,hi',[(100,20,3,[14]),(99,20,3,[]),(100,19,3,[]),(100,20,1,[])])
def test_min_support(n,ids,fp,hi):
    u,r,boot=safetysim()
    risk,opt=p.choose(directions(n,ids,fp),u,r,2.,2.9,boot,x.cfg_check())
    assert risk['high']==hi
    p.verify_select(u,r,risk,opt,boot)
    assert opt['actual']<=opt['bound']
    assert opt['draw_pass']>=1900
def test_equal_pooled_no_split():
    legs=directions()
    for d in legs:
        for b in x.ROUTES:d['by_route'][b]['fp']=3
    u,r,boot=safetysim()
    risk,choice=p.choose(legs,u,r,2.,2.9,boot,x.cfg_check())
    assert risk['high']==[] and choice['mode']=='fallback_empty_H'
def test_min_global_and_proper_role():
    u,r,boot=safetysim()
    assert p.choose(directions(),u,r,.1,None,boot,x.cfg_check())[1]['reject_all']
    assert p.choose(directions(),u,r,.1,3.,boot,x.cfg_check(),False)[1]['reject_all']
    u.fold[:]=-1
    with pytest.raises(ValueError):p.choose(directions(),u,r,.1,3.,boot,x.cfg_check())
def test_calibration_prefix_at_tie():
    u,r,boot=safetysim()
    r[:]=-1.;r[np.flatnonzero(routes(u)==14)[:8]]=1.5
    risk,choice=p.choose(directions(),u,r,1.,2.,boot,x.cfg_check())
    assert risk['high']==[14] and choice['actual']==0 and choice['offsets']['14']==np.nextafter(1.5,np.inf)
    assert choice['offsets']['28']==1.
    p.verify_select(u,r,risk,choice,boot)
    choice['offsets']['14']=1.5
    with pytest.raises(ValueError):p.verify_select(u,r,risk,choice,boot)
def test_fixed_boundary_and_rank():
    e=np.array([True,False,True,True])
    branch=np.array([14,14,28,112])
    r={k:np.array([3.5,4.,1.7,1.6])for k in x.METHODS}
    vals=p.fixed_masks(r,r,branch,branch,e,fake())
    assert vals['tp'][-1].tolist()==[True,False,True,False]and vals['kt'][-1].tolist()==[True,False,True,False]
    assert vals['fp'][-1].tolist()==[True,True,True,False]
def test_no_split_score_ties():
    u=query(202,20);k=query(20,3,mated=True)
    base=fake();base['candidate']['offsets']={str(b):1.7 for b in x.ROUTES}
    ru={m:np.array([5.,4.,4.]+[0.]*199)for m in x.METHODS}
    rk={m:np.full(20,5.)for m in x.METHODS}
    ev,b,cut=p.matched_masks(ru,rk,routes(u),routes(k),k.eligible,base['candidate'])
    assert b==1 and all(ev['fp'].sum(1)==1) and len(set(cut))==1
    base['candidate']['reject_all']=True
    ev,b,cut=p.matched_masks(ru,rk,routes(u),routes(k),k.eligible,base['candidate'])
    assert cut[-1]is None and not ev['tp'][-1].any()
@pytest.mark.parametrize('a,b,c,d,h,ok',[(123,122,990,989,True,True),(122,100,997,950,True,False),(123,123,992,960,True,False),
  (123,100,989,970,True,False),(123,122,990,990,True,False),(123,122,990,900,False,False),(130,0,0,0,True,False)])
def test_exact_adoption(a,b,c,d,h,ok):
    rr=[dict(family='FT',profile='PQ64',method='FBCC',guard=g,n_u=12221,n_k=20563,tp=num,fp=fp,finite_rule=True,
             reject_all=False,effective=g=='selective')for g,num,fp in [('empirical',1000,a),('cluster95',d,110),('selective',c,b)]]
    z=p.decision(rr,h)
    assert (z['result']=='TRANSFER_SUPPORTED')==ok and not z['diagnostic_used']
    rr[-1]['reject_all']=True;assert p.decision(rr,h)['result']=='NOT_ADOPTED'
def test_bits():
    grid=np.random.default_rng(111).integers(0,2,(13,39),dtype=np.uint8)
    v=ap.pack({'tp':grid})
    assert np.array_equal(grid,ap.unpack(v['tp'],39))
    assert np.array_equal(grid,au.bitset(v,'tp',39,13))
    v['tp'][0,-1]|=128
    with pytest.raises(ValueError):au.bitset(v,'tp',39,13)
def test_perfectly_correlated_ci():
    assert st.interval(np.array([np.nan,np.nan]))==(None,None,0)
    assert st.interval(np.array([0.,0.,np.nan]))==(0.,0.,2)
    assert st.fraction(1,0)is None
def test_synthetic_complete_matrix():
    # Every tested unit is artificial and non-sensitive. Same shapes as final input.
    u=query(12221,248);k=query(20563,1000,mated=True)
    b=fake()
    rr,bb=ap.fixed_panel('FT','PQ64',b,u,k)
    aa,ab=ap.matched_panel('FT','PQ64',b,bb)
    n=24
    draw={r:st.idpanel(bb[r+'_id'],n,s)for r,s in [('u',2),('k',3)]}
    index={r:np.random.default_rng(s).integers(0,v,(n,v)) for r,v,s in [('u',248,2),('k',1000,3)]}
    for name,order,events,core in [('B',x.B,bb,rr),('A',x.A,ab,aa)]:
        base=stringify(core)
        new=st.project('FT','PQ64',order,base,events,bb,draw)
        assert len(new['branches'])==len(order)*4
        ev=au.oracle(b,bb,name,order,base,events)
        au.check_intervals(bb,ev,{key:stringify(val)for key,val in new.items()},index)
        if name=='B':au.gate_replay(stringify(new['overall']),p.decision(core,True))
    with pytest.raises(ValueError):ap.fixed_panel('FT','PQ64',b,query(12221,248,-2),k)

"""Synthetic-only tests. No previous run paths are opened."""
from fractions import Fraction
import os
os.environ['CUDA_VISIBLE_DEVICES']=''
import numpy as np
import pytest
from research.btnet_reserve import common as c
from research.btnet_reserve import methods as m, analysis as a, preflight as p

CFG={'calibration_min':{'ids':100,'n_unregistered':1000},'cluster_seed':26122601,'replicates':80,
     'roles':{'fit':dict(n=4000,ids=400,ids_per_fold=100),'Kd':dict(n=4000,ids=400,ids_per_fold=100)}}
@pytest.mark.parametrize('n,data,want',[
    (5000,[(10,1000),(10,1000)],50),(4792,[(1,1000),(2,1000)],47),
    (10000,[(0,1000),(20,1000)],50),(5000,[(11,1000),(13,1000)],40),
    (5000,[(20,1000),(20,1000)],0),(1111,[(500,1000),(0,1000)],0),
    (10000,[(10,500),(2,200)],50),(100,[(11,1000),(9,1000)],0)])
def test_exact_margin(n,data,want):
    r=m.reserve_cap(n,data)
    assert r['effective']==want and r['held_back']==n//100-want
    assert r['effective']==m.reserve_cap(n,data[::-1])['effective']
def test_positive_parts_not_net():
    q=m.reserve_cap(7301,[(18,1000),(1,1000)])
    assert Fraction(q['numerator'],q['denominator'])==Fraction(4,1000)
@pytest.mark.parametrize('sides', [[],[(0,5)],[(2,0),(3,1)],[(-1,100),(0,4)],[(11,10),(2,1)]])
def test_invalid_sides(sides):
    with pytest.raises(ValueError):m.reserve_cap(2000,sides)
def test_float_boundary_tie():
    res=np.array([.7,.7,.6,.4,-.3])
    assert m.cut(res,1)==np.nextafter(.7,np.inf)
    assert (res>=m.cut(res,1)).sum()==0
    assert (res>=m.cut(res,2)).sum()==2
    assert m.cut(res,4)==0
def test_strict_bad_score():
    with pytest.raises(ValueError):m.cut(np.array([.1,np.nan]),0)
def test_equal_zero():
    assert m.decisions(np.array([0.,-0.,-1e-100]),{'offset':0.,'reject_all':False}).tolist()==[True,True,False]
def guard_run(side):
    scores=np.linspace(-.2,1.,2400)
    boot=m.g.draws(np.repeat(np.arange(120),20),200,44)
    return scores,m.guards(scores,side,boot,m.g.iid_cap(len(scores),1))
def test_no_extra_when_no_shift():
    scores,(d,b)=guard_run([(0,2400),(24,2400)])
    assert b['empirical']==b['reserve'] and b['empirical']['fp']==24
    assert b['cluster95']['boot_pass']>=190 and 0<=b['cluster95']['fp']<=24
def test_exhaustion_rejects_above_sample_max():
    scores,(d,b)=guard_run([(24,2400),(72,2400)])
    assert b['reserve']['reject_all'] and not m.decisions(np.array([500.]),b['reserve']).any()
def test_small_roles():
    d,b=m.guards(np.ones(20),[],None,-1,False)
    assert d is None and all(r['reject_all'] for r in b.values())
def test_ties_and_floor_are_distinct():
    boot=m.g.draws(np.arange(100),50,99)
    tie=np.ones(100)
    rs=m.rule(tie,1,m.cut(tie,1),boot)
    assert rs['tie_underfill']==1 and rs['nonnegative_underfill']==0
    low=-np.arange(1,101)
    rl=m.rule(low,1,m.cut(low,1),boot)
    assert rl['tie_underfill']==0 and rl['nonnegative_underfill']==1
@pytest.mark.parametrize('path',[
    'private/validation_FT_fit_features.npz','private/safety_FT_safety_PQ64.npz','private/roster_Kd.npz',
    'private/inner_FT_Kd_PQ32.npz','private/inner_FT_fit_PQ128.npz','rules/selected.json','summary/B_conditions.csv',
    '../btnet_g5_g7_nested_d_20261226_v1/summary/protocol_b_full_320.csv','private/../private/inner_FT_fit_features.npz.bak'])
def test_disallowed(path):
    assert not c.policy_path(c.N/path)
def test_known_scope():
    assert len(c.INPUTS)==12 and all(c.policy_path(c.N/p) and not c.policy_path(c.N/p,True) for p in c.INPUTS)
    assert not c.policy_path('F:/face_datasets/test.jpg') and not c.policy_path('C:/other/raw.pt')
    assert c.policy_path(c.OUT/'private/file.npz',True)
    assert not c.policy_path(c.OUT.parent/(c.OUT.name+'-copy')/'private/file.npz',True)
@pytest.mark.parametrize('s',[
    dict(check=0,temp=1,fit=[2,2]),dict(check=0,temp=2,fit=[1,3]),
    dict(check=0,temp=1,fit=[0,3]),dict(check=1,temp=1,fit=[2,3])])
def test_bad_rotation(s):
    with pytest.raises(ValueError):m.split_check(s)
def mock_data(known=False):
    rng=np.random.default_rng(86 if known else 85)
    n=4000
    v=np.arange(n,dtype=np.int32)
    uid=v//10
    fold=(uid//100).astype(np.int8)
    side=np.array([7,8,14,15,28,29,80])[v%7]
    br=np.select([side<=7,side<=14,side<=28],[7,14,28],112).astype(np.int32)
    g=np.select([side<=14,side<=28],[0,1],2).astype(np.int8)
    f=dict(log2_res=np.log2(side),raw_norm=rng.uniform(.3,1.6,n),fiqa_score=rng.normal(size=n))
    y=.03*f['log2_res']+rng.normal(0,.1,n)+(.22 if known else 0)
    rk=rng.integers(1,35,n,dtype=np.int16) if known else np.zeros(n,dtype=np.int16)
    t=m.a.Queries(uid,g,fold,y,rk,f,v)
    return t,dict(**f,identity=uid,branch=br,fold=fold,group=g,source=v.copy(),index=v.copy())
def test_frozen_route_edges():
    q,x=mock_data()
    assert len(p.validate_features(x,'fit',CFG))==4
    assert a.routes(q)[:7].tolist()==[7,14,14,28,28,112,112]
@pytest.mark.parametrize('key,value',[('branch',28),('group',2),('index',10),('identity',101),('fold',-1),('raw_norm',-1),('fiqa_score',np.nan)])
def test_metadata_drift(key,value):
    q,x=mock_data()
    x[key][0]=value
    with pytest.raises(ValueError):p.validate_features(x,'fit',CFG)
def test_inf_rejected():
    q,x=mock_data()
    x['fiqa_score'][0]=np.inf
    with pytest.raises(ValueError):p.validate_features(x,'fit',CFG)
def test_train_only():
    q,_=mock_data();k,_=mock_data(True)
    with pytest.raises(ValueError):m.check_train(q,k)
    with pytest.raises(ValueError):m.check_train(m.part(q,[0,1]),m.part(k,[0,2]))
    with pytest.raises(ValueError):m.check_train(m.part(k,[0,1]),m.part(q,[0,1]))
def test_choice_two_folds():
    i,_=m.choose_np([[.2,.2,.2,.2,.2]]*2)
    assert i==0
    i,_=m.choose_np([[.2,.3,.4,.5,.6]]*2)
    assert i==4
    with pytest.raises(ValueError):m.choose_np(np.zeros((4,5)))
def test_adopt_gate():
    def rec(met,tp):
        return dict(folds_met=met,tp=tp,fp=10,n_u=1000,reject_folds=0)
    d=dict(empirical=rec(3,1000),cluster95=rec(4,989),reserve=rec(4,990))
    assert m.adopt(d)['eligible']
    for name,key,x in [('cluster95','tp',990),('reserve','reject_folds',1),('reserve','fp',11),
                       ('empirical','folds_met',4),('reserve','folds_met',3),('reserve','tp',989)]:
        z={a:dict(r) for a,r in d.items()}
        z[name][key]=x
        assert not m.adopt(z)['eligible']
def test_rank_split():
    flags=np.array([True,False,False])
    assert a.event_stats(flags,flags,np.array([True,True,False]))['threshold_fail']==1
    with pytest.raises(ValueError):a.event_stats(flags,flags,np.array([False,True,True]))
def test_all_arm_synthetic():
    u,_=mock_data();k,_=mock_data(True)
    model=m.learn(m.part(u,[2,3]),m.part(k,[2,3]),CFG)
    cal=m.calibrate(model,m.part(u,[1]),CFG)
    with pytest.raises(ValueError):m.calibrate(model,m.part(u,[3]),CFG)
    with pytest.raises(ValueError):m.calibrate(model,m.part(k,[1]),CFG)
    with pytest.raises(ValueError):
        a.heldout(dict(fold=1),model,cal,m.part(u,[1]),m.part(k,[1]))
    z=a.heldout(dict(fold=0),model,cal,m.part(u,[0]),m.part(k,[0]))
    assert len(z['rows'])==18 and len(z['branch'])==72 and len(a.matched(z))==6
    assert len({r['fp'] for r in a.matched(z)})==1
    assert all(r['tp']+r['rank_fail']+r['threshold_fail']==1000 for r in z['rows'])
    assert all(r['cal_fp']<=r['cal_limit'] for r in z['rows'])
    assert all(r['np_common_fp']<=10 and r['n_u']==1000 for r in model['directions'])
    assert len(a.margin_rows({'fold':0},model,cal))==6
    for arr in (z['fa'],z['tp']):
        packed=np.packbits(arr,axis=1,bitorder='little')
        assert np.array_equal(arr,np.unpackbits(packed,axis=1,count=1000,bitorder='little'))
    with pytest.raises(ValueError):a.bootstrap([z,z],'fa',50,1337)

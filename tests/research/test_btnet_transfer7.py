"""No official observations. Synthetic contracts and direct checks against the locked developer implementation."""
import numpy as np
import pytest
from research.btnet_transfer7 import methods as m, common as d, run, stats as st, events as e
from research.btnet_transfer7.inputs import validate_join

def toy(n=219):
    x=np.arange(n,dtype=np.float64)
    br=m.routing((np.arange(n)%55)+1)
    feat={'fiqa_score':np.sin(x),'log2_res':np.log2(1+x),'raw_norm':.1+x%89}
    score=(x-(n//2))*.01
    return feat,score,br

def shapes():
    term=dict(feature='raw_norm',kind='spline',center=28.,scale=20.,clip_bounds=[-1.3,1.8],knots=[-.5,.9])
    linear=dict(feature='log2_res',kind='linear',center=4.,scale=.3,clip_bounds=None,knots=None)
    basic=dict(center=.01,scale=.23,coef=[1.1],terms=[])
    q={k:basic.copy() for k in d.METHODS[:5]}
    q['Global-safe']=dict(value=.91)
    q['C']=dict(basic,terms=[linear,term],coef=[.11,-.2,.3,.04,.09])
    q['FBCC']=dict(basic,terms=[dict(term,feature='fiqa_score',center=.2,scale=.2)],coef=[.33,-.6,.2,.9])
    q['D']=dict(basic,terms=[term,linear],coef=[.2,.3,.4,.5,.6])
    return dict(shape=q,shrink={s:.75 for s in ('C','D','FBCC','Global-safe')},
         plan={s:dict(shift=[.2,-.3,.38],equal=[.1,.02,-.2])for s in ('C','D','FBCC','Global-safe')})

def fix(key='FT_PQ64_1'):
    a=dict(guards={s:{g:dict(offset=float(i),fp=8,boot_pass=1911) for i,g in enumerate(d.GUARDS)}
            for s in d.METHODS},candidate=None)
    if key in d.SELECT:
        a['candidate']=dict(mode='selective',reject_all=False,effective=True,offsets={'7':1.,'14':2.,'28':0.,'112':0.},
                            empirical=0.,actual=7,draw_pass=1950)
    return a

@pytest.mark.parametrize('v,r,grp',[(1,7,0),(7,7,0),(8,14,0),(14,14,0),(15,28,1),(28,28,1),(29,112,2),(113,112,2)])
def test_route(v,r,grp):
    a=m.routing(np.array([v]))
    assert int(a[0])==r and int(m.strata(a)[0])==grp

@pytest.mark.parametrize('bad',[np.array([0]),np.array([-1]),np.array([1.1]),np.array([[15]])])
def test_dimension_fail_closed(bad):
    with pytest.raises(ValueError):m.routing(bad)
def test_subgroup_is_not_a_route():
    with pytest.raises(ValueError):m.strata(np.array([1,2]))
def test_synthetic_matches_authoritative_NP_code():
    from research.btnet_np import allocation as a
    feat,s,br=toy()
    ids=np.arange(len(s));idx=m.strata(br)
    q=a.Queries(ids,idx,ids,s,ids,feat,ids)
    ref=a.apply_all(shapes(),q)
    r=m.residual(shapes(),feat,s,br)
    for i,name in enumerate(d.METHODS):
        assert np.array_equal(ref[name],r[i]),name
def test_one_hot_regression():
    f,x,r=toy()
    b=shapes();y=m.residual(b,f,x,r)
    np.testing.assert_array_equal(y[1],x-.91)
    np.testing.assert_array_equal(y[5],y[3]-.75*np.take(b['plan']['C']['shift'],m.strata(r)))
    assert np.all(y[0]==x-(.01+.23*1.1))
@pytest.mark.parametrize('field',['fiqa_score','log2_res','raw_norm'])
def test_invalid_value(field):
    f,x,r=toy();f[field][0]=np.nan
    with pytest.raises(ValueError):m.residual(shapes(),f,x,r)
def test_ties_shared():
    x=np.array([[.9,.8,.8,.5],[.9,.9,.4,.3]])
    b,c=m.common_cut(x,2)
    assert b==0
    m.cuts_valid(x,2,b,c)
@pytest.mark.parametrize('level',[1,5,10,20])
def test_exact_joint_tied_prefix(level):
    from research.btnet_np.allocation import common_boundaries
    x=np.random.default_rng(level).integers(0,40000,size=(9,4000)).astype(float)
    b,c=m.common_cut(x,40*level)
    m.cuts_valid(x,40*level,b,c)
    b1,c1=common_boundaries(list(x),40*level)
    assert b1==b and np.array_equal(c,c1)
@pytest.mark.parametrize('limit',[-1,4,5])
def test_infeasible_limit(limit):
    with pytest.raises(ValueError):m.common_cut(np.ones((2,4)),limit)
def test_rank_and_eq():
    br=np.array([7,14,28,112],dtype=np.int16)
    x=np.tile(np.array([1.,1.,0.,10.]),(8,1));r=np.array([20,1,20,21])
    b,_=m.event_panel('FT_PQ64_1','B',fix(),x,x,br,br,r)
    assert b['tp'][0].tolist()==[True,True,True,False] and b['tp'][1].tolist()==[True,True,False,False]
    assert b['tp'][-1].tolist()==[True,False,True,False] and b['eq_k'][-1].sum()==2
    assert b['fp'][-1].sum()==3
    assert e.stats('FT_PQ64_1','B',b,r)[-1]['threshold_fail']==1
@pytest.mark.parametrize('i',[0,-1,3001])
def test_ranks(i):
    with pytest.raises(ValueError):m.eligible(np.array([1,20,21,i]))
@pytest.mark.parametrize('key',d.KEYS)
def test_matrix(key):
    f,s,r=toy();x=m.residual(shapes(),f,s,r)
    rank=1+np.arange(len(s))%25
    for pr in ('B','A'):
        panel,meta=m.event_panel(key,pr,fix(key),x,x,r,r,rank)
        copy=m.unpack(m.pack(panel),len(s),len(s))
        assert all(np.array_equal(panel[k],copy[k])for k in panel)
        assert len(meta)==(16 if pr=='B'else 8)+(key in d.SELECT)
        if pr=='A':assert np.unique(panel['fp'].sum(1)).size==1
        header=e.stats(key,pr,copy,rank)
        assert all(z['rank_fail']+z['threshold_fail']+z['tp']==len(s)for z in header)
def test_b_no_select_outside():
    _,s,r=toy();x=np.tile(s,(8,1))
    with pytest.raises(ValueError):m.event_panel('Parent_PQ32_1','B',fix(),x,x,r,r,np.ones(len(s),int))
def test_all_reject_failure():
    r=e.count_row(100,20,0,0,2,0,0,1)
    assert r['target_met'] and not r['positive_met'] and r['threshold_fail']==18
def test_zero_denom_branch():
    r=e.count_row(0,0,0,0,0,0,0,1,'branch')
    assert r['fpir_pct']is None and r['target_met']is None and r['tpir_pct']is None
def test_frozen_not_reused_at_equal_count():
    x=np.arange(350,dtype=float);a=np.tile(x,(8,1))
    a[0]=x[::-1];br=np.full(len(x),14)
    b,_=m.event_panel('FT_PQ64_1','B',fix(),a,a,br,br,np.ones(len(x),int))
    assert b['fp'][-1].sum()==348
    r,_=m.event_panel('FT_PQ64_1','A',fix(),a,a,br,br,np.ones(len(x),int))
    assert (r['fp'].sum(1)==3).all()
def test_padding_guard():
    example={k:np.array([[255]],dtype=np.uint8)for k in ('eq_k','eq_u','fp','tp')}
    with pytest.raises(ValueError):m.unpack(example,7,8)
def test_order_and_private_U():
    labels=np.full(4,-1,dtype=int)
    validate_join('U',np.arange(4),None,labels,None)
    with pytest.raises(ValueError):validate_join('U',np.arange(4),None,labels,dict())
    with pytest.raises(ValueError):validate_join('U',np.array([0,2,1,3]),None,labels,None)
    with pytest.raises(ValueError):validate_join('U',np.arange(4),None,np.arange(4),None)
def test_permuted_gallery():
    ids={str(i):i for i in range(3000)}
    validate_join('K',np.arange(3000),ids,np.arange(3000),ids)
    with pytest.raises(ValueError):validate_join('K',np.arange(3000),ids,np.arange(3000),dict(ids,extra=1))
def test_bootstrap_uses_whole_ID():
    c=np.array([0,0,1]);v=np.array([[1,0,0],[1,0,1]],bool)
    w=np.array([[2,0],[0,2],[1,1]],dtype=float)
    a=st.clustered_draws(c,np.array([1,1,1],bool),v,w)
    np.testing.assert_allclose(a[0],[50,0,100/3])
    np.testing.assert_allclose(a[1]-a[0],[0,100,100/3])
    r=st.clustered_draws(c,c==1,v,w)
    assert np.isnan(r[0,0]) and st.limits(r[0])==(0.,0.,2)
def test_paired_images_not_surrogates():
    x=np.array([0,-1,2,1,0,-2],np.int8)
    assert st.image_difference(x,200,808,'a')==st.image_difference(x[::-1],200,808,'a')
    assert st.image_difference(x*0,100,808,'b')==(0.,0.,100)
    assert st.image_difference(x[:0],100,808,'b')==(None,None,0)
def test_image_only_reference():
    from scipy.stats import binomtest
    for n,x in [(100,0),(100,100),(1301,87)]:
        expected=binomtest(x,n).proportion_ci(method='wilson')
        np.testing.assert_allclose(st.wilson(x,n),np.array(expected)*100,atol=1e-10,rtol=0)
def test_pairs():
    assert sum(len(st.pairs(k,g))for k in d.KEYS for g in ('B','A'))==408
    assert sum(len(d.order(k,'A'))for k in d.KEYS)==260
    assert sum(len(d.order(k,'B'))for k in d.KEYS)==516
    assert sum(k not in d.SELECT for k in d.KEYS)==28
def test_plan(capsys):
    run.main([]);assert 'PLAN ONLY' in capsys.readouterr().out
@pytest.mark.parametrize('args',[['train'],['matched'],['fixed','bad'],['fixed','g'*64],['evaluate','a'*64]])
def test_fail_entry(args):
    with pytest.raises(ValueError):run.request(args)
def test_guard_forbidden():
    gate=run.FileGate('matched')
    with pytest.raises(PermissionError):gate('open',(str(d.G/'raw/FT/test_Origin_k_ranks.npy'),'r',0))
    with pytest.raises(PermissionError):gate('open',('example.pt','r',0))
    with pytest.raises(PermissionError):gate('socket.connect',())
    with pytest.raises(PermissionError):gate('os.remove',())
def test_retention_percent():
    assert d.config()['KEEP_RAW_RESULTS'] is True
    assert [d.NU*t//100 for t in d.LEVELS]==[24347,12173,6086,1217]

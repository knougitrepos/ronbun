import itertools
import math
import numpy as np
import pytest
from research.btnet_np import allocation as a, guard as g
from research.btnet_campaign import nested_calibration_v2 as old

def fake(n,known,seed=821):
    rng=np.random.default_rng(seed)
    return a.Queries(np.arange(n)//3,np.arange(n)%3,(np.arange(n)//3)%4,
       np.round(rng.normal(loc=.5 if known else 0.,size=n),2),
       rng.integers(1,30,n) if known else np.zeros(n,int),
       {k:rng.normal(size=n) for k in ("log2_res","raw_norm","fiqa_score")},np.arange(n))

@pytest.mark.parametrize("seed",range(8))
@pytest.mark.parametrize("t",[5,20])
def test_global_optimum_by_exhaustion(seed,t):
    rng=np.random.default_rng(seed)
    u=fake(36,False,seed)
    k=fake(60,True,seed+5)
    u.score=np.round(u.score,1)
    k.score=np.round(k.score,1)
    sol=a.allocate(u,k,u.score,k.score,t)
    b=a.budget(len(u),t)
    def obj(fp,tp):
        return sum(tp),-sum(abs(int(n)*t-100*int(f)) for n,f in zip(sol["n_u"],fp)),-sum(fp)
    best=None
    options=[]
    for j in range(3):
        x=u.score[u.group==j]
        y=k.score[(k.group==j)&k.eligible]
        cuts=np.nextafter(np.unique(x),np.inf)
        options.append([(int((x>=c).sum()),int((y>=c).sum())) for c in cuts
                        if (x>=c).sum()<=4*t*len(x)//100])
    for z in itertools.product(*options):
        fp,tp=zip(*z)
        if sum(fp)>b:continue
        v=obj(fp,tp)
        best=max(v,best) if best else v
    assert obj(sol["fp"],sol["tp"])==best

def test_joint_ties_cascade():
    x=[np.array(v,dtype=float) for v in ([5,4,3,3,2],[3,2,2,1,0],[5,5,4,3,1])]
    fp,ts=a.common_boundaries(x,3)
    assert fp==0 and all((v>=t).sum()==fp for v,t in zip(x,ts))
    assert all(t>v.max() for t,v in zip(ts,x))

def test_rank_above_twenty_has_no_vote():
    u=fake(180,False)
    k=fake(180,True)
    k.rank[:]=21
    sol=a.allocate(u,k,u.score,k.score+1e6,10)
    assert sum(sol["tp"])==0 and sol["fp"]==[6,6,6]

def test_not_eligible_for_training():
    u=fake(64,False)
    k=fake(64,True)
    u.fold[0]=-1
    with pytest.raises(ValueError):a.fit_shape(u,5,"Global-safe")
    with pytest.raises(ValueError):a.allocate(u,k,u.score,k.score,10)
    with pytest.raises(ValueError):a.queries(None,"inner","FT","PQ64","safety")
    with pytest.raises(ValueError):a.queries(None,"validation","FT","PQ64","K")

def test_choose_zero_when_no_gain():
    assert a.choose(np.ones((4,5)))[0]==0
    assert a.choose(np.tile([0,1,2,3,4],(4,1)))[0]==1

@pytest.mark.parametrize("name",["Constant","FBCC","C","D"])
def test_fit_equivalence_to_old_shape(name):
    u=fake(800,False)
    v=fake(620,False,193)
    shape=a.fit_shape(u,10,name)
    q=old.fit_nested_threshold_rule(model="FT",profile="Origin",score_space="cosine",
                method=a.SPECS[name],target_pct=10,fit_scores=u.score,fit_features=u.feats,
                safety_scores=v.score,safety_features=v.feats)
    assert np.allclose(shape["coef"],q.coefficients,rtol=0,atol=1e-11)
    assert np.allclose(a.residual(v,shape),v.score-old.predict_nested_rule(q,v.feats)+q.safety_offset,rtol=0,atol=1e-11)

@pytest.mark.parametrize("t",[20,10,5,1])
def test_binomial_discrete_bound(t):
    b=g.iid_cap(10929,t)
    assert g.binom.cdf(b,10929,t/100)<=.05<g.binom.cdf(b+1,10929,t/100)
    assert b<t*10929//100

def test_no_finite_independent_bound():
    assert g.iid_cap(10,1)==-1

@pytest.mark.parametrize("t",[20,10,5,1])
def test_cluster_order_stat_equivalence(t):
    rng=np.random.default_rng(6)
    x=np.round(rng.normal(1,2,440),1)
    ids=np.repeat(np.arange(40),11)
    c,w,d=g.draws(ids,200,17)
    cap=g.iid_cap(len(ids),t)
    s=g.offsets(x,t,c,w,d,cap)
    # Direct bootstrap with physically repeated observations. Grouped ties are indivisible.
    ss=[]
    for row in w:
        z=np.sort(np.repeat(x,row[c]))[::-1]
        ss.append(a.cutoff(z,len(z)*t//100))
    z=np.sort(x)[::-1]
    assert s["cluster95"]["offset"]==max(0.,a.cutoff(z,cap),sorted(ss)[189])
    assert s["cluster95"]["fp"]<=s["iid95"]["fp"]<=s["empirical"]["fp"]

def test_cv_shrink_and_unknown_fold():
    u=fake(720,False)
    k=fake(960,True,10)
    block,records=a.train_block(u,k,5)
    assert len(records)==80 and all(x["fp"]<=x["budget"] for x in records)
    block["shrink"]={x:0. for x in a.BASES}
    res=a.apply_all(block,k)
    for orig,name in zip(a.BASES,a.NAMES):assert np.array_equal(res[orig],res[name])
    k.fold[1]=-1
    with pytest.raises(ValueError):a.train_block(u,k,5)

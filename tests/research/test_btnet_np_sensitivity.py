"""Small brute-force oracles. No original artifact or model access."""
import numpy as np
import pytest
from research.btnet_np_sensitivity import WholeTies, replay, weights


def oracle(u,k,who_u,who_k,elig,wu,wk,cap):
    uu=np.repeat(u,wu[who_u])
    kk=np.repeat(k[elig],wk[who_k[elig]])
    by_count={}
    for cutoff in np.unique(uu):
        cost=sum(v>cutoff for v in uu)
        if cost<=cap:
            by_count[cost]=sum(v>cutoff for v in kk)
    return by_count


@pytest.mark.parametrize("seed",range(10))
def test_whole_tie_sets(seed):
    rng=np.random.default_rng(seed)
    who_u=rng.integers(0,9,size=57)
    who_k=rng.integers(0,14,size=90)
    wk=rng.integers(0,5,size=(7,14))
    wu=rng.integers(0,5,size=(7,9))
    elig=rng.integers(0,3,size=len(who_k))!=0
    u=rng.integers(0,25,size=(5,len(who_u))).astype(float)
    k=rng.integers(0,30,size=(5,len(who_k))).astype(float)
    arms=[WholeTies(a,b,who_u,who_k,elig) for a,b in zip(u,k)]
    cap=np.array([sum(x[who_u])//5 for x in wu])
    pair=(4,1)
    result,hits=replay(arms,wk,wu,cap,pair)
    for i,b in enumerate(cap):
        maps=[oracle(x,y,who_u,who_k,elig,wu[i],wk[i],b) for x,y in zip(u,k)]
        joint=max(set.intersection(*(set(x) for x in maps)))
        two=max(set(maps[4]) & set(maps[1]))
        assert np.array_equal(hits[i],[x[joint] for x in maps])
        for j,m in enumerate(pair):
            assert result[i,:,j,:].tolist()==[[n,maps[m][n]] for n in (joint,two,max(maps[m]))]


def test_unrelated_arm_can_force_zero():
    # 0..3 may be attainable in both primary arms, but a tied third arm can only take 0.
    w=np.ones((2,5),dtype=int)
    u=np.arange(5)
    arms=[WholeTies(x,u,u,u,np.ones(5,bool)) for x in (u,u,np.zeros(5))]
    t,h=replay(arms,w,w,np.array([3,3]),(0,1))
    assert t[0,:,0,0].tolist()==[0,3,3]
    assert h[0,0]==0 and t[0,1,0,1]==3


def test_strict_upper_boundary_and_zero_mass():
    a=np.array([1.,2.,3.,4.])
    ids=np.arange(4)
    arm=WholeTies(a,a,ids,ids,np.ones(4,bool))
    idx=arm.attainable(np.array([3,0,1,0]),1)
    assert arm.successes(np.ones(4,int),idx).tolist()==[1,3]


def test_variable_denominator_and_zero_budget():
    ids=np.array([4,4,4,7,8])
    ic,w,n=weights(ids,356,25)
    assert n[0]==5 and n.max()>n.min()
    assert np.array_equal(n,w[:,ic].sum(axis=1))
    z=np.zeros(5)
    arm=WholeTies(z,z,ic,ic,np.zeros(5,bool))
    a,h=replay([arm,arm],w,w,n//100,(0,1))
    assert not h.any() and not a.any()


def test_non_finite_refused():
    with pytest.raises(ValueError):
        WholeTies(np.array([np.nan]),np.ones(1),np.array([0]),np.array([0]),np.array([True]))

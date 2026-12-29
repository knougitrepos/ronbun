import numpy as np
import pytest
from research.btnet_np import allocation as a, evaluate as e, guard as g

def fixture(n,known):
    return a.Queries(np.arange(n)//3,np.arange(n)%3,np.full(n,-1),np.arange(n)/n,
                     np.ones(n,int) if known else np.zeros(n,int),{},np.arange(n))

@pytest.mark.parametrize("seed",[0,1,2,3])
def test_reestimated_clusters_with_ties(seed):
    rng=np.random.default_rng(seed)
    p=fixture(45,True);q=fixture(60,False)
    p.identity[15:19]=1
    q.identity[:7]=9
    k=e.Panel(p,60,7);u=e.Panel(q,60,8)
    kr=np.round(rng.normal(size=(4,45)),1)
    ur=np.round(rng.normal(size=(4,60)),1)
    elig=rng.random(45)<.74
    fp,tp=e.two_sided_redraw(k,u,elig,kr,ur,10)
    for i in range(60):
        kix=np.repeat(np.arange(45),k.w[i,k.cluster])
        uix=np.repeat(np.arange(60),u.w[i,u.cluster])
        count,cuts=a.common_boundaries(ur[:,uix],len(uix)//10)
        assert count==fp[i]
        for j,z in enumerate(cuts):
            assert np.count_nonzero(elig[kix]&(kr[j,kix]>=z))==tp[i,j]

def test_branch_shift_and_rank():
    k=fixture(30,True);u=fixture(30,False)
    k.rank[0]=21
    kp=e.Panel(k,60,1);up=e.Panel(u,60,2)
    chosen=k.eligible & (k.group==0)
    flags=(u.group==1)
    s={"n0":40,"n1":30,"n2":10,"fp0":1,"fp1":3,"fp2":1}
    r,x,gp=e.summaries({"target":20},kp,up,k,chosen,flags,0.,"cluster95",s)
    assert (r["tp"],r["rank_fail"],r["threshold_fail"])==(9,1,20)
    assert not r["target_met"] and r["fp"]==10
    assert abs(r["mix_shift_pp"]+r["within_shift_pp"]-(100/3-6.25))<1e-10
    assert sum(z["fp"] for z in gp)==10
    assert e.paired(x,x,30)["delta_tp"]==0
    with pytest.raises(ValueError):
        e.summaries({"target":20},kp,up,k,k.group==0,flags,0.,"cluster95",s)

def test_nonuniform_bootstrap_weight_and_strict_cap():
    u=fixture(300,False)
    u.identity[:150]=0
    c,w,den=g.draws(u.identity,80,114)
    assert np.ptp(den)>0
    d=np.arange(300,dtype=float)
    desc=d[::-1]
    b=g.iid_cap(300,10)
    h=g.cap_cluster(desc,np.argsort(-d),c,w,den,10,b)
    direct=[]
    for i,row in enumerate(w):
        a0=np.sort(np.repeat(d,row[c]))[::-1]
        direct.append(a.cutoff(a0,len(a0)//10))
    assert a.cutoff(desc,h)==max(a.cutoff(desc,b),sorted(direct)[75])

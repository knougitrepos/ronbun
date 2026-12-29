import numpy as np
import pytest
import torch
from research.btnet_np import contract as c
from research.btnet_np import scores as s

def test_design_integrity():
    cfg=c.config()
    assert len(cfg["methods"])==14
    assert cfg["target_pct"]==[20,10,5,1] and not cfg["official_evaluation"]
    assert c.sha(c.ROOT/"publish/support"/cfg["run_id"]/"01_protocol.md")==c.PROTOCOL_PIN

@pytest.mark.parametrize("role,n,k",[("Kd",3000,1000),("fit",744,248)])
def test_identity_disjoint(role,n,k):
    a=[str(i) for i in range(n)]*2
    folds=c.assign(a,role,c.config()["split"])
    assert np.array_equal(folds[:n],folds[n:])
    assert np.array_equal(np.bincount(1+folds[:n]),[k]+[(n-k)//4]*4)
    assert np.array_equal(folds,c.assign(a[::-1],role,c.config()["split"])[::-1])
    assert not set(np.array(a)[folds==-1]) & set(np.array(a)[folds>=0])

def test_strata_and_exclusion():
    assert c.strata([7,14,28,112]).tolist()==[0,0,1,2]
    with pytest.raises(ValueError):c.strata([15])
    with pytest.raises(ValueError):c.stage_rows(None,"official")
    assert tuple(c.SCOPES["inner"])==(("Kd",False),("fit",False))
    assert tuple(c.SCOPES["safety"])==(("safety",False),)

@pytest.mark.parametrize("m",[32,64,128])
def test_scores_ties_and_adc(m):
    rng=np.random.default_rng(217)
    z=rng.normal(size=(m,256,512//m)).astype("f4")
    q=rng.normal(size=(8,512)).astype("f4")
    code=rng.integers(0,256,size=(3000,m),dtype="u1")
    code[:]=code[0]
    y=np.array([0,1,18,19,20,23,98,2999])
    out,rank,n=s.search(q,np.zeros((3000,512),"f4"),y,(z,code),4,8)
    assert n==8 and np.array_equal(rank,y+1)
    assert np.array_equal(s.score_chunk(q,z,torch.from_numpy(code.T.astype("i8"))),s.legacy._adc_scores_chunk(q,z,code))
    un=s.search(q,np.zeros((3000,512),"f4"),None,(z,code),4,8)
    assert np.array_equal(un[0],out) and not un[1].any()

def test_origin_ranks():
    g=np.zeros((3000,512),"f4")
    g[0,0]=1
    q=np.zeros((2,512),"f4")
    q[:,0]=1
    sc,rk,_=s.search(q,g,np.array([0,20]),None,1,2)
    assert sc.tolist()==[1,0] and rk.tolist()==[1,21]

def test_no_pickle_or_overwrite(tmp_path):
    fn=tmp_path/"cache.npz"
    with pytest.raises(ValueError):c.save(fn,arr=np.array([object()]))
    c.save(fn,arr=np.ones(10))
    with pytest.raises(FileExistsError):c.save(fn,arr=np.ones(10))

def test_pin_enforcement(tmp_path):
    fn=tmp_path/"a"
    fn.write_bytes(b"a")
    with pytest.raises(ValueError):c.check_file(fn,c.hash_bytes(b"b"))
    with pytest.raises(ValueError):c.check_file(fn,c.hash_bytes(b"a"),2)

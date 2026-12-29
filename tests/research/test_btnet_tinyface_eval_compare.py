"""Regression checks for the new adapter with entirely generated numeric examples. No model or image access."""
import numpy as np
import pytest

from research.btnet_tinyface_eval import comparison as cp, evaluate as ev


def fixture():
    rng=np.random.default_rng(987)
    gallery=cp.as_units(rng.normal(size=(51,512)).astype("float32"))
    labels=np.repeat(np.arange(8),2)
    probes=np.array([0,1,2,3,4,5,6,7]*2)
    q=gallery[probes*2].copy()
    gallery[16:19]=gallery[1]
    gallery[5]=gallery[8]
    q[0]=gallery[16]
    q[8:]=cp.as_units(rng.normal(size=(8,512)).astype("float32"))
    return gallery,q,labels,probes


def test_imagewise_parallel_queries_equal_sequential():
    g,q,labels,ids=fixture()
    a=ev.evaluation(g,q,labels,ids,"small",workers=2,parts=4,progress=False)
    b=ev.core().evaluate_features(ev.core().Features(g[:16],q,g[16:],labels,ids),block_size=1,trace=True)
    assert a[3]==list(b.positives)
    assert np.array_equal(a[1][:,4],b.ap)
    assert np.array_equal(a[-1],b.cmc_counts)
    assert np.array_equal(a[2],[row[0]for row in b.positives])
    assert b.boundary_ties[1]>=1 and b.positives[0][0]==1
    assert a[0]["sequential_ap_max_abs_error"]<1e-12
    assert a[0]["mAP_pct"]==pytest.approx(100*b.mean_ap,abs=1.e-13)


def test_frozen_assignments_have_exact_synthetic_indices():
    book=np.zeros((64,256,8),dtype=np.float32)
    # Axis 1 has a unique 1/8 entry, remaining centers are farther away.
    book[:,:,1]=np.arange(256,dtype=np.float32)
    book[:,73,1]=.125
    x=np.broadcast_to(book[:,73].reshape(1,512),(63,512)).copy()
    old=book.copy()
    codes,y,meta=cp.pq64(x,book)
    assert np.all(codes==73)
    assert np.array_equal(x,y) and np.array_equal(old,book)
    assert meta["mean_squared_euclidean_error"]==0 and meta["fit"] is False
    assert meta["assignment_queries"]==0 and codes.nbytes==63*64


def test_random_frozen_decode_and_no_second_norm():
    rng=np.random.default_rng(8972)
    book=rng.normal(size=(64,256,8)).astype(np.float32)/np.float32(15)
    g,*_=fixture()
    codes,y,meta=cp.pq64(g,book)
    expected=book[np.arange(64)[None,:],codes].reshape(len(g),512)
    np.testing.assert_array_equal(y,expected)
    assert np.max(abs(np.linalg.norm(y,axis=1)-1))>1.e-3 and meta["max_nearest_gap"]<1.e-6


@pytest.mark.parametrize("a,b",[(1,0),(0,0),(0,1)])
def test_bootstrap_weights_and_ranks(a,b):
    ids=np.array([1,1,3,5])
    x=np.ones((4,5))*a
    y=np.ones((4,5))*b
    v=cp.compare(x,y,ids,draws=51)
    assert v["unique_probe_clusters"]==3
    for k,r in v["metrics"].items():
        assert r["delta_pp"]==100*(b-a)
        assert r["ci_delta_pp"]==[100*(b-a)]*2
        if k!="mAP":
            assert r["delta_hits"]==4*(b-a)


def test_paired_transitions_imbalanced_preserve_probe_weight():
    a=np.array([[1]*5,[1]*5,[0]*5,[0]*5],dtype=float)
    b=np.array([[0]*5,[1]*5,[1]*5,[1]*5],dtype=float)
    ids=np.array([0,0,0,1])
    r=cp.compare(a,b,ids,draws=101)["metrics"]["Rank1"]
    assert r["origin_hits"]==2 and r["pq64_hits"]==3 and r["delta_pp"]==25.
    assert (r["kept_hits"],r["decreased"],r["increased"],r["both_miss"])==(1,1,2,0)


def test_stable_counting_and_invalid_input():
    assert ev.counted_positions(np.array([1.,1.,.5,1.,2.]),[1,3])==(3,4)
    with pytest.raises(ValueError):cp.as_units(np.zeros((2,512),dtype=np.float32))
    with pytest.raises(ValueError):cp.recount([(2,)],np.array([1.]),np.array([4]),np.array([4]),10)
    with pytest.raises(ValueError):cp.pq64(np.zeros((1,512),np.float32),np.zeros((64,256,8),np.float32))

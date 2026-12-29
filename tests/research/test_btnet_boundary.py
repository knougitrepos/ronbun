"""Stage 2 synthetic regression tests. No face images, GPU, or private stored scores."""
import hashlib
import io
import json

import numpy as np
from PIL import Image
import pytest

from research.btnet_boundary import contract as c
from research.btnet_boundary import pixels, retrieve, metrics, analysis, audit, source, run
from research.btnet_np.allocation import common_boundaries


def test_route_edges_and_aspect():
    assert [c.route(5,w) for w in (6,7,8,14,15,28,29)]==[7,7,14,14,28,28,112]
    assert c.route(15,10)==28
    with pytest.raises(ValueError):
        c.route(0,14)


@pytest.mark.parametrize("path",["test/k/q.jpg","training_set/../x.jpg","training_set/y/bad:stream.jpg",
                                  "training_set/x/y/a.jpg","training_set/dir\\z/ok.jpg", "training_set//x.jpg"])
def test_reject_external_or_test(path):
    with pytest.raises(ValueError):
        c.valid_path(path)


@pytest.mark.parametrize("role",["G","K","U","P","Gd","safety"])
def test_scope_closed(role):
    with pytest.raises(ValueError):
        c.folds([],role,{})
    with pytest.raises(ValueError):
        pixels.decode(b"",{"role":role},14)


def test_identity_folds_and_slots():
    rr=[dict(source_id=i) for i in range(7) for _ in range(i+1)]
    s=dict(salt="synthetic",reserved={"Kd":3},folds=4)
    assert c.folds(rr,"Kd",s)==c.folds(rr[::-1],"Kd",s)
    assert sorted(c.folds(rr,"Kd",s).values())==[-1,-1,-1,0,1,2,3]
    assert c.slots([14,28,28,14,7,14,28],{2:0,5:1},4)==[(2,[(1,0)]),(1,[(0,1)])]
    with pytest.raises(ValueError):
        c.slots([14,7,28],{1:0},2)


@pytest.mark.parametrize("side,route,fmt",[(14,14,"PNG"),(14,28,"JPEG"),(15,14,"JPEG"),(15,28,"PNG")])
def test_boundary_from_original_once(side,route,fmt):
    buf=io.BytesIO()
    im=Image.fromarray(np.arange(side*9*3,dtype=np.uint8).reshape(side,9,3))
    im.save(buf,format=fmt)
    data=buf.getvalue()
    row=dict(role="Kd",width=9,height=side,sha256=hashlib.sha256(data).hexdigest(),
             container=fmt,branch=14 if side==14 else 28)
    x=pixels.decode(data,row,route)
    with Image.open(io.BytesIO(data)) as src:
        a=src.resize((route,route),Image.Resampling.BICUBIC)
        check=np.array(a,dtype=np.float32).transpose(2,0,1)
        assert np.array_equal(x,(check/255-.5)/.5)
    for wrong in [dict(height=13),dict(width=11),dict(branch=112),dict(sha256="X")]:
        with pytest.raises(ValueError):
            pixels.decode(data,{**row,**wrong},route)


def test_numeric_gate():
    x=np.ones((2,512),dtype="<f4")
    assert pixels.synthetic_agreement(x.tobytes().hex(),x.tobytes(),1e-4)["relative_l2"]==0
    for bad in [x*0,x*2,x*np.nan]:
        with pytest.raises(ValueError):
            pixels.synthetic_agreement(x.tobytes().hex(),bad.tobytes(),1e-4)
    for bad in [x*0,x*np.inf,x.astype(float)]:
        with pytest.raises(ValueError):
            retrieve.distances(x,bad)
    assert np.allclose(retrieve.distances(x*2,x)[0],1)


def test_tie_at_rank20():
    scores=np.ones((2,25),dtype=np.float32)
    scores[:,:3]=1.2
    s,r,m,i=retrieve.ranked(scores,np.array([19,20]))
    assert (r==[20,21]).all() and (s==1).all() and (i==0).all() and (s<m).all()
    assert not retrieve.ranked(scores,None)[1].any()
    scores[1,0]=np.nan
    with pytest.raises(ValueError):
        retrieve.ranked(scores,None)


def test_reject_duplicate_implicit_run_and_dirty_run(tmp_path):
    with pytest.raises(ValueError):
        c.outdir("btnet_boundary_dev_../../escape")
    launch=tmp_path/"fake"
    launch.mkdir()
    f=launch/"a.json"
    sig=c.write(f,{"n":0})
    assert c.pin(f,sig)==f
    with pytest.raises(FileExistsError):
        c.write(f,{"n":2})
    with pytest.raises(ValueError):
        run.review(launch,"prepare",{},True)
    with pytest.raises(ValueError):
        source.save(launch/"test.npz",arr=np.array([object()]))


def test_native_preserves_axes():
    a=np.arange(2*14*2*13).reshape(2,14,2,13)
    side=np.array([14,15]*6+[14])
    expected=np.stack([a[:,:,px-14,j] for j,px in enumerate(side)],axis=-1)
    assert np.array_equal(analysis.native(a,side),expected)


def test_tie_safe_budget_with_missing_clusters():
    rng=np.random.default_rng(9124)
    for _ in range(70):
        vals=rng.integers(-5,12,(2,27)).astype(float)
        weights=rng.integers(0,5,27)
        for cap in [0,1,7,weights.sum()-1]:
            n,limits=metrics.two_thresholds(vals,weights,cap)
            expanded=np.repeat(vals,weights,axis=1)
            num,cuts=common_boundaries(list(expanded),cap)
            assert n==num and np.array_equal(cuts,limits)
            choices=[set(int((v>t).sum()) for t in v) for v in expanded]
            assert n==max(choices[0]&choices[1]&set(range(cap+1)))


def test_empty_stratum_must_stop():
    info=dict(identity=np.array([0,0,1,0,1,2]),side=np.array([14,14,14,15,15,15]))
    boot=dict(reps=40,seed_Kd=0,paired_Kd=2)
    with pytest.raises(ValueError,match="empty bootstrap arm"):
        metrics.Population(info,boot,"Kd")


def test_population_and_id_weights():
    info=dict(identity=np.array([0,0,1,0,1,2,3,4,5,3,4,5]),side=np.array([14,14,14,15,15,15,14,14,14,15,15,15]))
    boot=dict(reps=40,seed_Kd=0,paired_Kd=2)
    p=metrics.Population(info,boot,"Kd")
    val=np.array([[0.,0.,1.,2.,1.,3.,1.,1.,1.,2.,1.,3.],[1.,1.,0.,1.,1.,9.,0.,0.,0.,0.,2.,1.]])
    a,b=p.decompose({},val)
    assert b["ids"]==5 and a["ids"]==6
    assert np.isclose(a["m14_14"],4/6) and np.isclose(b["m14_14"],4/5)
    assert b["m15_14"]==9/5
    for row in a,b:
        audit.decomp_check(row,val,info)
        assert np.isclose(row["natural"],row["route"]+row["size"])
        assert np.isclose(row["interaction"],row["route_at15"]-row["route_at14"])
    with pytest.raises(ValueError):
        audit.decomp_check({**a,"route":18},val,info)


def test_failure_decomposition_and_changes():
    info=dict(identity=np.array([0,1,0,1]),side=np.array([14,14,15,15]))
    p=metrics.Population(info,dict(reps=12,seed_Kd=3,paired_Kd=2),"Kd")
    k=np.array([[1,0,0,0],[0,1,0,0]],bool)
    u=np.array([[1,0,0,1],[0,0,0,1]],bool)
    r=np.array([[20,21,21,20],[1,1,21,2]])
    out=metrics.summarize(0,dict(target=1),{"Kd":p,"fit":p},k,u,r)
    assert (out["tp_added"],out["tp_removed"],out["delta_tp"])==(1,1,0)
    assert (out["rank_fail14"],out["threshold_fail28"],out["fp_budget"])==(1,1,0)
    assert not out["met14"] and out["met28"]
    k[0,1]=True
    with pytest.raises(ValueError):
        metrics.summarize(0,dict(target=1),{"Kd":p,"fit":p},k,u,r)


def test_bootstrap_replay():
    rng=np.random.default_rng(6)
    k=rng.normal(size=(2,50))
    u=rng.normal(size=(2,130))
    r=rng.integers(1,27,size=k.shape)
    inp=(k,u,r,np.arange(50)%8,np.arange(130)%11,{"reps":64,"seed_Kd":99,"seed_fit":101},14,1)
    report,a=metrics.matched_redraw(*inp)
    assert np.array_equal(a,metrics.matched_redraw(*inp)[1])
    assert (a[:,2]>=a[:,3]).all() and report["draws"]==64
    assert np.all(a[:,2]==a[:,1]//100)

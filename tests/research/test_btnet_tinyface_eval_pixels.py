"""Synthetic pixel boundary and output-gate tests."""
import io
import hashlib
import numpy as np
import pytest
from PIL import Image
from research.btnet_tinyface_eval import pixels as px, contract as c


def fixture(w=15):
    a=io.BytesIO()
    Image.new("RGB",(w,4),(144,22,53)).save(a,format="JPEG")
    raw=a.getvalue()
    return raw,["tinyface/Testing_Set/Gallery_Match/proxy.jpg",hashlib.sha256(raw).hexdigest(),w,4,c.route(w,4),3]


@pytest.mark.parametrize("w",[5,7,8,14,15,28,29,33])
def test_preprocess(w):
    raw,row=fixture(w)
    r=row[4]
    assert px.preprocess(raw,row,2,r,True).shape==(3,r,r)


@pytest.mark.parametrize("inj",["hash","file","route","role","id","size","digest","copy","index"])
def test_reject(inj):
    raw,row=fixture()
    i=0
    if inj=="hash":row[1]="a"*64
    if inj=="route":row[4]=7
    if inj=="file":row[0]+="/photo.jpg"
    if inj=="role":row[0]=row[0].replace("Testing_Set","Training_Set")
    if inj=="size":row[2]+=1
    if inj=="digest":raw+=b"x"
    if inj=="id":row[5]=-100
    if inj=="copy":i=c.M
    if inj=="index":i=c.N
    with pytest.raises(ValueError):px.preprocess(raw,row,i,28)


def test_reference_gate():
    x=np.ones((2,512))
    assert px.compare(x,x,1.e-4)["unit_l2"]==0
    for y in [np.zeros_like(x),x*1.1, x*-1, x*np.nan,x[:,1:]]:
        with pytest.raises(ValueError):px.compare(x,y,1.e-4)

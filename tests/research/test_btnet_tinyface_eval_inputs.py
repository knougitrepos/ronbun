"""Tiny anonymous arrays only. No dataset or checkpoint reads."""
from copy import deepcopy
import io

import numpy as np
from PIL import Image
import pytest

from research.btnet_tinyface_eval import contract as c
from research.btnet_tinyface_eval.preflight import dual_pairs, jpg_header, valid_name


def sample():
    cells=np.empty((3,1),dtype=object)
    for i in range(3):
        cells[i,0]=np.asarray([f"sample{i}.jpg"])
    stored={"gallery_ids":np.array([[1],[2],[2]],dtype=np.uint16),"gallery_set":cells}
    restored=deepcopy(stored)
    restored["gallery_ids"]=restored["gallery_ids"].astype(np.float64)
    rows=[(f"sample{i}.jpg",v)for i,v in enumerate((1,2,2))]
    return stored,restored,rows,c.stream_hash(rows)


def test_stored_unsigned_vs_matlab_double():
    s,r,pairs,h=sample()
    assert s["gallery_ids"].dtype!=np.float64
    assert dual_pairs(s,r,"gallery",3,h)==pairs


@pytest.mark.parametrize("damage",["wrong_dtype","nan","fraction","reserved","overflow","inf","complex","permute_both",
                                   "permute_one","wrong_shape","repeat_name","empty","traversal","length","wrong_hash"])
def test_no_unverified_coercion(damage):
    s,r,_,h=sample()
    k,t="gallery_ids","gallery_set"
    if damage=="wrong_dtype":s[k]=s[k].astype(np.float32)
    if damage=="nan":r[k][1]=np.nan
    if damage=="fraction":r[k][1]=2.5
    if damage=="reserved":r[k][1]=-100
    if damage=="overflow":r[k][1]=2**53
    if damage=="inf":r[k][1]=np.inf
    if damage=="complex":s[k]=s[k].astype(np.complex128)
    if damage=="permute_both":
        for o in [s,r]:
            o[k]=o[k][::-1];o[t]=o[t][::-1]
    if damage=="permute_one":r[k]=r[k][::-1]
    if damage=="wrong_shape":s[k]=s[k].T
    if damage=="repeat_name":s[t][1,0]=s[t][0,0]
    if damage=="empty":s[t][1,0]=np.array([""])
    if damage=="traversal":
        for o in [s,r]:o[t][0,0]=np.array(["../not.jpg"])
    if damage=="length":r[t]=r[t][:-1]
    if damage=="wrong_hash":h="0"*64
    with pytest.raises(ValueError):dual_pairs(s,r,"gallery",3,h)


@pytest.mark.parametrize("s,b",[(2,7),(7,7),(8,14),(14,14),(15,28),(28,28),(29,112),(145,112)])
@pytest.mark.parametrize("mode,count",[("RGB",3),("L",1)])
def test_jpeg_and_routing(s,b,mode,count):
    out=io.BytesIO()
    Image.new(mode,(s,2)).save(out,format="JPEG")
    assert jpg_header(out.getvalue())==(s,2,count)
    assert c.route(s,2)==c.route(2,s)==b


@pytest.mark.parametrize("name",["../x.jpg","a\\b.jpg","x:y.jpg","a.png",""])
def test_names(name):
    assert not valid_name(name)

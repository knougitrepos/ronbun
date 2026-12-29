"""Run a miniature version of the complete prespecified matrix without frozen observations."""
import numpy as np
import pytest
from research.btnet_transfer7_post import stats as s,finish as f
from research.btnet_transfer7 import common as d

@pytest.mark.parametrize('name',['inputs','fixed','matched','summaries'])
def test_reentry_blocked(name):
    with pytest.raises(ValueError):f.parse([name,'a'*64])
def test_exact_change():
    assert f.equivalence()
    assert f.parse([])is None
def test_counts():
    count=[sum(len(s.pairs(k,p)) for k in d.KEYS if k.split('_')[1]==q for p in ('B','A'))for q in d.PFS]
    assert count==[108,96,108,96]
    assert sum(count[1:])==2*4*3*4*3+2*2*3
def test_panel_in_memory_only(monkeypatch):
    nu,nk=24,20
    monkeypatch.setattr(s,'NU',nu);monkeypatch.setattr(s,'NK',nk)
    monkeypatch.setattr(s,'mapping',lambda:dict(bu=np.tile(s.ROUTES,nu//4),bk=np.tile(s.ROUTES,nk//4),gid=np.arange(nk)%5))
    monkeypatch.setattr(s,'cluster_weights',lambda *args:np.ones((3,5)))
    monkeypatch.setattr(s,'log',lambda *args:None)
    def synthetic(key,p):
        return dict(fp=np.zeros((len(d.order(key,p)),nu),bool),tp=np.zeros((len(d.order(key,p)),nk),bool))
    monkeypatch.setattr(s,'decisions',synthetic)
    def zero(path):
        branches=['ALL']if path.name=='counts.csv'else [str(v)for v in d.ROUTES]
        return [dict(**d.cond(k,*mg),protocol=pr,branch=b,n_u=nu if b=='ALL'else nu//4,fp=0)
           for k in d.KEYS for pr in 'AB' for mg in d.order(k,pr)for b in branches]
    monkeypatch.setattr(s,'rows',zero)
    a,b,p,br,ch,di=s.panel_rows(dict(statistics=dict(seedK=1,seedU=2,replicates=3)))
    assert list(map(len,[a,b,p,br,ch,di]))==[776,3104,408,1632,580,300]
    assert all(d['delta_fp']==d['delta_tp']==0 for d in di)
    assert len([d for d in di if d['left']=='selective' or d['right']=='selective' or
       d['left_guard']=='selective' or d['right_guard']=='selective'])==12

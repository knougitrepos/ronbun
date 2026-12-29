"""No search data or prior outcomes are loaded by these tests."""
import itertools
import pytest
import numpy as np
from research.btnet_frozen_dev import common as d, metrics as m, ledger as l, audit
from research.btnet_frozen_dev.run import compute
from research.btnet_np.allocation import Queries
from research.btnet_np import guard as g

def test_contract():
    x=d.settings()
    assert x['primary']==['FT','PQ64','FBCC']
    assert x['adoption']['minimum_retention_fraction']==[99,100]
    assert x['roles']['fit']==[744,33754] and x['roles']['validation_fit']==[248,12221]
    assert not x['reserve'] and x['validation_passes']==1
    assert d.SCORES['validation'].isdisjoint(d.ALLOWED['freeze']|d.ALLOWED['audit'])
    assert d.SCORES['safety'].isdisjoint(d.ALLOWED['evaluate']|d.ALLOWED['audit'])
    assert len(d.SCORES['validation'])==12

@pytest.mark.parametrize('stage',['freeze','evaluate','audit'])
def test_access(stage):
    io=d.IO(stage)
    for name in ('private/validation_FT_Kd_features.npz','private/safety_Parent_safety_Origin.npz',
           'private/decision_B_FT_PQ64_1_cluster95.npz','summary/partition.csv','summary/B_conditions.csv'):
        assert io.accept(d.N/name)==(name in d.ALLOWED[stage])
        assert not io.accept(d.N/name,True)
    assert not io.accept(d.N/'private/validation_FT_Kd_features.npz.extra')
    assert not io.accept(d.N/'../official/K.npz')
    assert not io.accept(d.H/'photo.jpg')
    assert not io.accept(d.H/'foo.txt',True)
    assert io.accept(d.V/'checks/decision.json',True)
    with pytest.raises(PermissionError):io.hook('socket.connect',())
    with pytest.raises(PermissionError):io.hook('subprocess.Popen',())

def test_lock(tmp_path):
    p=tmp_path/'one'
    d.write(p,dict(n=1))
    with pytest.raises(FileExistsError):d.write(p,dict(n=2))
    assert d.read(p)==dict(n=1)
    io=d.IO('evaluate')
    path=d.N/'private/validation_FT_Kd_features.npz'
    io.hook('open',(path,'r',0))
    with pytest.raises(PermissionError):io.hook('open',(path,'r',0))

@pytest.mark.parametrize('ef,cf,et,ct,go',[(123,122,100,99,True),(122,122,100,100,False),
       (123,123,101,100,False),(124,0,99,98,False),(130,121,200,197,False),
       (350,0,0,0,False),(140,0,30,0,False),(127,122,101,100,True)])
def test_precommitted_gate(ef,cf,et,ct,go):
    base=dict(n_u=12221,n_k=20563,finite_threshold=True)
    old=dict(base,fp=ef,tp=et)
    new=dict(base,fp=cf,tp=ct)
    ans=m.decision(new,old)
    assert (ans['result']=='SUPPORT_REPLACEMENT')==go and ans['tp_loss_allowed']==et//100
    assert ans['min_tp']==et-et//100
    assert m.decision({**new,'finite_threshold':False},old)['result']=='NOT_ADOPTED'

def test_inclusive_rank_ties():
    yes=Queries(None,None,None,None,np.array([1,20,21,0,3000]),{},None).eligible
    v=np.array([.5,.5,.5,.49,.6])
    z=m.events(v,v,yes,.5)
    assert z['k'].tolist()==[True,True,False,False,False]
    assert z['u'].tolist()==[True,True,True,False,True]
    assert z['kt'].sum()==2 and z['ut'].sum()==3
    for value in (float('inf'),float('nan'),-.1):
        with pytest.raises(ValueError):m.events(v,v,yes,value)

@pytest.mark.parametrize('mode',['distinct','identical','tied','negative','one_cluster','zero_limit'])
def test_caps(mode):
    r=np.arange(1000,dtype=float)/1000
    if mode=='identical':r[:]=1
    if mode=='tied':r[-12:]=.999
    if mode=='negative':r-=2
    ids=np.arange(1000)%100
    if mode=='one_cluster':ids[-100:]=0
    boot=g.draws(ids,200,11)
    ic=0 if mode=='zero_limit' else g.iid_cap(len(r),1)
    ref=g.offsets(r,1,*boot,ic)
    z,dg=m.safety_one(r,boot,ic,ref)
    assert z['empirical']['fp']<=10 and z['cluster95']['fp']<=z['empirical']['fp']
    assert z['cluster95']['boot_pass']>=190
    if mode in ('identical','negative','tied'):assert z['empirical']['fp']==0
    if mode in ('identical','tied'):assert dg['empirical']['tie_straddles_limit']
    if mode=='negative':assert z['empirical']['offset']==0.
    ref['empirical']['fp']+=1
    with pytest.raises(ValueError):m.safety_one(r,boot,ic,ref)

def test_membership():
    cfg=dict(roles=dict(fit=[5,6],validation_fit=[1,2],inner_fit=[4,4]))
    x={'index':np.arange(6,dtype=np.int32),'source':np.arange(6,dtype=np.int32),
       'identity':np.array([0,0,1,2,3,4],np.int32),'fold':np.array([-1,-1,0,1,2,3],np.int8),
       'branch':np.array([7,14,14,28,28,112],np.int32),'group':np.array([0,0,0,1,1,2],np.int8),
       'log2_res':np.log2([7,8,14,15,28,29])}
    l.unique_partition(x,'fit',cfg)
    for key in x:
        wrong=x[key].copy()
        if key in ['index','source','identity','branch','group','fold']:wrong[1]=wrong[3]
        else:wrong[1]=np.nan
        with pytest.raises(ValueError):l.unique_partition({**x,key:wrong},'fit',cfg)
    y=dict(score=np.array([.3,-.5],np.float32),rank=np.array([0,1],np.int16),index=x['index'][:2])
    xx={k:v[:2] for k,v in x.items()}
    for role in ['fit','Kd']:
        with pytest.raises(ValueError):l.as_queries(xx,y,'Origin',role)

def test_guard_invalid_scores():
    x=dict(index=np.arange(3,dtype=np.int32),identity=np.arange(3),group=np.arange(3),
        fold=np.zeros(3),fiqa_score=np.ones(3),raw_norm=np.ones(3),log2_res=np.ones(3))
    ref=dict(index=x['index'],rank=np.array([1,20,3000],np.int16),score=np.array([-.1,-.3,0.],np.float32))
    z=l.as_queries(x,ref,'PQ64','Kd')
    assert z.eligible.tolist()==[True,True,False]
    for bad in [dict(index=x['index'][::-1]),dict(score=-ref['score']),dict(score=np.ones(3)),
                dict(rank=np.array([1,20,3001],np.int16))]:
        with pytest.raises(ValueError):l.as_queries(x,{**ref,**bad},'PQ64','Kd')

def test_np_only_on_c():
    b=dict(shape={name:dict(value=.25) for name in d.METHODS[:-1]},shift=[.1,0,-.04],shrink=.5)
    q=Queries(None,np.arange(3),None,np.ones(3)*.25,None,None,None)
    z=m.residuals(b,q)
    assert np.array_equal(z['NP-C'],np.array([-.05,0.,.02]))
    assert all((z[j]==0).all() for j in d.METHODS[:-1])

def test_full_synthetic_once(tmp_path):
    cfg=d.settings()
    ids={'fit':(248,12221),'Kd':(1000,20563)}
    rosters={}
    q={}
    rng=np.random.default_rng(901)
    for role,(mids,n) in ids.items():
        ident=np.arange(n)%mids
        groups=np.arange(n)%3
        rosters[role]={'branch':np.take([14,28,112],groups)}
        for f,pf in itertools.product(d.FAMS,d.PFS):
            score=rng.normal(-.6 if role=='Kd' else -.93,.1,n)
            q[f,pf,role]=Queries(ident,groups,-np.ones(n),score,
                 rng.integers(1,40,n) if role=='Kd' else np.zeros(n),{},np.arange(n))
    base=dict(shape={name:dict(value=-.7) for name in d.METHODS[:-1]},shift=[.04,0,-.04],shrink=.25)
    blocks={}
    saf=[]
    for f,pf in itertools.product(d.FAMS,d.PFS):
        x=f+'_'+pf+'_1'
        gs={}
        hs={}
        for method in d.METHODS:
            gs[method]={}
            hs[method]={}
            for guard in d.GUARDS:
                off=0. if guard=='empirical' else .015
                opt=dict(offset=off,limit=100 if off==0 else 88,fp=80,boot_pass=1988)
                gs[method][guard]=opt
                hs[method][guard]=m.rule_hash(x,base,method,guard,opt)
                saf.append(dict(opt,rule_sha256=hs[method][guard]))
        blocks[x]=dict(base=base,guards=gs,hashes=hs)
    conditions,branches,guards,other,decision,archive=compute(cfg,q,rosters,blocks)
    def csvround(name,t):
        d.table(tmp_path/name,t)
        return d.rows(tmp_path/name)
    cond=csvround('conditions',conditions)
    keys,ev=audit.check_rows(cfg,cond,archive,csvround('safety',saf),csvround('branch',branches),
                             csvround('guards',guards),csvround('other',other))
    assert len(keys)==48 and ev['u'].shape==(48,12221) and len(other)==32 and len(guards)==24
    assert not decision['official'] and decision['reserve']=='NOT_ADOPTED'
    archive['u'][0,-1]|=1
    with pytest.raises(ValueError):audit.unpack(archive,'u',12221)

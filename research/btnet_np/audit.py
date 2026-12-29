"""Post hoc verification only. No threshold refitting or model selection."""
import numpy as np
from .contract import read, csvrows, load, require, write, sha
from .allocation import queries, apply_all, budget, key
from .evaluate import PAIRS
from .guard import iid_cap


def verify(run,cfg):
    path=run/"summary"
    rules=read(run/"rules/selected.json")
    guards=read(run/"rules/frozen.json")
    totals={}
    for mode in ("B","A"):
        data=csvrows(path/f"{mode}_conditions.csv")
        gs=cfg["guards"] if mode=="B" else ["matched"]
        idx={(r["family"],r["profile"],int(r["target"]),r["guard"],r["method"]):r for r in data}
        require(len(idx)==len(data)==448*len(gs),"coverage")
        checked=0
        for fam in cfg["family"]:
            for t in cfg["target_pct"]:
                common=set()
                for pf in cfg["profile"]:
                    block=key(fam,pf,t)
                    k=queries(run,"validation",fam,pf,"Kd")
                    u=queries(run,"validation",fam,pf,"fit")
                    res=load(run/"private"/f"margins_{block}.npz")
                    if mode=="B":
                        for role,q in (("k",k),("u",u)):
                            predictions=apply_all(rules[block],q)
                            require(np.array_equal(res[role],np.stack([predictions[m] for m in cfg["methods"]])),"frozen replay")
                    for guard in gs:
                        masks=load(run/"private"/f"decision_{mode}_{block}_{guard}.npz")
                        for j,name in enumerate(cfg["methods"]):
                            r=idx[fam,pf,t,guard,name]
                            cut=float(r["offset"])
                            a=np.unpackbits(masks["k"][j],count=len(k)).astype(bool)
                            b=np.unpackbits(masks["u"][j],count=len(u)).astype(bool)
                            require(np.array_equal(a,(k.rank<=20)&(res["k"][j]>=cut)) and
                                    np.array_equal(b,res["u"][j]>=cut),"mask")
                            require(a.sum()==int(r["tp"]) and b.sum()==int(r["fp"]) and
                                    int(r["tp"])+int(r["threshold_fail"])+int(r["rank_fail"])==len(k)
                                    and int(r["rank_fail"])==(k.rank>20).sum(),"count")
                            require(float(r["tpir_pct"])==100*int(a.sum())/len(k) and
                                    float(r["fpir_pct"])==100*int(b.sum())/len(u)
                                    and r["target_met"]==str(100*b.sum()<=t*len(u)),"rate")
                            if mode=="B":
                                require(cut==guards[block][name][guard]["offset"],"guard")
                            else:
                                common.add(int(b.sum()))
                                require(int(b.sum())<=budget(len(u),t) and
                                        cut==np.nextafter(np.max(res["u"][j][~b]),np.inf),"matched")
                            checked+=1
                if mode=="A":require(len(common)==1,"unmatched")
        contrasts=csvrows(path/f"{mode}_contrasts.csv")
        require(len(contrasts)==32*len(gs)*len(PAIRS),"pairs")
        for r in contrasts:
            tag=(r["family"],r["profile"],int(r["target"]),r["guard"])
            x,y=idx[(*tag,r["method"])],idx[(*tag,r["reference"])]
            require(int(x["tp"])-int(y["tp"])==int(r["delta_tp"])==int(r["gained"])-int(r["lost"])
                and int(x["fp"])-int(y["fp"])==int(r["delta_fp"]),"paired totals")
        totals[mode]=dict(cells=checked,contrasts=len(contrasts))
    safe=csvrows(path/"safety.csv")
    require(len(safe)==1344 and all(int(s["fp"])<=int(s["limit"])<=int(s["nominal"]) and
        (s["guard"]!="cluster95" or int(s["boot_pass"])>=1900) for s in safe),"safety")
    counts={t:iid_cap(10929,t) for t in cfg["target_pct"]}
    return dict(checked=totals,independent_count_replay=True,safety_checks=len(safe),iid_limits=counts,official=False)

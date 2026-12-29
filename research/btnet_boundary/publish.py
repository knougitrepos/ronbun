"""Export only identity-free aggregate tables. Raw data and model objects stay local."""
from __future__ import annotations

from pathlib import Path
import zipfile
from . import contract as c
from .contract import need,read,rows,table,sha,write


def bundle(run,name,members):
    need(len(set(members))==len(members) and all(x==Path(x).name and x.endswith((".md",".json",".csv"))
          and (run/"summary"/x).is_file() for x in members),"aggregate allowlist")
    base=run/"summary"
    path=base/name
    with zipfile.ZipFile(path,"x",compression=zipfile.ZIP_DEFLATED,compresslevel=7) as z:
        for item in members:
            z.write(base/item,item)
    with zipfile.ZipFile(path) as z:
        need(z.namelist()==members and z.testzip() is None and
             all(z.read(s)==(base/s).read_bytes() for s in members),"summary packaging mismatch")
        size=sum(i.file_size for i in z.infolist())
    return dict(files=len(members),members=members,compressed_bytes=path.stat().st_size,
                expanded_bytes=size,rough_tokens=(size+2)//3,sha256=sha(path))


def publish(run,cfg):
    s=run/"summary"
    receipt=read(run/"checks/audit.json")
    need(receipt["status"]=="PASS" and receipt["result"]["paired_rows"]==6272,"audit before publish")
    for name,src in [("HOW_TO_READ.md",c.HERE/"HOW_TO_READ.md"),("config.json",c.CONF)]:
        with (s/name).open("xb") as f:
            f.write(src.read_bytes())
        c.pin(s/name,c.sha(src))
    fixed=rows(s/"fixed.csv")
    diag=rows(s/"matched.csv")
    contrasts=rows(s/"decomposition.csv")
    def head(x):
        return x["target"]=="1" and x["profile"]=="PQ64" and x["method"]=="Global-safe"
    need([x for x in fixed if head(x) and x["policy"]=="fixed_item" and x["guard"]=="cluster95"]
         ==rows(s/"primary.csv"),"primary extraction")
    core=[x for x in contrasts if x["profile"]=="PQ64" and
          ((x["method"]=="Global-safe" and x["policy"]=="fixed_item") or x["metric"]=="rank20_pct")]
    columns=("family","role","metric","weighting","ids","n14","n15","m14_14","m14_28","m15_14","m15_28",
             *[k+suffix for k in ("route_at14","route_at15","natural","route","size","interaction")
               for suffix in ("","_lo","_hi")])
    need(len(core)==12 and len(diag)==896 and len(fixed)==5376 and len(contrasts)==984,"summary sizes")
    table(s/"primary_effects.csv",[{k:x[k] for k in columns} for x in core])
    d=[x for x in diag if head(x)]
    need(len(d)==4,"paired primary")
    table(s/"primary_matched.csv",d)
    br=[read(run/"checks"/(p+".gpu.json")) for p in c.PHASES[1:5]]
    checks=[v for p in c.PHASES[1:5] for v in read(run/"checks"/(p+".json"))["result"]["comparison"]]
    need(len(checks)==8 and sum(x["n"] for x in checks)==6592,"natural path")
    table(s/"native_embeddings.csv",checks)
    table(s/"execution.csv",[dict(case=v["case"],inputs=v["actual_inputs"],batches=v["actual_batches"],
                     pads=v["pads"],member_sha=v["member"],tensors=v["cpu"]["tensors"],
                     relative_l2=v["synthetic"]["relative_l2"],unit_l2=v["synthetic"]["unit_l2"],
                     peak_reserved_bytes=v["peak_reserved"],gpu_seconds=v["gpu_ms"]/1000,
                     decode_s=v["decode_s"],wsl_s=v["elapsed"]) for v in br])
    info=dict(run_id=run.name,source=cfg["ground"],config_sha256=c.CONF_HASH,protocol_sha256=c.PLAN_HASH,
              stage1_manifest=cfg["pins"]["np_manifest"],rules=cfg["pins"]["frozen"],gate0_sha256=cfg["pins"]["gate0"],
              input_index_sha256=sha(run/"checks/input_hashes.json"),source_map_sha256=sha(run/"checks/scope.json"),
              result_through_audit="PASS",raw_kept=receipt["keep_raw_results"],failures=0,
              audit=receipt["result"],development_only=True,official_images=0,new_fit=False,formal_fpir_guarantee=False,
              population=3296,real_outputs=sum(x["actual_inputs"] for x in br),matched_pairs=len(diag),
              fixed_pairs=len(fixed),bootstrap_contrasts=len(contrasts),primary=cfg["experiment"]["primary"],
              institution_verified=False,authority="Local academic use only. No redistribution.",
              complete_only_with="Check run_manifest.json status and COMPLETED at the run root.")
    write(s/"overview.json",info)
    brief=["HOW_TO_READ.md","overview.json","population.csv","primary.csv","primary_effects.csv",
           "primary_matched.csv","matched_redraw.csv","geometry.csv","ranks.csv","native_embeddings.csv"]
    packages={"brief.zip":bundle(run,"brief.zip",brief)}
    for fam in cfg["experiment"]["family"]:
        for pf in cfg["experiment"]["profile"]:
            name=f"{fam}_{pf}"
            def relevant(q):
                return q["family"]==fam and q["profile"]==pf
            group=[]
            for title,data,n in (("fixed",fixed,672),("matched",diag,112),("decomposition",contrasts,126 if pf=="Origin" else 122)):
                choice=[x for x in data if relevant(x)]
                need(len(choice)==n,"all methods per model/profile")
                fn=f"{name}_{title}.csv"
                table(s/fn,choice)
                need(rows(s/fn)==choice,"subset verification")
                group.append(fn)
            packages[name+".zip"]=bundle(run,name+".zip",["HOW_TO_READ.md","overview.json","population.csv",*group])
    full=["config.json","HOW_TO_READ.md","overview.json"]+[q+".csv" for q in
         ("population","primary","primary_matched","primary_effects","geometry","native_embeddings","execution",
          "retrieval","scores","ranks","fixed","matched","decomposition","natural_B","natural_A","matched_redraw","norm_policy")]
    packages["aggregates.zip"]=bundle(run,"aggregates.zip",full)
    write(s/"packages.json",dict(recommended_order=["brief.zip","per family/profile if needed","aggregates.zip for local analysis"],
            estimate="ceil(expanded UTF-8 bytes / 3), tokenizer and CSV density dependent",packages=packages))
    return dict(summary_packages=len(packages),primary=4,paired=6272,aggregate_only=True,
                brief=packages["brief.zip"],full=packages["aggregates.zip"])

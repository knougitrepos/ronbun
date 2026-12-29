"""Use the pinned transfer validation in all four resolutions. The 112-pixel case has 475 keys."""
import sys
import importlib.util
from pathlib import Path
if __package__:
    from . import contract as c
else:
    import contract as c

def trust(cfg,fam,r):
    pins=cfg["pins"]
    current=c.get(c.pin(c.TR/"07_stage2_final.json",pins["transfer"]))
    info=c.get(c.pin(c.TR/"06_stage2_summary_02.json",pins["summary"]))
    c.need(current["g2_gpu_transfer_technical_ready"] and current["cases_verified"]==8
           and current["classifier_members_opened"]==0 and current["summary_sha256"]==pins["summary"],
           "missing trusted transfer")
    c.pin(c.TR/"transfer_policy.py",pins["transfer_policy"])
    for file,d in info["own_scripts"].items():
        c.pin(c.TR/file,d)
    name,=[s for s in info["case_receipts"] if s.endswith(f"_{fam}_{r}.json")]
    expected=c.get(c.pin(c.TR/name,info["case_receipts"][name]))
    c.need(expected["case"]==[fam,r] and expected["tensor_count"]==(475 if r==112 else 469) and
           expected["classifier_members_opened"]==0 and expected["gpu_repeat_bit_exact"],"wrong G2 case")
    c.pin(c.SUP/"survface_fr_20261222_v1/BTNet_source.zip",pins["official_backbone_zip"])
    c.pin((c.BASE/"research/btnet_campaign/wsl_gpu_runner.py"),pins["wsl_runner"])
    sys.path.insert(0,str(c.TR))
    import transfer_policy as tp
    upstream=tp.check_upstream_pins()
    roots=tp.ensure_wsl_roots()
    verified=tp.check_runtime_and_drivers()
    c.need(verified==info["runtime"],"runtime or driver changed")
    sys.path.insert(0,str(tp.G1_BASE))
    import static_check as sc
    c.pin(Path(sc.__file__),tp.UPSTREAM_PINS[tp.G1_BASE.name+"/static_check.py"])
    arch=tp.read_json(tp.G1_BASE/"static.json")["pins"][fam]
    checked=sc.verify_outer(arch)
    c.need(not checked.is_symlink() and list(tp.load_trusted_binding((fam,r)))==expected["binding"],"member binding")
    spec=importlib.util.spec_from_file_location("locked_stream",(c.BASE/"research/btnet_campaign/wsl_gpu_runner.py"))
    runner=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(runner)
    runner.ensure_cpu_root_ready()
    runner.ensure_campaign_gpu_root()
    c.need("torch" not in sys.modules, "supervisor torch")
    return runner,expected,dict(roots=roots,driver=verified,upstream=len(upstream),archive=arch["sha256"],
                                member=expected["member_sha256"],member_size=expected["member_size"])


def check_cpu(meta,audit,expected,binding):
    c.need(list(binding)==expected["binding"] and meta["tensor_count"]==expected["tensor_count"] and
           meta["bit_exact_cpu"] and meta["state_restored_equal"] and meta["external_weights"]==1 and
           all(meta[k]==expected[k] for k in ("frame_sha256","per_key_root","input_sha256",
               "cpu_raw_sha256","cpu_converted_sha256","total_bytes")), "G2 data-only handoff mismatch")
    usage=audit["end_audit"]["resource_usage"]
    c.need(audit["end_audit"]["limits_rechecked"]==audit["isolation"]["sealed"]
           and usage["peak_kib"]<4*1024**2 and not audit["watcher_alive"] and audit["returncode"]==0,
           "isolated CPU post-check")
    return dict(tensors=expected["tensor_count"],frame=meta["frame_sha256"],per_key=meta["per_key_root"],
                cpu_output_sha256=meta["cpu_raw_sha256"],sealed_ok=True,peak_kib=usage["peak_kib"],
                elapsed=audit["elapsed_s"],torch="2.16.0+cpu",weights_only=True)



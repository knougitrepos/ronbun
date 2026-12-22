"""Tabulate verified counts, issue the four printable Table I sheets, and audit the delivery."""
from itertools import product
from pathlib import Path
from tempfile import TemporaryDirectory
import csv
import shutil
import subprocess

from research.experiments.facex_inputs import write_json
from research.experiments.facex_table1_closed import HEADS, MS, read, require, sha256_file
from research.experiments.facex_table1_reuse import (
    CONST, FBCC, METHODS, N, PAPER, PROFILES, TARGETS, U, index, table, target, validate_rate,
)

LABELS = dict(arcface="ArcFace", cosface="CosFace", magface="MagFace", adaface="AdaFace")
CLOSED = (("tinyface", "wo"), ("tinyface", "with"), *(("scface", k) for k in ("d1", "d2", "d3", "avg")))
COLUMNS = ("tiny_wo", "tiny_with", "sc_d1", "sc_d2", "sc_d3", "sc_avg",
           "surv_20", "surv_10", "surv_5", "surv_1")
NAMES = ("w/o", "w/", "d1", "d2", "d3", "Avg.", "20%", "10%", "5%", "1%")
ALL = (0, *MS)
PAGES = ("통합 압축 성능", "고정 임계값의 실제 FPIR", "AdaFace 보강 실험", "저장 비용과 원본 검증")
GUIDE = Path(__file__).with_name("facex_table1_pq_GUIDE.md")


def save(path, records):
    keys = list(dict.fromkeys(k for row in records for k in row))
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=keys)
        writer.writeheader()
        writer.writerows(records)
    require(table(path) == [{k: "" if r.get(k) is None else str(r[k]) for k in keys} for r in records],
            f"CSV readback mismatch in {path.name}")


def paired_iso(rows):
    src = index(rows, ("fit", "head", "m", "target_pct", "method"))
    out = []
    for (fit, head, m, pct, method), base in src.items():
        if method != CONST:
            continue
        fbcc = src[fit, head, m, pct, FBCC]
        origin = src[fit, head, 0, pct, CONST]
        require(origin["fp"] == base["fp"] == fbcc["fp"] == U*pct//100, "Different false-positive counts")
        out.append(dict(fit=fit, head=head, m=m, nbits=base["nbits"], target_pct=pct,
                        fp=base["fp"], unknown=U, actual_fpir=base["fp"]/U, n=N,
                        origin_tp=origin["tp"], tp=base["tp"], tpir=base["tp"]/N,
                        fbcc_tp=fbcc["tp"], fbcc_tpir=fbcc["tp"]/N,
                        loss_pp=100*(origin["tp"]-base["tp"])/N,
                        fbcc_delta_pp=100*(fbcc["tp"]-base["tp"])/N,
                        loss_after_fbcc_pp=100*(origin["tp"]-fbcc["tp"])/N,
                        residual_const=base["residual_offset"], residual_fbcc=fbcc["residual_offset"],
                        diagnostic_only=True, source=base["source"]))
    require(len(out)*2 == len(src), "Unpaired diagnostic")
    return out


def integrated(closed, pairs):
    rank = index(closed, ("head", "m", "dataset", "condition"))
    iso = index(pairs, ("fit", "head", "m", "target_pct"))
    out = []
    for head in HEADS:
        out.append(dict(head=head, profile="Paper", **dict(zip(COLUMNS, PAPER[head]))))
        for m in ALL:
            r = dict(head=head, profile=f"PQ{m}" if m else "Origin", surv_fit=372)
            for key, (ds, condition) in zip(COLUMNS, CLOSED):
                v = rank[head, m, ds, condition]
                r[key], r[key+"_loss_pp"] = 100*v["tp"]/v["n"], v["loss_pp"]
            for key, pct in zip(COLUMNS[6:], TARGETS):
                v = iso[372, head, m, pct]
                r[key] = 100*v["tp"]/N
                r[key+"_loss_pp"] = v["loss_pp"]
                r[key+"_fbcc"] = 100*v["fbcc_tp"]/N
                r[key+"_fbcc_delta_pp"] = v["fbcc_delta_pp"]
            out.append(r)
    return out


def storage(closed, costs):
    rows = []
    for r in closed:
        if r["condition"] not in ("wo", "with", "avg"):
            continue
        rows.append({k:r[k] for k in ("dataset", "condition", "head", "m", "nbits", "gallery",
                                       "bytes_per_vector", "payload_bytes", "codebook_bytes",
                                       "codec_file_bytes", "total_bytes", "serialized_bytes")})
    for r in costs:
        m = PROFILES[r["profile"]]
        payload = 3000 * int(r["payload_bytes"])
        book = int(r["codec_parameter_bytes"] or 0)
        codec = int(r["codec_file_bytes"] or 0)
        rows.append(dict(dataset="survface", condition="template", head=r["model_head"], m=m,
                         nbits=8 if m else 0, gallery=3000, bytes_per_vector=int(r["payload_bytes"]),
                         payload_bytes=payload, codebook_bytes=book, codec_file_bytes=codec,
                         total_bytes=payload+book, serialized_bytes=payload+codec))
    for r in rows:
        r["ratio_of_origin"] = r["total_bytes"]/(4096*r["gallery"])
        r["saving_pct"] = 100*(1-r["ratio_of_origin"])
    return rows


def validate_summary(out):
    """Recompute from machine-readable n/TP/FP after serialization, before sealing or on verify."""
    raw = read(out/"summary.json")
    require(len(raw["rank1"]) == 96 and len(raw["iso"]) == len(raw["fixed"]) == 152
            and len(raw["full"]) == 8, "Summary grid incomplete")
    for r in raw["rank1"]:
        require(r["tp"]+r["errors"] == r["n"] and r["tp"] == r["origin_tp"]+r["gained"]-r["lost"]
                and r["rank1"] == r["tp"]/r["n"] and r["loss_pp"] == 100*(r["lost"]-r["gained"])/r["n"],
                "Paired Rank-1 count mismatch")
    for name in ("iso", "fixed"):
        by = index(raw[name], ("fit", "head", "m", "target_pct", "method"))
        require(set(by) == set(product([372], HEADS, ALL, TARGETS, METHODS)) |
                set(product([744], ["adaface"], (0, 32, 64), TARGETS, METHODS)), "Split grid differs")
        for r in raw[name]:
            validate_rate(r["tp"], r["fp"], r["tpir"], r["actual_fpir"], r["target_pct"], name == "iso")
            require(r["target_met"] == (r["fp"]*100 <= r["target_pct"]*U), "Incorrect target flag")
    for r in raw["storage"]:
        m, b, n = r["m"], r["nbits"], r["gallery"]
        payload = n * ((m*b+7)//8 if m else 4096)
        require(r["total_bytes"] == payload + (4096*2**b if m else 0) and
                r["serialized_bytes"] == payload+r["codec_file_bytes"], "Payload or codebook mismatch")
    main = table(out/"table_I.csv")
    expected = integrated(raw["rank1"], paired_iso(raw["iso"]))
    require(len(main) == 20 and all(all(row[k] == str(v) for k, v in ref.items())
            for row, ref in zip(main, expected)), "Table I mismatch")
    require(len(raw["storage"]) == 64 and (out/"table_I.html").read_text(encoding="utf-8").count("<section") == 4,
            "Storage or display matrix incomplete")
    if raw["pdf"]:
        check_pdf(out/"table_I.pdf")


def check_pdf(path):
    from pypdf import PdfReader
    pages = PdfReader(path).pages
    require(len(pages) == 4, "Unexpected PDF pagination")
    for i, page in enumerate(pages):
        text = "".join(page.extract_text().split())
        require("".join(PAGES[i].split()) in text and f"{i+1:02}/04" in text, f"PDF headings/footer: {i+1}")


def render_pdf(out, root):
    chrome = next((Path(p) for p in ("C:/Program Files/Google/Chrome/Application/chrome.exe",
                  "C:/Program Files (x86)/Microsoft/Edge/Application/msedge.exe") if Path(p).is_file()), None)
    if not chrome:
        return False
    temp = root/"tmp/pdfs"
    temp.mkdir(exist_ok=True, parents=True)
    with TemporaryDirectory(dir=temp, ignore_cleanup_errors=True) as profile:
        pdf = out/"table_I.pdf"
        subprocess.run([str(chrome), "--headless", "--disable-gpu", "--disable-background-networking",
                        "--no-first-run", "--no-pdf-header-footer", f"--user-data-dir={profile}",
                        f"--print-to-pdf={pdf}", (out/"table_I.html").as_uri()],
                       check=True, timeout=80, capture_output=True)
        check_pdf(pdf)
    return True


STYLE = """
*{box-sizing:border-box}body{margin:0;background:#e6edf0;color:#162d40;font:15px 'Malgun Gothic',sans-serif}
section{display:flex;flex-direction:column;max-width:1587px;min-width:1240px;background:white;
 margin:18px auto;padding:34px 44px;box-shadow:0 4px 14px #27465d15}
header,footer,.band{display:flex;align-items:center;justify-content:space-between;gap:20px}
header{font:600 13px Arial;letter-spacing:1.2px;color:#08695e;border-top:5px solid #08695e;padding-top:11px}
h1{font-size:30px;letter-spacing:-1px;margin:8px 0 3px}h2{font-size:19px;margin:17px 0 6px}
p{margin:5px 0 10px;line-height:1.55}b{font-weight:700}a{color:inherit}
table{width:100%;border-spacing:0;border-collapse:collapse;table-layout:fixed;text-align:center;
 font:15px/1.18 Arial,'Malgun Gothic',sans-serif;font-variant-numeric:tabular-nums}
th{background:#17364b;color:white;font-weight:600;padding:6px 4px}
thead tr+tr th{background:#295269;font-size:14px}th.sv{background:#08695e}
td{padding:5px 3px;border-bottom:1px solid #dae4e7}
tr.group td{border-top:2px solid #7694a4}td.head{background:#eaf2f6;font-weight:bold;font-size:16px}
td.prof{font-weight:bold;text-align:left;padding-left:12px}td.cut,th.cut{border-left:1px solid #94afba}
td small{display:block;margin-top:2px;color:#506474;font:13px/1.12 Arial,'Malgun Gothic',sans-serif}
.paper{color:#526878;background:#f4f7f8}.origin{background:#e6f4f1;font-weight:600}
.gain,.good{color:#006c5d}.over{background:#fff0e8;color:#99360d;font-weight:bold}
.worse{color:#944319}.flat{color:#455865}
.changes{white-space:nowrap;letter-spacing:-.2px}
.changes span+span{border-left:1px solid #afbec5;margin-left:6px;padding-left:6px}
.key{font-weight:700}.key+.key{border-left:1px solid #afbec5;margin-left:10px;padding-left:16px}
@media screen and (max-width:1400px){.main .changes{font-size:12px}.main .changes span+span{margin-left:4px;padding-left:4px}}
.main td{padding:3px 2px}.main td.prof{padding-left:10px}.main .paper td,.main .origin td{padding-block:5px}
.note{border-left:4px solid #128276;padding:8px 14px;background:#f0f7f6;line-height:1.55;margin:12px 0 6px;font-size:14px}
.note p{margin:2px 0}.fixed td{padding:3px}.fixed small{font-size:14px}
.compact td{padding:6px 3px}.split{display:grid;grid-template-columns:1fr 1fr;gap:24px}
footer{font:13px Arial,'Malgun Gothic';color:#456272;padding-top:10px;margin-top:auto;border-top:1px solid #cdd9df}
footer strong{color:#08695e;letter-spacing:1px}
@page{size:A3 landscape;margin:0}
@media print{
 body{background:white;print-color-adjust:exact;-webkit-print-color-adjust:exact}
 section{margin:0;box-shadow:none;max-width:none;min-width:0;width:100%;height:296mm;
         padding:9mm 11mm 8mm;break-after:page}
 section:last-child{break-after:auto}table,tr{break-inside:avoid}
}
"""


def section(page, intro, body, plan):
    return f"""<section><header><span>CLEAN V3　 /　 MOBILEFACENET 1024D　 /　 SEED 8972</span>
    <span>FACE IDENTIFICATION　 ·　 TABLE I</span></header><h1>{PAGES[page-1]}</h1>
    <p>{intro}</p>{body}<footer><span>{plan['run_id']}　·　Parent E24　{plan['parent_sha256'][:12]}
    　·　ronbun {plan['ronbun_commit'][:10]}　·　FaceX-Zoo {plan['facex_commit'][:10]}</span>
    <strong>{page:02}/04</strong></footer></section>"""


def number(value, decimals=2):
    return f"{value:.{decimals}f}"


def delta(label, value, unit=""):
    style = "gain" if value > 0 else "worse" if value < 0 else "flat"
    change = f"{value:+.2f}".replace("-", "−") if value else "0.00"
    prefix = label + " " if label else ""
    return f'<span class="{style}">{prefix}{change}{unit}</span>'


def changes(loss_pp=None, fbcc_delta_pp=None):
    """Display after minus before for both stages. The CSV retains Origin minus PQ loss."""
    compression = delta("압축", -loss_pp) if loss_pp is not None else ""
    calibration = delta("보정", fbcc_delta_pp) if fbcc_delta_pp is not None else ""
    return f'<small class="changes">{compression}{calibration}</small>'


def profile(m):
    return f"PQ{m}" if m else "Origin"


def main_sheet(rows, plan):
    header = """<table class="main"><colgroup><col style="width:7%"><col style="width:6%">
    <col span="6" style="width:6.6%"><col span="4"></colgroup>
    <thead><tr><th rowspan="2">모델</th><th rowspan="2">조건</th>
    <th colspan="2">TinyFace · Rank-1</th><th class="cut" colspan="4">SCFace · Rank-1</th>
    <th class="sv" colspan="4">SurvFace · TPIR@20 / FPIR</th></tr><tr>"""
    html = header+"".join(f"<th>{n}</th>" for n in NAMES)+"</tr></thead><tbody>"
    for r in rows:
        name = r["profile"]
        orig, paper = name == "Origin", name == "Paper"
        style = "paper group" if paper else "origin" if orig else ""
        html += f'<tr class="{style}">'
        if paper:
            html += f'<td class="head" rowspan="5">{LABELS[r["head"]]}</td>'
        html += f'<td class="prof">{"논문" if paper else name}</td>'
        for i, k in enumerate(COLUMNS):
            text = number(r[k], 3 if i >= 6 and not paper else 2)
            if not paper and not orig:
                if i >= 6:
                    text += f' → <b>{r[k+"_fbcc"]:.3f}</b>'
                text += changes(r[k+"_loss_pp"], r.get(k+"_fbcc_delta_pp"))
            edge = "cut" if i in (2, 6) else ""
            html += f'<td class="{edge}">{text}</td>'
        html += "</tr>"
    arc = {r["profile"]: r for r in rows if r["head"] == "arcface"}
    base, pq = arc["Origin"]["surv_20"], arc["PQ32"]
    html += f"""</tbody></table><div class="note">
    <p><b>예시 · ArcFace PQ32 · SurvFace FPIR 20%</b>　원본 {base:.3f}% → 압축 {pq["surv_20"]:.3f}% ({delta("", -pq["surv_20_loss_pp"], "%p")}) → 보정 {pq["surv_20_fbcc"]:.3f}% ({delta("", pq["surv_20_fbcc_delta_pp"], "%p")})　|　원본 대비 최종 변화 <b>{delta("", pq["surv_20_fbcc"]-base, "%p")}</b></p>
    <p>TinyFace와 SCFace는 E40의 Rank-1이며 보정은 적용하지 않습니다. TinyFace는 방해 이미지 제외(w/o)와 포함(w/) 순입니다. SurvFace는 4,255명 학습 B3 E10과 372명 적합 결과입니다.</p>
    <p>SurvFace의 Origin은 비압축 cosine ROC입니다. PQ 행은 시험 오탐 수를 맞추고 품질을 쓰지 않는 Constant와 품질을 반영한 FBCC를 비교한 결과입니다. 고정 임계값의 실제 오탐률은 2쪽에 있습니다.</p>
    <p>논문은 <a href="https://doi.org/10.1109/TIFS.2024.3426973">Ahn 등, IEEE TIFS 2024, 본문 Table I</a>의 일반 분류기 미세조정 5회 평균입니다. 로컬은 단일 seed입니다. ArcFace 5%·1%는 본문 19.90·13.16을 사용했습니다.</p></div>"""
    intro = ('<span class="key">윗줄 · 성능(%)</span>　SurvFace는 보정 전(Constant) → 보정 후(FBCC)　'
             '<span class="key">아랫줄 · 변화(%p)</span>　압축은 원본 대비, 보정은 압축 직후 대비　'
             '<b class="worse">− 하락</b>　<b class="gain">+ 상승</b>')
    return section(1, intro, html, plan)


def fixed_table(records, fit, heads, profiles):
    idx = index(records, ("fit", "head", "m", "target_pct", "method"))
    html = """<table class="fixed"><thead><tr><th rowspan="2">모델</th><th rowspan="2">조건</th>"""
    html += "".join(f'<th class="cut" colspan="2">목표 FPIR {p}%</th>' for p in TARGETS)
    html += '</tr><tr>'+('<th class="cut">Constant</th><th class="sv">FBCC</th>'*4)+'</tr></thead><tbody>'
    for h in heads:
        for m in profiles:
            html += "<tr>" if m else f'<tr class="group"><td rowspan="{len(profiles)}" class="head">{LABELS[h]}</td>'
            html += f'<td class="prof">{profile(m)}</td>'
            for p, method in product(TARGETS, METHODS):
                v = idx[fit, h, m, p, method]
                style = "" if v["target_met"] else "over"
                style += " cut" if method == CONST else ""
                html += (f'<td class="{style}">{100*v["actual_fpir"]:.4f}%{" *" if not v["target_met"] else ""}'
                         f'<small>{100*v["tpir"]:.3f}% · {v["tp"]:,} TP</small></td>')
            html += "</tr>"
    return html+"</tbody></table>"


def fixed_sheet(records, plan):
    html = fixed_table(records, 372, HEADS, ALL)
    stats = [sum(v["target_met"] for v in records if v["fit"] == 372 and v["method"] == method)
             for method in METHODS]
    html += f"""<div class="note"><p><b>목표 충족</b>　Origin과 세 PQ를 합친 64개 조건 중 Constant는 {stats[0]}개, FBCC는 {stats[1]}개입니다. * 표시는 반올림 전 FPIR이 목표를 넘은 조건입니다.</p>
    <p>실제 FPIR은 FP / 121,736, TPIR@20은 TP / 60,423입니다. 정답이 상위 20위 안에 있고 정답 점수가 해당 질의 임계값을 통과해야 TP입니다. 두 방법의 오탐 수가 다르면 동일 오탐 이득으로 해석할 수 없습니다.</p>
    <p>보정용 미등록 372명(18,870건)으로 적합하고 320명(10,929건)으로 안전 보정했습니다. 점수 공간별로 고정한 임계값 범위, FP, 순위·임계값 실패와 95% 구간은 survface_fixed_372.csv에 있습니다.</p></div>"""
    return section(2, "SurvFace B3 E10 · 372명 적합　|　윗줄은 실제 FPIR, 아랫줄은 TPIR@20과 정답 수입니다. 시험 자료로 임계값을 다시 조정하지 않았습니다.", html, plan)


def small_table(headers, rows):
    return ('<table class="compact"><thead><tr>'+"".join(f"<th>{s}</th>" for s in headers)
            +"</tr></thead><tbody>"+"".join('<tr>'+"".join(f"<td>{v}</td>" for v in row)+"</tr>"
                                               for row in rows)+"</tbody></table>")


def ada_sheet(pairs, fixed, full, plan):
    iso = index(pairs, ("fit", "head", "m", "target_pct"))
    cols = ["모델 조건", *[f"FPIR {t}%" for t in TARGETS]]
    data = []
    for m in (0, 32, 64):
        cells = [profile(m)]
        for pct in TARGETS:
            r = iso[744, "adaface", m, pct]
            cells.append(f'{100*r["tpir"]:.3f} → <b>{100*r["fbcc_tpir"]:.3f}</b>'
                         + changes(r["loss_pp"] if m else None, r["fbcc_delta_pp"]))
        data.append(cells)
    html = "<h2>4,255명 학습 · 동일 오탐 TPIR@20 (%)</h2>" + small_table(cols, data)
    html += """<p>윗줄은 보정 전(Constant) → 보정 후(FBCC)입니다. 아랫줄에서 압축은 원본 대비, 보정은 같은 행의 보정 전 대비 변화(%p)입니다. <b class="worse">− 하락</b>　<b class="gain">+ 상승</b>　744명 적합의 PQ128은 미측정입니다.</p>
    <h2>4,255명 학습 · 고정 임계값에서 실제 FPIR과 TPIR@20</h2>"""
    html += fixed_table(fixed, 744, ("adaface",), (0, 32, 64))
    html += """<p>윗줄은 실제 FPIR, 아랫줄은 TPIR@20과 정답 수입니다. *는 목표 초과입니다. 독립 보정 단계에서 미등록 744명(33,754건)과 안전 보정 320명(10,929건)을 사용했습니다.</p>
    <h2>5,319명 학습 · 비압축 Origin ROC와 논문 비교</h2>"""
    full_map = {(int(r["epoch"]), target(r)):r for r in full}
    data = [["논문 · 5회 평균", *[number(x) for x in PAPER["adaface"][6:]]]]
    for epoch in (10, 40):
        data.append([f"E{epoch} · "+("사전 지정" if epoch == 10 else "종료 시점"),
                     *(f'{100*float(full_map[epoch,t]["tpir"]):.3f}<small>{int(full_map[epoch,t]["tp"]):,} TP</small>'
                       for t in TARGETS)])
    html += small_table(cols, data)
    html += """<div class="note"><p>5,319명 모델에는 종전 보정 신원이 학습에 포함됩니다. 이 모델의 압축·FBCC·독립 고정 임계값은 미측정입니다. 이 표의 로컬 값은 동일한 시험 역할로 산출된 기존 ROC입니다.</p>
    <p>목표 20·10·5·1%의 동일 오탐 수는 각각 24,347·12,173·6,086·1,217건입니다. 실제 FPIR은 19.999836·9.999507·4.999343·0.999704%입니다. 적합 인원별 결과를 합산하지 않습니다.</p>
    <p>PQ32는 stage3_fbcc_pq32_b3e10_v1, Origin과 PQ64는 복구된 자료를 검증한 20261219_v2에서 읽었습니다. 5,319명 출처는 b3-full-8fe779a83d51cb3060fa입니다.</p></div>"""
    return section(3, "SurvFace · AdaFace B3 E10의 744명 적합 결과와 5,319명 학습 모델의 논문 비교를 분리했습니다. 두 실험 모두 기존 결과를 재사용했습니다.", html, plan)


def storage_sheet(costs, closed, plan):
    names = {("tinyface","wo"):"TinyFace w/o", ("tinyface","with"):"TinyFace w/",
             ("scface","avg"):"SCFace", ("survface","template"):"SurvFace"}
    data = []
    for group, label in names.items():
        for m in ALL:
            rr = [r for r in costs if (r["dataset"], r["condition"]) == group and r["m"] == m]
            require(len(rr) == 4 and len({(v["total_bytes"],v["serialized_bytes"]) for v in rr}) == 1,
                    "Different storage costs across heads")
            v = rr[0]
            data.append([label, profile(m), f'{v["gallery"]:,}', v["nbits"] if m else "FP32",
                         *[f"{v[k]:,}" for k in ("bytes_per_vector","payload_bytes","codebook_bytes",
                                                 "total_bytes","serialized_bytes")],
                         f'{v["saving_pct"]:.2f}%'])
    html = small_table(["갤러리", "조건", "벡터 수", "bits", "B/벡터", "벡터 합계", "코드북",
                        "합계", "파일 기준", "절감률"], data)
    html += """<p>합계는 갤러리 코드와 코드북 파라미터입니다. 파일 기준은 갤러리 코드와 직렬화한 코덱 파일의 합입니다. 절감률은 FP32 대비 파라미터 기준입니다. SCFace는 갤러리가 작아 코드북 비중이 큽니다.</p>
    <h2>기존 Origin과 새 추론의 정답 수 일치 · 24개 조건</h2>"""
    idx = index(closed, ("head", "m", "dataset", "condition"))
    html += small_table(["모델", "w/o · 3,728", "w/ · 3,728", "d1 · 400", "d2 · 400", "d3 · 400", "전체 · 1,200"],
                        [[LABELS[h], *(f'{idx[h,0,ds,c]["tp"]:,}' for ds,c in CLOSED)] for h in HEADS])
    html += """<div class="note"><p><b>입력</b>　TinyFace는 PFLD 5점, SCFace는 양안 정렬입니다. 고정한 개발용 7,804장과 800장으로 모델별 코드북을 적합했습니다. 시험 갤러리·질의는 적합에서 제외했습니다.</p>
    <p><b>검색</b>　Origin은 단위벡터 내적, PQ는 원본 질의와 압축 갤러리의 비대칭 제곱 L2 거리입니다. 다른 신원과 1위 동점이면 실패입니다. 원본 재검색은 없습니다. SurvFace는 60,294장을 3,000개 신원 템플릿으로 집계했습니다.</p>
    <p><b>한계</b>　표는 모델 하나와 갤러리 한 조건의 비용입니다. 인덱스·식별자·DB 페이지·질의·추론 캐시·보정 함수는 제외합니다. PostgreSQL 실측이나 미래 FPIR 보장은 포함하지 않습니다.</p></div>"""
    return section(4, "바이트 단위 · 네 헤드의 크기가 같은 조건은 한 줄로 표시했습니다. M은 부분공간 수입니다. PQ의 bits는 부분공간별 비트 수입니다.", html, plan)


def publish(root, closed, historical, plan):
    out = root/"summary"
    out.mkdir(exist_ok=True)
    iso, fixed, full = (historical[k] for k in ("iso", "fixed", "full"))
    pairs = paired_iso(iso)
    rows = integrated(closed, pairs)
    costs = storage(closed, historical["provenance"]["codec_costs"])
    save(out/"table_I.csv", rows)
    save(out/"closed_rank1.csv", closed)
    save(out/"storage.csv", costs)
    for fit in (372, 744):
        save(out/f"survface_iso_{fit}.csv", [r for r in pairs if r["fit"] == fit])
        save(out/f"survface_fixed_{fit}.csv", [r for r in fixed if r["fit"] == fit])
    save(out/"survface_5319_origin.csv", full)
    html = ('<!doctype html><html lang="ko"><meta charset="utf-8"><meta name="viewport" '
            'content="width=device-width, initial-scale=1"><title>clean_v3 · 통합 압축 성능표</title>'
            f'<style>{STYLE}</style><body>'+main_sheet(rows, plan)+fixed_sheet(fixed, plan)
            + ada_sheet(pairs, fixed, full, plan)+storage_sheet(costs, closed, plan)+"</body></html>")
    (out/"table_I.html").write_text(html, encoding="utf-8")
    pdf = render_pdf(out, root)
    shutil.copyfile(GUIDE, out/"HOW_TO_READ.md")
    write_json(out/"provenance.json", dict(run_id=plan["run_id"], plan_sha256=sha256_file(root/"plan.json"),
               parent=plan["parent_sha256"], models=plan["models"], inventory=plan["inventory"],
               inventory_sha256=plan["inventory_sha256"], commit=plan["ronbun_commit"],
               facex_commit=plan["facex_commit"], survface=historical["provenance"]))
    write_json(out/"summary.json", dict(run_id=plan["run_id"], keep_raw_results=plan["keep_raw_results"],
               pdf=pdf, rank1=closed, iso=iso, fixed=fixed, full=full, storage=costs, paper_pct=PAPER,
               unit_counts=dict(planned=32, completed=32), analysis_guide="HOW_TO_READ.md"))
    entries = {p.name: dict(bytes=p.stat().st_size, estimated_tokens=(p.stat().st_size+2)//3,
                            sha256=sha256_file(p)) for p in out.iterdir()
               if p.suffix in (".md", ".csv", ".json") and p.name != "chatgpt_index.json"}
    write_json(out/"chatgpt_index.json", dict(estimate="ceil(UTF-8 bytes / 3), text files excluding this index",
               files=entries, count=len(entries), total_bytes=sum(x["bytes"] for x in entries.values()),
               estimated_tokens=sum(x["estimated_tokens"] for x in entries.values()),
               upload_order=[["HOW_TO_READ.md","table_I.csv"], ["closed_rank1.csv","storage.csv"],
                             ["survface_iso_372.csv","survface_fixed_372.csv"],
                             ["survface_iso_744.csv","survface_fixed_744.csv","survface_5319_origin.csv"],
                             ["provenance.json"]]))

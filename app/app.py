"""PHYTOSCAN: dark clinical-report style plant diagnostic app.
Run:  python -m streamlit run app/app.py
"""
import base64
import hashlib
import html
import io
import sys
import time
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import streamlit as st
from PIL import Image, ImageOps
from ultralytics import YOLO
from models.cbam import register_cbam

register_cbam()  # lets the app also open weights trained with the CBAM variant

# Create a dark theme config on first run (it applies the next time the app starts).
try:
    _cfg = ROOT / ".streamlit" / "config.toml"
    if not _cfg.exists():
        _cfg.parent.mkdir(exist_ok=True)
        _cfg.write_text('[theme]\nbase = "dark"\nprimaryColor = "#19d3c5"\n'
                        'backgroundColor = "#0a0f14"\nsecondaryBackgroundColor = "#0f171e"\n'
                        'textColor = "#d6e2ea"\n')
except Exception:
    pass

st.set_page_config(page_title="PhytoScan | Plant Diagnostic Unit", page_icon="🌿", layout="wide")

# ====================================================================== our own experiment data
TEST_MAP50 = {  # baseline YOLOv8n, TEST split (2,191 images)
    "banana_bract_mosaic_virus": 0.996, "banana_cordana": 0.846, "banana_healthy": 1.000,
    "banana_insectpest": 0.173, "banana_moko": 0.832, "banana_panama": 0.862,
    "banana_pestalotiopsis": 0.489, "banana_sigatoka": 0.539, "banana_yb_sigatoka": 0.759,
    "cauliflower_Blackrot": 1.000, "cauliflower_bacterial _spot _rot": 0.970,
    "cauliflower_downy_mildew": 0.822, "cauliflower_healthy": 1.000,
    "chilli_anthracnose": 0.046, "chilli_healthy": 0.863, "chilli_leafcurl": 0.054,
    "chilli_leafspot": 0.329, "chilli_whitefly": 0.176, "chilli_yellowish": 0.599,
    "groundnut_early_leaf_spot": 0.217, "groundnut_early_rust": 0.997, "groundnut_healthy": 1.000,
    "groundnut_late_leaf_spot": 0.925, "groundnut_nutrition_deficiency": 0.902, "groundnut_rust": 1.000,
    "radish_black_leaf_spot": 0.981, "radish_downey_mildew": 0.938, "radish_flea_beetle": 0.851,
    "radish_healthy": 0.999, "radish_mosaic": 0.662,
}
OVERALL = [("mAP50", 0.728, 0.723), ("mAP50-95", 0.519, 0.512), ("Precision", 0.736, 0.744),
           ("Recall", 0.703, 0.694), ("F1", 0.703, 0.700)]
PER_CROP = [("Banana", 0.722, 0.727), ("Cauliflower", 0.948, 0.912), ("Chilli", 0.344, 0.323),
            ("Groundnut", 0.840, 0.843), ("Radish", 0.886, 0.902)]
CROSS = [("Banana", 0.666, 0.264), ("Chilli", 0.700, 0.015)]
CROP_EMOJI = {"Banana": "🍌", "Cauliflower": "🥦", "Chilli": "🌶️", "Groundnut": "🥜", "Radish": "🌱"}
FIX = {"blackrot": "Black Rot", "leafcurl": "Leaf Curl", "leafspot": "Leaf Spot",
       "insectpest": "Insect Pest", "yb sigatoka": "YB Sigatoka"}
CY, OK, WARN, BAD, VIO = "#19d3c5", "#3ddc97", "#ffb020", "#ff5c6c", "#8b7cff"

# ====================================================================== helpers
def esc(s):
    return html.escape(str(s))


def H(s):
    """Collapse indented multi-line HTML (Markdown treats indented lines as code)."""
    return "".join(line.strip() for line in s.splitlines())


def pretty(name):
    crop, _, d = name.partition("_")
    d = " ".join(d.replace("_", " ").split())
    return crop.capitalize(), FIX.get(d.lower(), d.title())


def reliability(name):
    v = TEST_MAP50.get(name)
    if v is None:
        return "Unknown", None
    return ("High" if v >= 0.8 else "Medium" if v >= 0.5 else "Low"), v


def chip(level):
    cls = {"High": "ok", "Medium": "warn", "Low": "bad"}.get(level, "info")
    return f'<span class="chip {cls}">{esc(level.upper())}</span>'


def bar(frac, color=CY):
    return f'<div class="bar"><div style="width:{max(0, min(frac, 1)) * 100:.0f}%;background:{color}"></div></div>'


def to_b64(img, maxside=1000, fmt="JPEG"):
    im = img.copy()
    im.thumbnail((maxside, maxside))
    buf = io.BytesIO()
    im.save(buf, format=fmt, quality=88)
    return base64.b64encode(buf.getvalue()).decode()


def verdict(dets):
    if not dets:
        return {"code": "INCONCLUSIVE", "color": CY,
                "text": "No lesion or condition detected above the confidence threshold. "
                        "Lower the threshold or upload a clearer, closer image."}
    t = dets[0]
    if t["conf"] < 0.5:
        return {"code": "LOW CONFIDENCE", "color": WARN,
                "text": f"Possible {t['disease'].lower()} on {t['crop'].lower()} foliage, but the model is not sure."}
    if t["healthy"]:
        return {"code": "NORMAL", "color": OK, "text": f"Foliage consistent with healthy {t['crop'].lower()}."}
    return {"code": "FINDING", "color": WARN, "text": f"{t['disease']} suspected on {t['crop'].lower()} foliage."}


def scan_frame(b64, sid, meta, animate):
    line = '<div class="scan-line"></div>' if animate else ""
    return H(f"""<div class="scan-frame"><img src="data:image/jpeg;base64,{b64}"/>{line}
        <span class="cn tl"></span><span class="cn tr"></span><span class="cn bl"></span><span class="cn br"></span>
        <div class="tag t1">SPECIMEN {esc(sid)}</div><div class="tag t2">{esc(meta)}</div></div>""")


IDLE_FRAME = H("""<div class="scan-frame idle"><div class="idle-in"><div class="big">◎</div>
    <div class="mono">AWAITING SPECIMEN</div><div class="note">Upload or capture a leaf image to begin the scan</div></div>
    <span class="cn tl"></span><span class="cn tr"></span><span class="cn bl"></span><span class="cn br"></span></div>""")


def report_card(sid, now, v, top, dets, latency):
    c = v["color"]
    if top:
        emoji = CROP_EMOJI.get(top["crop"], "🌿")
        crop_cond = f"""<div class="dx"><div class="dxbox"><div class="lbl">Crop</div>
            <div class="dxval">{emoji} {esc(top['crop'])}</div></div>
            <div class="dxbox"><div class="lbl">Condition</div><div class="dxval" style="font-size:1.05rem">{esc(top['disease'])}</div></div></div>"""
        pct = top["conf"] * 100
        rel_val = f"{top['map']:.2f}" if top["map"] is not None else "n/a"
        vitals = f"""<div class="vitals">
            <div class="dxbox ringbox"><div class="ring" style="--p:{pct:.0f};--c:{c}"><b>{pct:.0f}%</b></div>
            <div><div class="lbl">Confidence</div><div class="note">this detection</div></div></div>
            <div class="dxbox"><div class="lbl">Class reliability</div><div class="dxval">{rel_val}</div>
            <div style="margin-top:6px">{chip(top['level'])}</div></div>
            <div class="dxbox"><div class="lbl">Regions found</div><div class="dxval">{len(dets)}</div></div>
            <div class="dxbox"><div class="lbl">Latency</div><div class="dxval">{latency:.0f} ms</div></div></div>"""
        warn = ""
        if top["level"] == "Low" and not top["healthy"]:
            warn = ('<div class="flag">⚠ LOW-RELIABILITY CLASS: the model is weak on this condition '
                    '(few training examples or very similar symptoms). Confirm with an expert.</div>')
    else:
        crop_cond = vitals = warn = ""
    return H(f"""<div class="panel"><div class="rep-head"><div><div class="rep-title">DIAGNOSTIC REPORT</div>
        <div class="note">Automated foliar screening</div></div>
        <div class="meta">NO. {esc(sid)}<br>{esc(now)}</div></div>
        <div class="status" style="--c:{c}"><div><div class="status-code">● {esc(v['code'])}</div>
        <div class="status-text">{esc(v['text'])}</div></div></div>{crop_cond}{vitals}{warn}
        <div class="note" style="margin-top:12px">Automated result, not a diagnosis. Reliability = test mAP50 of this class.</div></div>""")


def findings_table(dets):
    rows = "".join(
        f"""<tr><td>{i}</td><td>{esc(d['crop'])}</td><td>{esc(d['disease'])}</td>
        <td style="width:34%"><div class="row2">{bar(d['conf'], WARN if not d['healthy'] else OK)}<span>{d['conf']:.0%}</span></div></td>
        <td>{chip(d['level'])}</td></tr>""" for i, d in enumerate(dets[:12], 1))
    return H(f"""<div class="panel"><div class="lbl" style="margin-bottom:8px">Findings</div>
        <table class="tbl"><tr><th>#</th><th>Crop</th><th>Condition</th><th>Confidence</th><th>Reliability</th></tr>{rows}</table></div>""")


def differential(alts):
    rows = "".join(
        f"""<div class="row"><span>{esc(pretty(n)[0])}: {esc(pretty(n)[1])}</span>{bar(c, VIO)}<span>{c:.0%}</span></div>"""
        for n, c in alts)
    return H(f"""<div class="panel"><div class="lbl" style="margin-bottom:6px">Differential: other possibilities considered</div>{rows}</div>""")


REPORT_CSS = ("body{font-family:Segoe UI,Arial,sans-serif;color:#111;max-width:820px;margin:30px auto;padding:0 20px}"
              "h1{font-size:22px;letter-spacing:3px;margin:0}.sub{color:#666;font-size:12px;margin-bottom:18px}"
              ".box{border:1px solid #bbb;border-left:6px solid var(--c);padding:10px 14px;margin:14px 0}"
              "table{border-collapse:collapse;width:100%;font-size:13px}td,th{border:1px solid #ccc;padding:6px 8px;text-align:left}"
              "img{max-width:100%;border:1px solid #bbb}.n{font-size:11px;color:#666;margin-top:20px}")


def report_html(sid, now, v, dets, annotated_b64, latency, weights_name):
    rows = "".join(f"<tr><td>{i}</td><td>{esc(d['crop'])}</td><td>{esc(d['disease'])}</td>"
                   f"<td>{d['conf']:.0%}</td><td>{esc(d['level'])}</td></tr>" for i, d in enumerate(dets, 1))
    table = (f"<table><tr><th>#</th><th>Crop</th><th>Condition</th><th>Confidence</th><th>Class reliability</th></tr>{rows}</table>"
             if dets else "<p>No detections above the threshold.</p>")
    return (f"<!doctype html><html><head><meta charset='utf-8'><title>Report {esc(sid)}</title>"
            f"<style>{REPORT_CSS}</style></head><body><h1>PHYTOSCAN | DIAGNOSTIC REPORT</h1>"
            f"<div class='sub'>No. {esc(sid)} · {esc(now)} · model {esc(weights_name)} · latency {latency:.0f} ms</div>"
            f"<div class='box' style='--c:{v['color']}'><b>{esc(v['code'])}</b><br>{esc(v['text'])}</div>"
            f"<img src='data:image/jpeg;base64,{annotated_b64}'/><h3>Findings</h3>{table}"
            f"<p class='n'>Automated screening output from a student project (YOLOv8n trained on the Multi-Crop Disease Dataset, "
            f"5 crops). Not a diagnosis; confirm with an agronomist. Use the browser's Print function to save as PDF.</p>"
            f"</body></html>")


# ====================================================================== style
CSS = """<style>
@import url('https://fonts.googleapis.com/css2?family=IBM+Plex+Mono:wght@400;600&family=Inter:wght@400;500;600&display=swap');
:root{--bg:#0a0f14;--panel:#0f171e;--line:#1d2b36;--txt:#d6e2ea;--mut:#7e93a1;--cy:#19d3c5;--ok:#3ddc97;--warn:#ffb020;--bad:#ff5c6c;--vio:#8b7cff;
--mono:'IBM Plex Mono',ui-monospace,Consolas,monospace;--sans:'Inter',system-ui,'Segoe UI',sans-serif}
.stApp{background:radial-gradient(1100px 480px at 85% -10%,#0f2a30 0%,transparent 60%),var(--bg);color:var(--txt);font-family:var(--sans)}
header[data-testid="stHeader"]{background:transparent}
#MainMenu,footer{visibility:hidden}
.block-container{padding-top:1.4rem;max-width:1320px}
.stApp p,.stApp label,.stApp li{color:var(--txt)}
[data-testid="stSidebar"]{background:#0b1218;border-right:1px solid #16232d}
[data-testid="stFileUploaderDropzone"]{background:#0c141a;border:1px dashed #28505a;border-radius:10px}
.stTabs [data-baseweb="tab-list"]{gap:4px;border-bottom:1px solid var(--line)}
.stTabs [data-baseweb="tab"]{font-family:var(--mono);letter-spacing:.14em;font-size:.78rem;color:var(--mut)}
.stTabs [aria-selected="true"]{color:var(--cy)}
.stTabs [data-baseweb="tab-highlight"]{background:var(--cy)}
.stDownloadButton button{background:#0c161c;border:1px solid #1f4a50;color:var(--cy);font-family:var(--mono);letter-spacing:.08em}
.stDownloadButton button:hover{border-color:var(--cy);color:#fff}
.topbar{display:flex;justify-content:space-between;align-items:center;padding:14px 18px;border:1px solid var(--line);border-radius:12px;background:linear-gradient(90deg,#0f1b22,#0c141a);margin-bottom:14px}
.brand{display:flex;align-items:center;gap:14px}
.logo{width:42px;height:42px;border-radius:10px;display:grid;place-items:center;font-size:1.4rem;background:linear-gradient(135deg,#0e3b3a,#19d3c5);box-shadow:0 0 18px rgba(25,211,197,.35)}
.brand-name{font:600 1.25rem var(--mono);letter-spacing:.28em;color:#fff}
.brand-sub{font:400 .68rem var(--mono);letter-spacing:.16em;color:var(--mut);margin-top:2px}
.pill{font:600 .7rem var(--mono);letter-spacing:.12em;padding:6px 12px;border-radius:999px;border:1px solid}
.pill.on{color:var(--ok);border-color:#1f5a43;background:rgba(61,220,151,.08)}
.pill.off{color:var(--bad);border-color:#5a2530;background:rgba(255,92,108,.08)}
.sec{font:600 .7rem var(--mono);letter-spacing:.18em;color:var(--cy);margin:8px 0;text-transform:uppercase}
.panel{background:var(--panel);border:1px solid var(--line);border-radius:12px;padding:16px 18px;margin-bottom:12px}
.lbl{font:600 .66rem var(--mono);letter-spacing:.15em;color:var(--mut);text-transform:uppercase}
.mono{font-family:var(--mono);letter-spacing:.2em;color:#9fb4c2;font-size:.85rem}
.note{font:400 .72rem var(--mono);color:var(--mut);line-height:1.6}
.scan-frame{position:relative;border:1px solid #1f3a44;border-radius:8px;overflow:hidden;background:#05090d;margin-bottom:10px}
.scan-frame img{display:block;width:100%}
.scan-frame::after{content:"";position:absolute;inset:0;pointer-events:none;background-image:linear-gradient(rgba(25,211,197,.07) 1px,transparent 1px),linear-gradient(90deg,rgba(25,211,197,.07) 1px,transparent 1px);background-size:34px 34px}
.scan-line{position:absolute;left:0;right:0;top:0;height:3px;z-index:3;background:linear-gradient(90deg,transparent,#19d3c5,transparent);box-shadow:0 0 18px 5px rgba(25,211,197,.55);animation:scan 2.4s ease-in-out 1 forwards}
@keyframes scan{0%{top:0;opacity:1}100%{top:100%;opacity:0}}
.cn{position:absolute;width:22px;height:22px;border:2px solid var(--cy);z-index:4}
.cn.tl{top:8px;left:8px;border-right:none;border-bottom:none}.cn.tr{top:8px;right:8px;border-left:none;border-bottom:none}
.cn.bl{bottom:8px;left:8px;border-right:none;border-top:none}.cn.br{bottom:8px;right:8px;border-left:none;border-top:none}
.tag{position:absolute;z-index:4;font:600 .66rem var(--mono);letter-spacing:.12em;color:var(--cy);background:rgba(5,9,13,.78);padding:3px 8px;border-radius:4px}
.tag.t1{top:14px;left:38px}.tag.t2{bottom:14px;right:38px}
.scan-frame.idle{min-height:380px;display:flex;align-items:center;justify-content:center;text-align:center}
.idle-in .big{font-size:3.2rem;color:var(--cy);animation:pulse 2s ease-in-out infinite}
@keyframes pulse{0%,100%{opacity:.35}50%{opacity:1}}
.rep-head{display:flex;justify-content:space-between;align-items:flex-start;border-bottom:1px dashed var(--line);padding-bottom:10px;margin-bottom:12px}
.rep-title{font:600 .95rem var(--mono);letter-spacing:.18em;color:#fff}
.meta{font:400 .72rem var(--mono);color:var(--mut);text-align:right;line-height:1.6}
.status{padding:12px 14px;border-radius:8px;border:1px solid var(--line);border-left:4px solid var(--c);background:rgba(255,255,255,.03)}
.status-code{font:600 .72rem var(--mono);letter-spacing:.16em;color:var(--c)}
.status-text{font-size:.98rem;margin-top:3px;line-height:1.4;color:var(--txt)}
.dx{display:grid;grid-template-columns:1fr 1fr;gap:10px;margin:12px 0 0}
.vitals{display:grid;grid-template-columns:1fr 1fr;gap:10px;margin:10px 0}
.dxbox{border:1px solid var(--line);border-radius:8px;padding:10px 12px;background:#0b1318}
.dxval{font:600 1.3rem var(--mono);color:#fff;margin-top:4px}
.ringbox{display:flex;align-items:center;gap:12px}
.ring{--p:0;--c:#19d3c5;width:74px;height:74px;border-radius:50%;flex:none;background:conic-gradient(var(--c) calc(var(--p) * 1%),#1b2630 0);display:grid;place-items:center;position:relative}
.ring::before{content:"";position:absolute;inset:8px;border-radius:50%;background:#0b1318}
.ring b{position:relative;font:600 .95rem var(--mono);color:#fff}
.flag{margin-top:6px;padding:9px 12px;border-radius:8px;border:1px solid #5a2530;background:rgba(255,92,108,.07);color:#ff9aa5;font:400 .76rem var(--mono);line-height:1.5}
.bar{height:6px;border-radius:4px;background:#1a2530;overflow:hidden}.bar>div{height:100%;border-radius:4px}
.row{display:grid;grid-template-columns:190px 1fr 48px;gap:10px;align-items:center;margin:8px 0;font:400 .78rem var(--mono);color:var(--txt)}
.row span:last-child{text-align:right}
.row2{display:flex;align-items:center;gap:10px;font:400 .78rem var(--mono)}.row2 .bar{flex:1}
.chip{display:inline-block;padding:2px 9px;border-radius:999px;font:600 .66rem var(--mono);letter-spacing:.1em;border:1px solid}
.chip.ok{color:var(--ok);border-color:#1f5a43;background:rgba(61,220,151,.08)}
.chip.warn{color:var(--warn);border-color:#6a4b0f;background:rgba(255,176,32,.08)}
.chip.bad{color:var(--bad);border-color:#5a2530;background:rgba(255,92,108,.08)}
.chip.info{color:var(--cy);border-color:#1f4a50;background:rgba(25,211,197,.08)}
.tbl{width:100%;border-collapse:collapse;font:400 .8rem var(--mono);color:var(--txt)}
.tbl th{text-align:left;color:var(--mut);font-weight:600;letter-spacing:.1em;font-size:.66rem;text-transform:uppercase;padding:6px 8px;border-bottom:1px solid var(--line)}
.tbl td{padding:8px;border-bottom:1px solid #15222b}
.scroll{max-height:440px;overflow:auto}
.steps{display:grid;grid-template-columns:repeat(5,1fr);gap:10px}
.step{border:1px solid var(--line);border-radius:10px;padding:12px;background:#0b1318}
.step .n{font:600 1.4rem var(--mono);color:var(--cy)}
.step .t{font:600 .78rem var(--mono);letter-spacing:.1em;color:#fff;margin:4px 0}
.cmp{display:grid;grid-template-columns:110px 1fr;gap:10px;align-items:center;margin:10px 0;font:400 .8rem var(--mono)}
.legend{display:flex;gap:16px;font:400 .72rem var(--mono);color:var(--mut);margin-bottom:6px}
.dot{display:inline-block;width:9px;height:9px;border-radius:50%;margin-right:6px}
@media (max-width:900px){.steps{grid-template-columns:1fr 1fr}.row{grid-template-columns:120px 1fr 44px}}
</style>"""
st.markdown(CSS, unsafe_allow_html=True)

# ====================================================================== sidebar and header
st.sidebar.markdown('<div class="sec">Instrument settings</div>', unsafe_allow_html=True)
weights = st.sidebar.text_input("Weights file", str(ROOT / "weights" / "best.pt"))
conf = st.sidebar.slider("Confidence threshold", 0.05, 0.9, 0.25, 0.05,
                         help="Lower = more detections, but more false alarms.")
show_diff = st.sidebar.checkbox("Show differential", value=True)
animate = st.sidebar.checkbox("Scan animation", value=True)
st.sidebar.markdown('<div class="note">Supported crops: banana 🍌 · chilli 🌶️ · radish 🌱 · groundnut 🥜 · cauliflower 🥦</div>',
                    unsafe_allow_html=True)


@st.cache_resource
def load(path):
    return YOLO(path)


online = Path(weights).exists()
model = load(weights) if online else None
st.markdown(H(f"""<div class="topbar"><div class="brand"><div class="logo">🌿</div><div>
    <div class="brand-name">PHYTOSCAN</div>
    <div class="brand-sub">PLANT DIAGNOSTIC UNIT · AI-ASSISTED FOLIAR SCREENING</div></div></div>
    <div class="pill {'on' if online else 'off'}">● MODEL {'ONLINE · ' + esc(Path(weights).name) if online else 'OFFLINE'}</div></div>"""),
    unsafe_allow_html=True)

tab_scan, tab_val, tab_prot = st.tabs(["◉  SCAN", "▤  VALIDATION", "ⓘ  PROTOCOL"])

# ====================================================================== tab: scan
with tab_scan:
    if model is None:
        st.warning(f"Weights not found at `{weights}`. Put best.pt in the weights folder.")
    else:
        st.markdown('<div class="sec">01 · Specimen input</div>', unsafe_allow_html=True)
        mode = st.radio("Source", ["Upload image", "Use camera"], horizontal=True, label_visibility="collapsed")
        file = (st.file_uploader("Leaf image", type=["jpg", "jpeg", "png"], label_visibility="collapsed")
                if mode == "Upload image" else st.camera_input("Capture a leaf", label_visibility="collapsed"))

        if not file:
            c1, c2 = st.columns([1.15, 1], gap="large")
            c1.markdown(IDLE_FRAME, unsafe_allow_html=True)
            c2.markdown(H("""<div class="panel"><div class="rep-head"><div><div class="rep-title">DIAGNOSTIC REPORT</div>
                <div class="note">Awaiting specimen</div></div></div>
                <div class="lbl">Tips for a good scan</div>
                <div class="note" style="margin-top:8px">· One leaf filling most of the frame<br>· Daylight, no strong shadows<br>
                · Keep the camera steady and in focus<br>· Banana, chilli, radish, groundnut or cauliflower only</div></div>"""),
                unsafe_allow_html=True)
        else:
            raw = file.getvalue()
            sid = "LF-" + hashlib.sha1(raw).hexdigest()[:6].upper()
            now = datetime.now().strftime("%Y-%m-%d %H:%M")
            img = ImageOps.exif_transpose(Image.open(io.BytesIO(raw))).convert("RGB")
            with st.spinner("Scanning specimen..."):
                t0 = time.perf_counter()
                res = model.predict(img, conf=conf, imgsz=640, verbose=False)[0]
                latency = (time.perf_counter() - t0) * 1000
                low = model.predict(img, conf=0.05, imgsz=640, verbose=False)[0] if show_diff else None

            dets = []
            for b in res.boxes:
                name = model.names[int(b.cls)]
                crop, disease = pretty(name)
                level, m = reliability(name)
                dets.append({"name": name, "crop": crop, "disease": disease, "conf": float(b.conf),
                             "healthy": "healthy" in name.lower(), "level": level, "map": m})
            dets.sort(key=lambda d: d["conf"], reverse=True)
            top = dets[0] if dets else None
            v = verdict(dets)

            annotated = Image.fromarray(res.plot(line_width=3)[:, :, ::-1])
            ann_b64 = to_b64(annotated)
            org_b64 = to_b64(img)

            st.markdown('<div class="sec">02 · Scan result</div>', unsafe_allow_html=True)
            left, right = st.columns([1.15, 1], gap="large")
            with left:
                view = st.radio("View", ["Annotated", "Original"], horizontal=True, label_visibility="collapsed")
                meta = f"{img.width}×{img.height} · {latency:.0f} ms · conf ≥ {conf:.2f}"
                st.markdown(scan_frame(ann_b64 if view == "Annotated" else org_b64, sid, meta, animate),
                            unsafe_allow_html=True)
                d1, d2 = st.columns(2)
                buf = io.BytesIO()
                annotated.save(buf, format="PNG")
                d1.download_button("⬇ ANNOTATED IMAGE", buf.getvalue(), file_name=f"{sid}.png",
                                   mime="image/png", use_container_width=True)
                d2.download_button("⬇ REPORT (HTML)", report_html(sid, now, v, dets, ann_b64, latency, Path(weights).name),
                                   file_name=f"report_{sid}.html", mime="text/html", use_container_width=True)
            with right:
                st.markdown(report_card(sid, now, v, top, dets, latency), unsafe_allow_html=True)

            if dets:
                st.markdown(findings_table(dets), unsafe_allow_html=True)
            if show_diff and low is not None and len(low.boxes):
                best = {}
                for b in low.boxes:
                    n = model.names[int(b.cls)]
                    best[n] = max(best.get(n, 0.0), float(b.conf))
                top_name = top["name"] if top else None
                alts = [(n, c) for n, c in sorted(best.items(), key=lambda kv: -kv[1]) if n != top_name][:4]
                if alts:
                    st.markdown(differential(alts), unsafe_allow_html=True)

# ====================================================================== tab: validation
with tab_val:
    st.markdown('<div class="sec">Held-out test set · 2,191 images · 4,305 labelled regions · 30 classes</div>',
                unsafe_allow_html=True)
    c1, c2 = st.columns(2, gap="large")
    rows = "".join(f"<tr><td>{m}</td><td>{a:.3f}</td><td>{b:.3f}</td></tr>" for m, a, b in OVERALL)
    c1.markdown(H(f"""<div class="panel"><div class="lbl" style="margin-bottom:8px">Baseline vs attention (CBAM)</div>
        <table class="tbl"><tr><th>Metric</th><th>YOLOv8n</th><th>+ CBAM</th></tr>{rows}</table>
        <div class="note" style="margin-top:10px">CBAM gave no measurable improvement: differences of about 0.005 mAP50
        are within the noise of one training run per model.</div></div>"""), unsafe_allow_html=True)
    cmp_rows = "".join(f"""<div class="cmp"><div>{n}</div><div>{bar(a, CY)}<div style="height:4px"></div>{bar(b, VIO)}</div></div>"""
                       for n, a, b in sorted(PER_CROP, key=lambda r: -r[1]))
    c2.markdown(H(f"""<div class="panel"><div class="lbl" style="margin-bottom:8px">mAP50 by crop</div>
        <div class="legend"><span><i class="dot" style="background:{CY}"></i>YOLOv8n</span><span><i class="dot" style="background:{VIO}"></i>+ CBAM</span></div>
        {cmp_rows}<div class="note">Chilli is weakest: few training images, and some classes have only 7 to 19 test images.</div></div>"""),
        unsafe_allow_html=True)

    cross_rows = "".join(f"<tr><td>{n}</td><td>{s:.3f}</td><td>{h:.3f}</td><td>{s - h:.3f}</td></tr>" for n, s, h in CROSS)
    st.markdown(H(f"""<div class="panel"><div class="lbl" style="margin-bottom:8px">Generalisation pilot: crop never seen in training (mAP50)</div>
        <table class="tbl"><tr><th>Held-out crop</th><th>Seen crops</th><th>Unseen crop</th><th>Drop</th></tr>{cross_rows}</table>
        <div class="note" style="margin-top:10px">All conditions merged into one "disease" class. Single run per crop, so indicative only.</div></div>"""),
        unsafe_allow_html=True)

    cls_rows = ""
    for n, val in sorted(TEST_MAP50.items(), key=lambda kv: kv[1]):
        crop, dis = pretty(n)
        lvl = reliability(n)[0]
        col = OK if lvl == "High" else WARN if lvl == "Medium" else BAD
        cls_rows += (f"<tr><td>{esc(crop)}</td><td>{esc(dis)}</td><td style='width:30%'><div class='row2'>{bar(val, col)}"
                     f"<span>{val:.2f}</span></div></td><td>{chip(lvl)}</td></tr>")
    st.markdown(H(f"""<div class="panel"><div class="lbl" style="margin-bottom:8px">Reliability per class (baseline, test mAP50, weakest first)</div>
        <div class="scroll"><table class="tbl"><tr><th>Crop</th><th>Condition</th><th>mAP50</th><th>Reliability</th></tr>{cls_rows}</table></div></div>"""),
        unsafe_allow_html=True)

# ====================================================================== tab: protocol
with tab_prot:
    st.markdown('<div class="sec">Scan protocol</div>', unsafe_allow_html=True)
    steps = [("01", "ACQUIRE", "A leaf photo is uploaded or captured."),
             ("02", "PREPARE", "Resized to 640 × 640 and normalised."),
             ("03", "EXTRACT", "A YOLOv8n CNN backbone builds multi-scale features."),
             ("04", "DETECT", "The head predicts boxes, a class (crop + condition) and a confidence."),
             ("05", "REPORT", "Results are combined with per-class reliability from our test set.")]
    st.markdown(H('<div class="steps">' + "".join(
        f'<div class="step"><div class="n">{n}</div><div class="t">{t}</div><div class="note">{d}</div></div>'
        for n, t, d in steps) + "</div>"), unsafe_allow_html=True)
    st.markdown(H("""<div class="panel" style="margin-top:14px"><div class="lbl" style="margin-bottom:8px">Data and limits</div>
        <div class="note">Trained on the Multi-Crop Disease Dataset (Mendeley Data, CC BY 4.0): field photos from Tamil Nadu, India,
        with bounding-box labels for banana, chilli, radish, groundnut and cauliflower.<br><br>
        · Only these five crops are supported; other plants will give wrong answers.<br>
        · Some classes are pests or deficiencies, not diseases (insect pest, whitefly, flea beetle, nutrition deficiency).<br>
        · The model often marks a whole leaf or large region rather than individual lesions.<br>
        · Different lighting, backgrounds or camera quality can lower accuracy.<br>
        · Student project. Decision support only, not a diagnosis.</div></div>"""), unsafe_allow_html=True)
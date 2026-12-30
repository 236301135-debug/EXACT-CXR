"""EXACT-CXR final Streamlit interface.

Official predictor: EXACT-Net Ensemble E (8 checkpoints). Research-use only.
This app intentionally uses only the official final model path; legacy
Step-11/XRV prediction outputs are not shown to avoid conflicting scores.
"""
from __future__ import annotations

import html
import io
import time
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
import streamlit as st
import torch
from PIL import Image
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import mm
from reportlab.platypus import Image as PDFImage
from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

from src.augmentation import eval_transform
from src.final_predictor import CLASS_NAMES, MEMBERS, load_final_ensemble

BASE_DIR = Path(__file__).resolve().parent
LOGO_PATH = BASE_DIR / "gemini-svg.png"
DEVICE = torch.device("cpu")
# Exploratory image-level F1 cutoffs derived from validation only. Validation
# sensitivity was low; these flags are not diagnostic and cannot rule out disease.
EXPLORATORY_CUTOFFS = {"Pneumonia": 0.176866194125, "Cardiomegaly": 0.4862473828125}
VALIDATION_CUTOFF_STATS = {
    "Pneumonia": {"sensitivity": 0.118, "specificity": 0.990, "positives": 17},
    "Cardiomegaly": {"sensitivity": 0.150, "specificity": 0.990, "positives": 60},
}
OFFICIAL_TEST_STATS = {
    "Pneumonia": {"image_auroc": 0.719, "image_ci": "0.615–0.805", "image_auprc": 0.038,
                  "patient_max_auroc": 0.840, "patient_ci": "0.735–0.926", "patient_max_auprc": 0.189,
                  "test_positive_images": 23, "test_positive_patients": 17},
    "Cardiomegaly": {"image_auroc": 0.833, "image_ci": "0.773–0.881", "image_auprc": 0.173,
                     "patient_max_auroc": 0.883, "patient_ci": "0.827–0.932", "patient_max_auprc": 0.345,
                     "test_positive_images": 58, "test_positive_patients": 36},
}
ENSEMBLE_MEMBER_LABELS = [
    "EXACT-Net v1 · Exp06 best", "EXACT-Net v1 · Exp06 last",
    "DenseNet121 baseline · Exp07 best", "DenseNet121 baseline · Exp07 last",
    "EXACT-Net + ReLU · Exp08 best", "EXACT-Net + ReLU · Exp08 last",
    "EXACT-Net clean-label ASL · Exp09 best", "EXACT-Net clean-label ASL · Exp09 last",
]
LOGO_PATH = BASE_DIR / "gemini-svg.png"

st.set_page_config(
    page_title="EXACT-CXR | EXACT-Net",
    page_icon="🩻",
    layout="wide",
    initial_sidebar_state="collapsed",
)

st.markdown("""
<style>
  .block-container {max-width: 1180px; padding-top: 1.4rem; padding-bottom: 2rem;}
  .hero {padding: 1.1rem 1.4rem; border-radius: 16px; background: linear-gradient(120deg,#0f172a,#164e63); color: white; margin-bottom: 1rem;}
  .hero h1 {margin:0; font-size:2rem; color:white;}
  .hero p {margin:.35rem 0 0; color:#dbeafe;}
  .model-card {border:1px solid #dbeafe; background:#f8fafc; border-radius:14px; padding:1rem 1.2rem; margin:.6rem 0 1.1rem;}
  .score-card {border:1px solid #dbeafe; border-left:5px solid #0284c7; background:white; border-radius:12px; padding:1rem; min-height:130px;}
  .score-name {font-size:.92rem; color:#475569; font-weight:700;}
  .score-value {font-size:2rem; line-height:1.2; color:#0f172a; font-weight:800; margin:.3rem 0;}
  .score-note {font-size:.78rem; color:#64748b;}
  .section-title {font-size:1.25rem; font-weight:800; color:#0f172a; border-bottom:2px solid #e2e8f0; padding-bottom:.4rem; margin:1.6rem 0 .8rem;}
  .small-note {font-size:.85rem; color:#475569;}
  .status-positive {color:#9a3412; font-weight:700;}
  .status-negative {color:#334155; font-weight:700;}
  .footer {text-align:center; color:#64748b; font-size:.78rem; border-top:1px solid #e2e8f0; margin-top:2rem; padding-top:1rem;}
</style>
""", unsafe_allow_html=True)

if LOGO_PATH.exists():
    _logo_col, _brand_col = st.columns([0.11, 0.89], vertical_alignment="center")
    with _logo_col:
        st.image(str(LOGO_PATH), width=72)


@st.cache_resource
def get_ensemble():
    return load_final_ensemble(device=DEVICE)


def cam_from_exactnet(model, tensor, class_idx: int) -> np.ndarray:
    """Grad-CAM from one differentiable EXACT-Net member; coarse attention only."""
    captured = {}

    def forward_hook(_module, _inputs, output):
        captured["activation"] = output

    def backward_hook(_module, _grad_input, grad_output):
        captured["gradient"] = grad_output[0]

    layer = model.features.denseblock4
    h1 = layer.register_forward_hook(forward_hook)
    h2 = layer.register_full_backward_hook(backward_hook)
    try:
        model.zero_grad(set_to_none=True)
        x = tensor.unsqueeze(0).detach().clone().requires_grad_(True)
        logits = model(x)
        logits[0, class_idx].backward()
        act = captured["activation"].detach()[0]
        grad = captured["gradient"].detach()[0]
        weights = grad.mean(dim=(1, 2))
        cam = torch.relu((weights[:, None, None] * act).sum(dim=0)).cpu().numpy()
        cam = cv2.resize(cam.astype(np.float32), (224, 224), interpolation=cv2.INTER_CUBIC)
        cam = np.maximum(cam, 0)
        maximum = float(cam.max())
        if maximum > 0:
            cam /= maximum
        return np.clip(cam, 0, 1)
    finally:
        h1.remove()
        h2.remove()
        model.zero_grad(set_to_none=True)


def region_description(cam: np.ndarray) -> str:
    """Report a coarse image-grid region; do not imply anatomical lesion location."""
    if not np.isfinite(cam).all() or float(cam.max()) <= 1e-8:
        return "No stable attention focus was detected."
    cutoff = max(0.35 * float(cam.max()), float(np.percentile(cam, 88)))
    ys, xs = np.where(cam >= cutoff)
    if len(xs) == 0:
        return "No stable attention focus was detected."
    cx, cy = float(xs.mean()) / cam.shape[1], float(ys.mean()) / cam.shape[0]
    col = min(2, int(cx * 3))
    row = min(2, int(cy * 3))
    horizontal = ("image-left", "image-center", "image-right")[col]
    vertical = ("upper", "middle", "lower")[row]
    box = (float(xs.min()) / cam.shape[1], float(ys.min()) / cam.shape[0],
           float(xs.max() + 1) / cam.shape[1], float(ys.max() + 1) / cam.shape[0])
    return (f"Attention focus: {vertical}, {horizontal}; approximate image box "
            f"x={box[0]:.2f}–{box[2]:.2f}, y={box[1]:.2f}–{box[3]:.2f}. "
            "Not a lesion boundary or anatomical localization.")


def make_attention_overlay(image_rgb: np.ndarray, cam: np.ndarray) -> np.ndarray:
    """Grid, heat overlay, and contour; visualization only, not segmentation."""
    base = np.uint8(np.clip(image_rgb, 0, 1) * 255)
    smooth = cv2.GaussianBlur(cam.astype(np.float32), (0, 0), 2.0)
    heat = cv2.applyColorMap(np.uint8(np.clip(smooth, 0, 1) * 255), cv2.COLORMAP_JET)
    heat = cv2.cvtColor(heat, cv2.COLOR_BGR2RGB)
    result = cv2.addWeighted(base, 0.62, heat, 0.38, 0)
    h, w = result.shape[:2]
    grid_color = (245, 245, 245)
    for i in (1, 2):
        cv2.line(result, (i*w//3, 0), (i*w//3, h-1), grid_color, 1, cv2.LINE_AA)
        cv2.line(result, (0, i*h//3), (w-1, i*h//3), grid_color, 1, cv2.LINE_AA)
    if float(smooth.max()) > 1e-8:
        mask = np.uint8(smooth >= max(0.45 * float(smooth.max()), float(np.percentile(smooth, 90)))) * 255
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if contours:
            cnt = max(contours, key=cv2.contourArea)
            if cv2.contourArea(cnt) > 1:
                x, y, bw, bh = cv2.boundingRect(cnt)
                cv2.rectangle(result, (x, y), (x+bw, y+bh), (255, 255, 255), 1, cv2.LINE_AA)
    return result


def classify_flag(name: str, score: float) -> str:
    cutoff = EXPLORATORY_CUTOFFS[name]
    return ("Above exploratory validation cutoff — review" if score >= cutoff
            else "Below exploratory cutoff — does NOT rule out")


def render_html_table(headers, rows):
    """Small static UI table; avoids Streamlit/PyArrow dataframe conversion."""
    th = "".join(f"<th>{html.escape(str(x))}</th>" for x in headers)
    tr = []
    for row in rows:
        cells = "".join(f"<td>{html.escape(str(x))}</td>" for x in row)
        tr.append(f"<tr>{cells}</tr>")
    body = "".join(tr)
    return (
        "<div style='overflow-x:auto;border:1px solid #dbe3ec;border-radius:10px;margin:.4rem 0 1rem;'>"
        "<table style='border-collapse:collapse;width:100%;font-size:.88rem;background:#fff;'>"
        f"<thead><tr style='background:#eaf3f8;text-align:left;'>{th}</tr></thead>"
        f"<tbody>{body}</tbody></table></div>"
    )


def make_final_pdf(original: Image.Image, filename: str, scores: dict,
                   heatmaps: dict, regions: dict, technical: dict) -> bytes:
    buf = io.BytesIO()
    doc = SimpleDocTemplate(buf, pagesize=A4, rightMargin=16*mm, leftMargin=16*mm,
                            topMargin=16*mm, bottomMargin=16*mm,
                            title="EXACT-CXR Ensemble E Research Output")
    styles = getSampleStyleSheet()
    story = []
    if LOGO_PATH.exists():
        logo_buf = io.BytesIO(LOGO_PATH.read_bytes())
        story.append(PDFImage(logo_buf, width=22*mm, height=22*mm))
    story += [
        Paragraph("EXACT-CXR · EXACT-Net", styles["Title"]),
        Paragraph("Official predictor: Ensemble E (8-checkpoint average)", styles["Heading2"]),
        Paragraph("Research-use output only. Scores are uncalibrated model scores, not clinical risks. "
                  "Attention maps are not lesion segmentations or confirmed disease locations.", styles["BodyText"]),
        Spacer(1, 8), Paragraph(f"Uploaded image: {filename}", styles["BodyText"]),
        Spacer(1, 8),
    ]
    rows = [["Target", "Uncalibrated score", "Exploratory status" ]]
    for name in CLASS_NAMES:
        rows.append([name, f"{scores[name]:.1%}", classify_flag(name, scores[name])])
    table = Table(rows, colWidths=[40*mm, 42*mm, 88*mm])
    table.setStyle(TableStyle([
        ("BACKGROUND", (0,0), (-1,0), colors.HexColor("#075985")),
        ("TEXTCOLOR", (0,0), (-1,0), colors.white),
        ("FONTNAME", (0,0), (-1,0), "Helvetica-Bold"),
        ("GRID", (0,0), (-1,-1), .4, colors.HexColor("#cbd5e1")),
        ("BACKGROUND", (0,1), (-1,-1), colors.HexColor("#f8fafc")),
        ("PADDING", (0,0), (-1,-1), 7),
    ]))
    story += [table, Spacer(1, 10), Paragraph("Technical parameters & benchmark", styles["Heading2"])]
    tech_rows = [[Paragraph("Parameter", styles["BodyText"]), Paragraph("Value", styles["BodyText"])]]
    for key, value in technical.items():
        tech_rows.append([Paragraph(str(key), styles["BodyText"]), Paragraph(str(value), styles["BodyText"])])
    tech_table = Table(tech_rows, colWidths=[48*mm, 122*mm], repeatRows=1)
    tech_table.setStyle(TableStyle([
        ("BACKGROUND", (0,0), (-1,0), colors.HexColor("#e2e8f0")),
        ("GRID", (0,0), (-1,-1), .35, colors.HexColor("#cbd5e1")),
        ("VALIGN", (0,0), (-1,-1), "TOP"),
        ("PADDING", (0,0), (-1,-1), 5),
    ]))
    story += [tech_table, Spacer(1, 10), Paragraph("Original uploaded image", styles["Heading2"])]
    img_buf = io.BytesIO()
    original.convert("RGB").save(img_buf, format="PNG")
    img_buf.seek(0)
    story.append(PDFImage(img_buf, width=82*mm, height=82*mm))
    for name in CLASS_NAMES:
        hb = io.BytesIO()
        Image.fromarray(heatmaps[name]).save(hb, format="PNG")
        hb.seek(0)
        story += [Spacer(1, 8), Paragraph(f"{name} — model attention (not a lesion mask)", styles["Heading2"]),
                  PDFImage(hb, width=82*mm, height=82*mm), Paragraph(regions[name], styles["BodyText"])]
    story += [Spacer(1, 10), Paragraph("If neither target is flagged, this does not establish that the image is normal "
                                      "or that no disorder is present. Obtain qualified clinical interpretation.", styles["BodyText"])]
    doc.build(story)
    return buf.getvalue()


# ---------------------- PAGE HEADER / MODEL CARD -----------------------
_logo_col, _hero_col = st.columns([0.12, 0.88], vertical_alignment="center")
with _logo_col:
    if LOGO_PATH.exists():
        st.image(str(LOGO_PATH), width=86)
with _hero_col:
    st.markdown("""
    <div class="hero"><h1>EXACT-CXR · EXACT-Net</h1><p>Official final predictor: Ensemble E · Pneumonia &amp; Cardiomegaly research scores</p></div>
    """, unsafe_allow_html=True)
st.markdown("""
<div class="model-card">
  <strong>Model:</strong> 8-checkpoint probability ensemble (EXACT-Net variants + DenseNet121 baseline).<br>
  <strong>Held-out benchmark:</strong> image AUROC Pneumonia 0.719 / Cardiomegaly 0.833 · patient-max 0.840 / 0.883.<br>
  <span class="small-note">Research prototype only. Scores are uncalibrated and not diagnoses. Heatmaps show coarse model attention, not confirmed lesions.</span>
</div>
""", unsafe_allow_html=True)

uploaded = st.file_uploader("Upload frontal chest X-ray", type=["png", "jpg", "jpeg", "tif", "tiff"],
                             help="PNG/JPG/TIFF. Frontal view recommended.")

if uploaded is None:
    st.info("Upload an X-ray to view the final scores, attention overlays, technical details, and PDF output.")
    st.stop()

# Timed research-use disclaimer (5 sec) immediately after upload, before inference.
_upload_id = f"{uploaded.name}_{uploaded.size}"
if st.session_state.get("disclaimer_upload_id") != _upload_id:
    st.session_state["disclaimer_upload_id"] = _upload_id
    _disclaimer = st.empty()
    _disclaimer.markdown("""
    <div style="position:fixed;inset:0;background:rgba(15,23,42,.78);z-index:999999;
                display:flex;align-items:center;justify-content:center;padding:20px;">
      <div style="max-width:620px;background:white;border-radius:18px;padding:28px 32px;
                  box-shadow:0 20px 60px rgba(0,0,0,.35);color:#0f172a;">
        <div style="font-size:1.35rem;font-weight:800;margin-bottom:12px;">Research-use disclaimer</div>
        <div style="font-size:1rem;line-height:1.65;color:#334155;">
          EXACT-CXR is not a medical device. Scores are uncalibrated model outputs;
          attention maps are not lesion segmentations. Low scores do not rule out disease.
          A qualified clinician must interpret the X-ray and confirm any finding.
        </div>
        <div style="margin-top:18px;color:#0369a1;font-weight:700;">Analysis will continue in 5 seconds…</div>
      </div>
    </div>
    """, unsafe_allow_html=True)
    time.sleep(5)
    _disclaimer.empty()

try:
    with st.spinner("Analyzing image with final Ensemble E and preparing attention maps..."):
        uploaded.seek(0)
        original = Image.open(uploaded).convert("L")
        tensor = eval_transform(original.copy()).to(DEVICE)
        display = original.copy()
        models = get_ensemble()
        raw_scores = models.predict(tensor)[0]
        scores = {CLASS_NAMES[i]: float(raw_scores[i]) for i in range(len(CLASS_NAMES))}
        # Grad-CAM is generated from one differentiable EXACT-Net member;
        # the displayed disease score remains the 8-model ensemble average.
        exact_member = next(m for m in models.models if hasattr(m, "features") and hasattr(m, "classifier") and hasattr(m.classifier, "fusion"))
        cams = {name: cam_from_exactnet(exact_member, tensor, i) for i, name in enumerate(CLASS_NAMES)}
        image_array = tensor.detach().cpu().numpy()
        mean = np.asarray([.485, .456, .406], dtype=np.float32)[:, None, None]
        std = np.asarray([.229, .224, .225], dtype=np.float32)[:, None, None]
        processed_rgb = np.clip((image_array * std + mean).transpose(1, 2, 0), 0, 1)
        heatmaps = {name: make_attention_overlay(processed_rgb, cams[name]) for name in CLASS_NAMES}
        regions = {name: region_description(cams[name]) for name in CLASS_NAMES}
        gray = np.asarray(display.convert("L"), dtype=np.float32)
        quality = {
            "Laplacian variance": float(cv2.Laplacian(gray, cv2.CV_32F).var()),
            "Grayscale contrast SD": float(gray.std()),
            "Grayscale mean intensity": float(gray.mean()),
        }
        member_names = [Path(path).name for _arch, path in MEMBERS]
        technical = {
            "Input size / mode": f"{display.width}×{display.height} px / {display.mode}",
            "Model input tensor": f"{tuple(tensor.shape)} · {tensor.dtype} · range [{tensor.min().item():.3f}, {tensor.max().item():.3f}]",
            "Preprocessing": "Grayscale → aspect-preserving resize/pad 224×224 → RGB → ImageNet normalization",
            "Ensemble": "8 checkpoint probability average; class order Pneumonia, Cardiomegaly",
            "Ensemble checkpoint members": ", ".join(member_names),
            "Localization method": "Grad-CAM from EXACT-Net v1 denseblock4 (one ensemble member); last feature map 7×7, upsampled to 224×224",
            "Localization limitation": "Coarse attention only; not a lesion mask or validated anatomical location",
            "Score interpretation": "Uncalibrated model score; not a clinical probability or diagnosis",
            "Pneumonia validation cutoff / Sens / Spec": f"{EXPLORATORY_CUTOFFS['Pneumonia']:.3f} / {VALIDATION_CUTOFF_STATS['Pneumonia']['sensitivity']:.3f} / {VALIDATION_CUTOFF_STATS['Pneumonia']['specificity']:.3f} (n+={VALIDATION_CUTOFF_STATS['Pneumonia']['positives']})",
            "Cardiomegaly validation cutoff / Sens / Spec": f"{EXPLORATORY_CUTOFFS['Cardiomegaly']:.3f} / {VALIDATION_CUTOFF_STATS['Cardiomegaly']['sensitivity']:.3f} / {VALIDATION_CUTOFF_STATS['Cardiomegaly']['specificity']:.3f} (n+={VALIDATION_CUTOFF_STATS['Cardiomegaly']['positives']})",
            "Input Laplacian variance": f"{quality['Laplacian variance']:.2f}",
            "Input grayscale contrast SD": f"{quality['Grayscale contrast SD']:.2f}",
            "Input grayscale mean": f"{quality['Grayscale mean intensity']:.2f}",
            "Official held-out test image AUROC": "Pneumonia 0.719 [0.615–0.805]; Cardiomegaly 0.833 [0.773–0.881]",
            "Official held-out test patient-max AUROC": "Pneumonia 0.840 [0.735–0.926]; Cardiomegaly 0.883 [0.827–0.932]",
            "Weak-label limitation": "NIH report-derived labels; unannotated does not mean disease absent",
        }
        pdf_data = make_final_pdf(display, uploaded.name, scores, heatmaps, regions, technical)
except Exception as exc:
    st.error("Final model inference failed. Check the deployment log for details.")
    st.exception(exc)
    st.stop()

# ------------------------------ RESULTS -------------------------------
st.markdown('<div class="section-title">Final Ensemble E scores</div>', unsafe_allow_html=True)
c1, c2 = st.columns(2)
for col, name in [(c1, "Pneumonia"), (c2, "Cardiomegaly")]:
    with col:
        st.markdown(f"""<div class="score-card"><div class="score-name">{name} · uncalibrated model score</div>
        <div class="score-value">{scores[name]:.1%}</div><div class="score-note">{classify_flag(name, scores[name])} · exploratory validation cutoff {EXPLORATORY_CUTOFFS[name]:.3f}</div></div>""", unsafe_allow_html=True)

if all(scores[n] < EXPLORATORY_CUTOFFS[n] for n in CLASS_NAMES):
    st.warning("Neither target exceeded its exploratory cutoff. This means only ‘neither target flagged by this model’; "
               "it does NOT mean ‘no disorder’ and does not rule out disease or other findings.")
else:
    flagged = [n for n in CLASS_NAMES if scores[n] >= EXPLORATORY_CUTOFFS[n]]
    st.info("Exploratory target flag(s): " + ", ".join(flagged) + ". Requires expert image review; not a diagnosis.")

st.markdown('<div class="section-title">Uploaded X-ray &amp; model attention regions</div>', unsafe_allow_html=True)
cols = st.columns(3)
with cols[0]:
    st.image(display, caption=f"Original input · {uploaded.name}", use_container_width=True)
for i, name in enumerate(CLASS_NAMES, start=1):
    with cols[i]:
        st.image(heatmaps[name], caption=f"{name} attention overlay · red = stronger relative attention", use_container_width=True)
        st.caption(regions[name])
st.caption("The 3×3 grid/contour is a coarse visualization of Grad-CAM from one EXACT-Net member. "
           "Scores are averaged across the 8-member ensemble. It is not a lesion mask; localization accuracy has not been validated.")

# ------------------------ TECHNICAL DETAILS ---------------------------
st.markdown('<div class="section-title">Technical details &amp; full result parameters</div>', unsafe_allow_html=True)
t1, t2, t3 = st.columns(3)
with t1:
    st.markdown("**Input & preprocessing**")
    st.write(f"File: {uploaded.name}")
    st.write(f"Original: {original.width} × {original.height} px · mode {original.mode}")
    st.write(f"Tensor: {tuple(tensor.shape)} · {tensor.dtype} · range [{tensor.min().item():.3f}, {tensor.max().item():.3f}]")
    st.write(f"Laplacian variance: {quality['Laplacian variance']:.2f}")
    st.write(f"Grayscale mean / contrast SD: {quality['Grayscale mean intensity']:.2f} / {quality['Grayscale contrast SD']:.2f}")
with t2:
    st.markdown("**Score & cutoff interpretation**")
    st.write("Scores are uncalibrated ensemble outputs—not clinical probabilities.")
    st.write(f"Pneumonia cutoff {EXPLORATORY_CUTOFFS['Pneumonia']:.3f}: validation sensitivity {VALIDATION_CUTOFF_STATS['Pneumonia']['sensitivity']:.1%}, specificity {VALIDATION_CUTOFF_STATS['Pneumonia']['specificity']:.1%} (17 positive images).")
    st.write(f"Cardiomegaly cutoff {EXPLORATORY_CUTOFFS['Cardiomegaly']:.3f}: validation sensitivity {VALIDATION_CUTOFF_STATS['Cardiomegaly']['sensitivity']:.1%}, specificity {VALIDATION_CUTOFF_STATS['Cardiomegaly']['specificity']:.1%} (60 positive images).")
    st.write("Cutoffs are exploratory only. Below cutoff ≠ disease absent; this model has no normal/no-disorder class.")
with t3:
    st.markdown("**Localization method & limits**")
    st.write("Grad-CAM from one differentiable EXACT-Net member (denseblock4); final score averages 8 members.")
    st.write("Feature map is 7×7, resized for display; 3×3 grid/contour is coarse attention only.")
    st.write("Heatmap region is not a lesion mask, anatomical localization, or validated explanation.")

st.markdown("**Ensemble members**")
_member_rows = [[i + 1, arch, Path(path).name] for i, (arch, path) in enumerate(MEMBERS)]
st.markdown(render_html_table(["Member", "Architecture", "Checkpoint"], _member_rows), unsafe_allow_html=True)

st.markdown("**Official held-out benchmark (test set; unrelated to this uploaded image)**")
_benchmark_rows = [
    [name, f"{stats['image_auroc']:.3f} [{stats['image_ci']}]", f"{stats['image_auprc']:.3f}",
     f"{stats['patient_max_auroc']:.3f} [{stats['patient_ci']}]", f"{stats['patient_max_auprc']:.3f}",
     f"{stats['test_positive_images']} images / {stats['test_positive_patients']} patients"]
    for name, stats in OFFICIAL_TEST_STATS.items()
]
st.markdown(render_html_table(
    ["Target", "Image AUROC [95% CI]", "Image AUPRC", "Patient-max AUROC [95% CI]", "Patient-max AUPRC", "Test positives"],
    _benchmark_rows,
), unsafe_allow_html=True)
st.warning("NIH labels are report-derived weak labels: an unannotated finding is not a verified negative. "
            "A low score cannot rule out disease. This research prototype must not guide care without qualified clinician review.")

# ------------------------------- PDF ----------------------------------
st.markdown('<div class="section-title">Download report</div>', unsafe_allow_html=True)
st.download_button("📄 Download Ensemble E PDF report", data=pdf_data,
                   file_name=f"EXACT_CXR_EnsembleE_{datetime.now().strftime('%Y%m%d_%H%M%S')}.pdf",
                   mime="application/pdf", type="primary", use_container_width=True)

st.markdown('<div class="footer">EXACT-CXR · Research-use prototype · Not a medical device · All predictions require qualified clinical interpretation</div>', unsafe_allow_html=True)

"""Streamlit UI for ID card detection, OCR and form verification.

Run:  venv-gpu\\Scripts\\streamlit run app.py
"""

import json
import os

import cv2
import numpy as np
import pandas as pd
import streamlit as st

from verification import (
    BLOOD_GROUPS, CROP_LOW_RES_WIDTH, DOC_LABELS, FIELD_LABELS, FORM_FIELDS, INDIAN_STATES,
    LOCATOR_CONF, LOCATOR_MODEL_PATH, MAX_PDF_PAGES, MIN_DOC_POINTS, VEHICLE_CLASSES,
    PdfPasswordError, is_pdf, load_pdf_pages,
)
from verification_2 import DEFAULT_FIELD_MODEL, FIELD_MODELS, LOCATOR_POINTS, IDCardVerifier

st.set_page_config(page_title="ID card verification", page_icon=":material/badge:", layout="wide")

DECISION_UI = {
    "VERIFIED": (st.success, ":material/verified:", "Verified"),
    "NEEDS_REVIEW": (st.warning, ":material/rate_review:", "Needs manual review"),
    "REJECTED": (st.error, ":material/cancel:", "Rejected"),
    "INVALID_INPUT": (st.error, ":material/edit_off:", "Invalid form input"),
    "NOT_ID_CARD": (st.info, ":material/credit_card_off:", "None: not an Aadhaar, PAN or driving licence"),
}
STATUS_ICON = {"MATCH": "✅ MATCH", "PARTIAL": "🟠 PARTIAL", "LOW_CONFIDENCE": "🟠 LOW_CONFIDENCE",
               "MISMATCH": "❌ MISMATCH", "INVALID_INPUT": "⛔ INVALID_INPUT", "NOT_FOUND": "⚪ NOT_FOUND"}

PLACEHOLDERS = {
    "name": "As printed on the card, e.g. Man Singh",
    "father_name": "e.g. Sada Ram Bhardwaj",
    "aadhaar_number": "12 digits, e.g. 4286 1942 4629",
    "vid": "16 digits (optional)",
    "pan_number": "e.g. ABCPE1234F",
    "dl_number": "e.g. MH12 20110012345",
    "dob": "DD/MM/YYYY",
}
MAX_CHARS = {"aadhaar_number": 14, "vid": 19, "pan_number": 10, "dl_number": 18, "dob": 10, "name": 100,
             "father_name": 100}


@st.cache_resource(show_spinner="Loading YOLOv8 model and EasyOCR...")
def load_verifier(conf: float, use_locator: bool) -> IDCardVerifier:
    return IDCardVerifier(conf=conf, use_locator=use_locator)


@st.cache_data(show_spinner="Opening PDF...", max_entries=4)
def pdf_preview(data: bytes, password: str | None):
    """Rendered pages (RGB) and total page count of an uploaded PDF."""
    pages, total = load_pdf_pages(data, password, max_pages=MAX_PDF_PAGES)
    return [(p["number"], cv2.cvtColor(p["image"], cv2.COLOR_BGR2RGB), bool(p["text_lines"])) for p in pages], total


def form_input(field: str, doc: str):
    key = f"{doc}_{field}"
    label = FIELD_LABELS[field]
    if field == "gender":
        return st.selectbox(label, ["Male", "Female", "Transgender"], index=None, key=key,
                            placeholder="Select gender")
    if field == "blood_group":
        return st.selectbox(label, sorted(BLOOD_GROUPS), index=None, key=key, placeholder="Select blood group")
    if field == "state":
        return st.selectbox(label, sorted(s.title() for s in INDIAN_STATES), index=None, key=key,
                            placeholder="Select state")
    if field == "vehicle_type":
        picked = st.multiselect(label, sorted(VEHICLE_CLASSES), key=key, placeholder="Select vehicle classes")
        return " ".join(picked)
    if field == "address":
        return st.text_area(label, key=key, placeholder="Full address including the 6-digit PIN code",
                            height=100)
    return st.text_input(label, key=key, placeholder=PLACEHOLDERS.get(field, ""),
                         max_chars=MAX_CHARS.get(field))


# ------------------------------------------------------------------ sidebar
with st.sidebar:
    st.header("Settings")
    conf = st.slider("Detection confidence threshold", 0.10, 0.90, 0.35, 0.05)
    show_rejected = st.toggle("Show rejected boxes", value=True)
    auto_orient = st.toggle("Auto-fix orientation", value=True,
                            help="Flatten perspective, straighten tilt and turn the card upright "
                                 "(0/90/180/270) before reading it.")
    locator_available = os.path.exists(LOCATOR_MODEL_PATH)
    use_locator = st.toggle("Read located cards separately", value=locator_available,
                            disabled=not locator_available,
                            help="The card locator runs first: it finds each card in the image (e.g. the two "
                                 "cut-out cards on an e-Aadhaar letter), crops it at full resolution and the "
                                 "field model reads each card on its own. With no card found, or one card "
                                 "filling the image, the whole image is read.")
    if not locator_available:
        st.caption("Card locator weights not found, so only the whole image is read.")
    st.caption(f"Field model: `{os.path.relpath(FIELD_MODELS[DEFAULT_FIELD_MODEL], os.path.dirname(os.path.abspath(__file__)))}` "
               f"({DEFAULT_FIELD_MODEL}). Card locator: `locator_v8n-2` (YOLOv8n). OCR: EasyOCR (English).")
    with st.expander("Field rules"):
        st.markdown(
            "- **Name / father name**: letters A-Z / a-z and single spaces only, at least 2 letters\n"
            "- **Aadhaar**: exactly 12 digits, cannot start with 0 or 1, must pass the Verhoeff checksum\n"
            "- **VID**: exactly 16 digits\n"
            "- **PAN**: 5 letters + 4 digits + 1 letter; 4th letter = holder type (P, C, H, F, A, T, B, L, J, G)\n"
            "- **DL**: 2-letter state code + 2-digit RTO + 4-digit year + 7 digits (15 chars)\n"
            "- **Date of birth**: real date, DD/MM/YYYY, not in the future, age ≤ 120 (≥ 16 for DL)\n"
            "- **Address**: at least 10 letters/digits with a 6-digit PIN code\n"
            "- **Blood group**: A±, B±, AB±, O±")

# ------------------------------------------------------------------ main
st.title("ID card verification")
st.caption("Upload an Aadhaar, PAN or driving licence image or PDF, fill in the form, and compare the details "
           "with what is printed on the card. Pick **None / other card** for any other card. "
           "The card type is decided from evidence that checks out (a valid ID number, words printed on the "
           "card, fields whose text passes the field rules), not from the model's card-box class.")

doc = st.segmented_control("Document type", list(DOC_LABELS), default="aadhaar",
                           format_func=DOC_LABELS.get, key="doc_type")
doc = doc or "aadhaar"

left, right = st.columns([1, 1], gap="large")
with left:
    upload = st.file_uploader("Card image or PDF", type=["jpg", "jpeg", "png", "bmp", "webp", "pdf"])
    manual_rotation = st.segmented_control(
        "Rotate before checking", [0, 90, 180, 270], default=0, key="manual_rotation",
        format_func=lambda d: "None" if d == 0 else f"{d}° clockwise",
        help="Manual fallback if the automatic orientation fix gets it wrong.") or 0
    upload_is_pdf = upload is not None and is_pdf(upload.getvalue())
    pdf_password, pdf_page, pdf_ok = None, None, True
    if upload_is_pdf:
        pdf_password = st.text_input(
            "PDF password (if protected)", type="password", key="pdf_password",
            help="A downloaded e-Aadhaar is protected: first 4 letters of the name in CAPITALS + year of "
                 "birth, e.g. ASHA1990.") or None
        try:
            pages, total = pdf_preview(upload.getvalue(), pdf_password)
        except PdfPasswordError as exc:
            pdf_ok = False
            st.warning(str(exc), icon=":material/lock:")
        except ValueError as exc:
            pdf_ok = False
            st.error(str(exc))
        else:
            pdf_page = st.selectbox(
                "Page to check", [None] + [n for n, _, _ in pages],
                format_func=lambda n: f"Best page (auto, first {len(pages)} of {total})" if n is None
                else f"Page {n}", key="pdf_page")
            for n, rgb, has_text in pages if pdf_page is None else [p for p in pages if p[0] == pdf_page]:
                st.image(IDCardVerifier._rot90(rgb, manual_rotation),
                         caption=f"PDF page {n} of {total}" + (" (has a text layer)" if has_text else ""),
                         alt=f"Uploaded PDF page {n}")
    elif upload is not None:
        preview = cv2.imdecode(np.frombuffer(upload.getvalue(), np.uint8), cv2.IMREAD_COLOR)
        if preview is None:
            st.error("This file is not a readable image.")
        else:
            preview = IDCardVerifier._rot90(preview, manual_rotation)
            st.image(cv2.cvtColor(preview, cv2.COLOR_BGR2RGB),
                     caption="Uploaded image" + (f" (rotated {manual_rotation}°)" if manual_rotation else ""),
                     alt="Uploaded ID card image")

with right:
    with st.form(f"form_{doc}"):
        st.subheader(f"{DOC_LABELS[doc]} details")
        if doc == "none":
            st.caption("No details to fill in. The image is checked for a valid Aadhaar, PAN or driving "
                       "licence number and their printed keywords; if none is found it is reported as "
                       "None / other card.")
        values = {field: form_input(field, doc) for field in FORM_FIELDS[doc]}
        submitted = st.form_submit_button("Verify", icon=":material/fact_check:", type="primary",
                                          width="stretch")

if submitted:
    if upload is None:
        st.warning("Upload a card image or PDF first.", icon=":material/upload:")
    elif upload_is_pdf and not pdf_ok:
        st.warning("Enter the correct PDF password first.", icon=":material/lock:")
    else:
        form = {k: v for k, v in values.items() if v not in (None, "")}
        if doc == "none":
            form = {}  # still run verification so the user gets a None / other-card decision
        verifier = load_verifier(conf, use_locator)
        with st.spinner("Detecting fields and reading text..."):
            try:
                report, img_used = verifier.process(upload.getvalue(), form if doc == "none" else (form or None),
                                                    expected_doc_type=doc,
                                                    auto_orient=auto_orient, manual_rotation=manual_rotation,
                                                    pdf_password=pdf_password, pdf_page=pdf_page)
            except ValueError as exc:  # unreadable image, bad PDF, wrong PDF password
                st.error(f"Could not read the file: {exc}")
                st.stop()
        st.session_state["result"] = {"report": report, "image": img_used, "name": upload.name}

result = st.session_state.get("result")
if not result:
    st.stop()

report, img_used = result["report"], result["image"]
st.divider()

# ------------------------------------------------------------------ decision banner
ver = report.get("verification")
if ver:
    fn, icon, text = DECISION_UI[ver["decision"]]
    fn("\n".join(f"- {i}" for i in ver["issues"]) or "All submitted fields match the card.",
       title=f"{text} (match score {ver['match_score']:.0%})", icon=icon)
else:
    st.info("No form values were submitted, so only detection and OCR results are shown.",
            icon=":material/info:")
for w in report["warnings"]:
    if w.startswith("Orientation auto-fixed"):
        st.info(w, icon=":material/screen_rotation:")
    elif w.startswith("Card locator"):
        st.info(w, icon=":material/crop_free:")
    else:
        st.warning(w, icon=":material/warning:")

src = report.get("source", {})
if src.get("type") == "pdf":
    st.info(f"PDF with {src['pages_in_pdf']} page(s): checked page(s) "
            f"{', '.join(map(str, src['pages_checked']))}, results below are for **page {src['page_used']}**"
            + (" (its text layer was used too)." if src["text_layer"] else ".")
            + " Boxes refer to the rendered page.", icon=":material/picture_as_pdf:")
    if len(src["page_results"]) > 1:
        st.dataframe(pd.DataFrame(src["page_results"]), hide_index=True, alt="Result of each PDF page")

with st.container(horizontal=True):
    st.metric("Detected document", report["document"]["label"], border=True)
    st.metric("Document confidence", f"{report['document']['confidence']:.0%}", border=True)
    st.metric("Boxes detected", len(report["detections"]), border=True)
    st.metric("Fields read", len(report["extracted_fields"]), border=True)
    st.metric("Processing time", f"{report['processing_time_sec']:.1f} s", border=True)

with st.expander("Why this document type?", icon=":material/help:"):
    d = report["document"]
    st.caption(f"Points: valid ID number +3, keyword printed on the card +2, each other field whose text "
               f"passes its rule +1, card locator agrees +{LOCATOR_POINTS} (fields that fail their rule count 0). A type needs at least "
               f"{d['min_points_required']} points including a valid ID number or a keyword; otherwise the "
               "image is None / other card. The card locator alone can never decide.")
    st.dataframe(pd.DataFrame([
        {"Document": e["label"], "Points": e["points"], "Qualifies": e["qualifies"],
         "Valid ID number": (f"{e['id_number']['value']} ({e['id_number']['source']})"
                             if e["id_number"] else "-"),
         "Keywords on card": ", ".join(e["keywords"]) or "-",
         "Fields passing rules": ", ".join(e["valid_fields"]) or "-",
         "Fields failing rules (ignored)": ", ".join(e["failed_fields"]) or "-",
         "Card locator agrees": e.get("locator", e.get("card_box", False))}
        for e in d["evidence"].values()]), hide_index=True, alt="Evidence found for each document type")
    pt = d["page_text"]
    if pt.get("ran"):
        st.caption(f"Whole-page OCR read {pt['lines']} text lines in {pt['seconds']:.1f} s."
                   + (" Other documents mentioned: " + ", ".join(pt["other_documents"]) + "."
                      if pt["other_documents"] else ""))
    else:
        st.caption("Whole-page OCR was skipped: the field boxes alone were conclusive.")
    if d.get("card_box_classes"):
        st.caption("Card-box classes predicted by the model (ignored for the type): " + ", ".join(
            f"{c['class']} {c['confidence']:.2f}" for c in d["card_box_classes"]))

loc = report.get("locator") or {}
if loc.get("enabled"):
    with st.expander("Card locator" + (": fields read from the located cards" if loc.get("used") else ""),
                     icon=":material/crop_free:"):
        if loc.get("skipped"):
            st.caption(f"Not used: {loc['skipped']}. Only the whole image was read.")
        else:
            st.caption(f"Cards found at confidence ≥ {LOCATOR_CONF}. Read from: {loc.get('used', '-')}. Each card "
                       "is read on its own; Aadhaar front and back are merged. "
                       f"Cards under {CROP_LOW_RES_WIDTH} px wide can confirm a match but not prove a mismatch.")
        if report.get("cards"):
            st.dataframe(pd.DataFrame([
                {"Card": c["card"], "Locator class": (c["locator_class"] or "-").replace("_", " "),
                 "Confidence": c["locator_confidence"], "Read from": c["view"],
                 "Read as": c["type"] or "None / other card"}
                for c in report["cards"]]), hide_index=True, alt="Cards found by the card locator",
                column_config={"Confidence": st.column_config.NumberColumn(format="%.2f")})
        elif loc.get("views"):
            st.dataframe(pd.DataFrame([
                {"Card": v["card"], "Class": v["class"].replace("_", " "), "Confidence": v["confidence"],
                 "Size in image (px)": "×".join(map(str, v["crop_size_px"])),
                 "Read at (px)": "×".join(map(str, v["read_size_px"])), "Source": v["source"],
                 "Small (low-res)": v["low_res"], "Read as": v["document"]}
                for v in loc["views"]]), hide_index=True, alt="Cards found by the card locator",
                column_config={"Confidence": st.column_config.NumberColumn(format="%.2f")})
        elif loc.get("boxes"):
            st.dataframe(pd.DataFrame([
                {"Class": b["class"].replace("_", " "), "Confidence": b["confidence"],
                 "Share of image": b["area_share"]} for b in loc["boxes"]]),
                hide_index=True, alt="Cards found by the card locator",
                column_config={"Share of image": st.column_config.NumberColumn(format="percent")})
        if loc.get("chosen"):
            st.caption(f"Result built from: **{loc['chosen']}**.")

# ------------------------------------------------------------------ annotated image + tables
view = report if show_rejected else dict(report, detections=[d for d in report["detections"]
                                                              if not d.get("rejected_reason")])
annotated = cv2.cvtColor(IDCardVerifier.annotate(img_used, view), cv2.COLOR_BGR2RGB)

img_col, table_col = st.columns([1, 1], gap="large")
with img_col:
    st.subheader("Bounding boxes")
    o = report["orientation"]
    steps = [s for s in (
        "perspective corrected" if o["perspective_corrected"] else "",
        f"straightened {o['deskew_angle']:+.1f}°" if abs(o["deskew_angle"]) >= 1 else "",
        f"rotated {o['rotation']}° clockwise" if o["rotation"] else "") if s]
    if not o["auto"]:
        st.caption("Automatic orientation fix is off.")
    elif steps:
        st.caption("Shown on the corrected image: " + ", ".join(steps) + ".")
    if o["uncertain"] and o["auto"]:
        st.info("The orientation could not be confirmed. If the boxes look wrong, pick a rotation under "
                "**Rotate before checking** and press **Verify** again.", icon=":material/screen_rotation:")
    st.image(annotated, caption="Green = match, orange = review, red = mismatch, grey = rejected box",
             alt="ID card with detected field bounding boxes")
    ok, png = cv2.imencode(".png", cv2.cvtColor(annotated, cv2.COLOR_RGB2BGR))
    st.download_button("Download annotated image", png.tobytes(), "annotated.png", "image/png",
                       icon=":material/image:", width="stretch")

with table_col:
    if ver:
        st.subheader("Form vs card")
        rows = [{"Field": r["label"], "Status": STATUS_ICON.get(r["status"], r["status"]),
                 "You entered": r["user_value"], "On card (OCR)": r["extracted_value"],
                 "Similarity": r["similarity"], "OCR conf": r["ocr_confidence"],
                 "Notes": "; ".join(filter(None, [r["note"], *r["user_input_warnings"]]))}
                for r in ver["fields"].values()]
        st.dataframe(pd.DataFrame(rows), hide_index=True, alt="Comparison of form values with card text",
                     column_config={
                         "Similarity": st.column_config.ProgressColumn(min_value=0, max_value=1, format="percent"),
                         "OCR conf": st.column_config.NumberColumn(format="%.2f")})

    st.subheader("Extracted fields")
    ex_rows = [{"Field": FIELD_LABELS.get(f, f), "Value": e["value"], "Valid": e["valid"],
                "Source": e.get("source", ""), "Det. conf": e["detection_confidence"], "OCR conf": e["ocr_confidence"],
                "Raw OCR": e["raw_text"], "Rule errors": "; ".join(e["errors"]),
                "Corrections": "; ".join(e["corrections"])}
               for f, e in report["extracted_fields"].items()]
    if ex_rows:
        st.dataframe(pd.DataFrame(ex_rows), hide_index=True, alt="Fields extracted from the card",
                     column_config={"Det. conf": st.column_config.NumberColumn(format="%.2f"),
                                    "OCR conf": st.column_config.NumberColumn(format="%.2f")})
    else:
        st.caption("No text fields could be read.")

st.subheader("All detections")
det_rows = [{"#": d["id"], "Class": d["class"], "Kind": d["kind"], "Confidence": d["confidence"],
             "x1": d["bbox"][0], "y1": d["bbox"][1], "x2": d["bbox"][2], "y2": d["bbox"][3],
             "Used": d["used"], "Rejected because": d.get("rejected_reason", "")}
            for d in report["detections"]]
st.dataframe(pd.DataFrame(det_rows), hide_index=True, alt="All YOLO detections with bounding boxes",
             column_config={"Confidence": st.column_config.ProgressColumn(min_value=0, max_value=1,
                                                                          format="%.2f")})

st.subheader("JSON report")
json_text = json.dumps(report, indent=2, ensure_ascii=False)
st.download_button("Download JSON", json_text, f"{result['name'].rsplit('.', 1)[0]}_verification.json",
                   "application/json", icon=":material/download:", type="primary")
st.json(report, expanded=1)

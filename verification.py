"""
ID card verification: YOLOv8 field detection + EasyOCR + rule-based validation.

Pipeline
--------
1. Image quality checks (resolution, blur, brightness).
2. YOLOv8 (best model: multi_class_final_small, mAP50-95 0.763) detects the card
   type (aadhar_card / pan_card / dl_card) and the individual fields.
   Before that the orientation is normalised: the card outline is perspective-corrected,
   text lines are straightened (deskew), and 0/90/180/270 is chosen by checking which
   orientation gives confident OCR that passes the field rules.
3. Box sanity rules: drop oversized boxes, boxes outside the card, and fields
   that do not belong to the detected card type; keep the best duplicate.
4. Every field crop is read with EasyOCR several ways (original, upscaled /
   contrast enhanced, character allow-list, rotated for vertical text).
5. Per-field cleaners strip printed labels ("DOB:", "VID :", "Permanent
   Account Number", ...), fix common OCR confusions by *position* (O<->0,
   I<->1, S<->5, B<->8, ...) and validate the result (Verhoeff checksum for
   Aadhaar, PAN / DL formats, real calendar dates, ...). The best valid
   candidate wins.
6. The values typed by the user in the form are validated with the same rules
   (name = letters only, Aadhaar = 12 digits, ...) and compared with the OCR
   values (exact for IDs, fuzzy for names / address).
7. A JSON-serialisable report is returned with boxes, confidences, raw OCR,
   cleaned values, applied corrections, rule errors and the final decision.

CLI
---
    python verification.py --image card.jpg --form '{"name": "Man Singh", "aadhaar_number": "4286 1942 4629"}'
    python verification.py --image card.jpg --form-file form.json --out result.json --annotated boxes.jpg
    python verification.py --image card.jpg --rotate 90 --no-auto-orient   (manual orientation)
    python verification.py --image eaadhaar.pdf --pdf-password ASHA1990 --doc-type aadhaar --form-file form.json
    (PDF: pages are rendered with pypdfium2, the best of the first pages is used, the text layer helps)
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
from datetime import date, datetime
from difflib import SequenceMatcher, get_close_matches

import cv2
import numpy as np

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
BEST_MODEL_PATH = os.path.join(
    BASE_DIR, "runs", "detect", "ID_Card_Detection", "multi_class_final_small", "weights", "best.pt"
)

# Card locator (phase 5 of fix_letter.md): a small YOLOv8n that boxes whole cards, including the two
# cut-out cards on an e-Aadhaar letter. Each card is cropped from the full-resolution upload and read
# on its own; the whole image is still read as before and wins ties, so the result is never worse.
# If the weights file is missing the pipeline runs exactly as without the locator.
LOCATOR_MODEL_PATH = os.path.join(
    BASE_DIR, "runs", "detect", "Card_Locator", "locator_v8n-2", "weights", "best.pt"
)
LOCATOR_CLASSES = ["aadhaar_front", "aadhaar_back", "pan_card", "dl_card", "other_card"]
LOCATOR_CONF = 0.5            # confidence for a located card to be cropped
LOCATOR_MAX_BOXES = 4         # at most this many cards are cropped and read
LOCATOR_SKIP_AREA = 0.80      # a card covering more of the image than this is already a tight card
LOCATOR_PAD = 0.05            # padding around a located card, as a share of its width / height
CROP_MIN_WIDTH = 800          # small crops are upscaled to this width before reading
CROP_LOW_RES_WIDTH = 600      # crops narrower than this (before upscaling) cannot prove a mismatch
PDF_CROP_WIDTH = 1200         # a card on a digital PDF page is re-rendered about this wide

# --------------------------------------------------------------------------------------
# Model classes -> document types / form fields
# --------------------------------------------------------------------------------------
CARD_CLASSES = {"aadhar_card": "aadhaar", "pan_card": "pan", "dl_card": "dl"}

# Graphic elements: reported with their boxes but not OCR'd.
GRAPHIC_CLASSES = {"photo", "emblem", "logo", "goi symbol", "uiai icon", "uiai symbol", "pancard"}

CLASS_TO_FIELD = {
    "name": "name",
    "father": "father_name",
    "relation_with": "father_name",
    "dob": "dob",
    "yob": "yob",
    "gender": "gender",
    "aadhaar number": "aadhaar_number",
    "vid": "vid",
    "pan number": "pan_number",
    "dl_no": "dl_number",
    "address": "address",
    "state": "state",
    "rto": "rto",
    "blood_group": "blood_group",
    "vehicle_type": "vehicle_type",
    "issue date": "issue_date",
}

# Classes that are evidence for a card type (used when no card box is detected).
CLASS_VOTES = {
    "aadhaar number": "aadhaar", "vid": "aadhaar", "uiai icon": "aadhaar", "uiai symbol": "aadhaar",
    "goi symbol": "aadhaar", "yob": "aadhaar", "issue date": "aadhaar", "gender": "aadhaar",
    "pan number": "pan", "pancard": "pan", "father": "pan",
    "dl_no": "dl", "rto": "dl", "vehicle_type": "dl", "blood_group": "dl", "relation_with": "dl",
    "state": "dl",
}

# Fields that can legitimately appear on each document.
DOC_FIELDS = {
    "aadhaar": ["name", "aadhaar_number", "dob", "yob", "gender", "address", "vid", "issue_date"],
    "pan": ["name", "father_name", "dob", "pan_number"],
    "dl": ["name", "father_name", "dob", "dl_number", "address", "state", "rto", "blood_group", "vehicle_type"],
}

# Fields shown in the user form for each document type.
FORM_FIELDS = {
    "aadhaar": ["name", "aadhaar_number", "dob", "gender", "address", "vid"],
    "pan": ["name", "father_name", "dob", "pan_number"],
    "dl": ["name", "father_name", "dob", "dl_number", "address", "state", "blood_group", "vehicle_type"],
}

FORM_FIELDS["none"] = []  # "None / other card": nothing to fill in, only check that it is not an ID card

ID_FIELD = {"aadhaar": "aadhaar_number", "pan": "pan_number", "dl": "dl_number"}

# ---- Document type: decided from evidence that CHECKS OUT, never from the card-box class ----
# The card-box class is often wrong (an e-Aadhaar letter was predicted as 'dl_card'), and on unfamiliar
# layouts the field classes are wrong too (an enrolment number boxed as 'dl_no', "Authority" boxed as
# 'state'). So a detected field only counts when its OCR text passes that field's rule.
#
# Points per document type:
#   +3  ID number that passes its rule (Aadhaar checksum, PAN pattern, DL pattern + state code)  [strong]
#   +2  a keyword printed on that document, from whole-page OCR                                [strong]
#   +1  each other detected field whose OCR passes its rule
#   +1  the model's card-box class agrees (support only, never enough on its own)
#    0  a detected field whose OCR fails its rule (ignored)
# A type is chosen when it has >= MIN_DOC_POINTS points including one strong item; otherwise the
# image is "None / other card". Whole-page OCR only runs when the field boxes are not conclusive.
MIN_DOC_POINTS = 4
MIN_FIELD_CONF = 0.4          # YOLO confidence for a box to be read at all
MIN_FIELD_OCR_CONF = 0.3      # OCR confidence for a non-ID field to earn a point
ID_POINTS, KEYWORD_POINTS, CARD_BOX_POINTS = 3, 2, 1

# Matched against the page text with everything except A-Z removed ("Income Tax" -> "INCOMETAX").
DOC_KEYWORDS = {
    "aadhaar": ["AADHAAR", "AADHAR", "UNIQUEIDENTIFICATION", "UIDAI", "ENROLMENTNO", "ENROLLMENTNO"],
    "pan": ["INCOMETAXDEPARTMENT", "INCOMETAX", "PERMANENTACCOUNTNUMBER", "PERMANENTACCOUNT"],
    "dl": ["DRIVINGLICENCE", "DRIVINGLICENSE", "TRANSPORTDEPARTMENT", "UNIONOFINDIADRIVING", "MCWG"],
}
# Other documents: when one of these is printed and no valid Aadhaar/PAN/DL number is found -> None.
OTHER_DOC_KEYWORDS = {
    "Voter ID": ["ELECTIONCOMMISSION", "ELECTORPHOTO", "ELECTORSPHOTO"],
    "Passport": ["PASSPORT", "REPUBLICOFINDIA"],
    "Ration card": ["RATIONCARD"],
}
PAGE_OCR_MAX_SIDE = 1600      # downscale bigger images before whole-page OCR (speed)


def with_article(label: str) -> str:
    return ("an " if label[:1].upper() in "AEIOU" else "a ") + label


def with_article(label: str) -> str:
    return ("an " if label[:1].upper() in "AEIOU" else "a ") + label

FIELD_LABELS = {
    "name": "Name", "father_name": "Father / relation name", "dob": "Date of birth", "yob": "Year of birth",
    "gender": "Gender", "aadhaar_number": "Aadhaar number", "vid": "VID", "pan_number": "PAN number",
    "dl_number": "DL number", "address": "Address", "state": "State", "rto": "RTO",
    "blood_group": "Blood group", "vehicle_type": "Vehicle class", "issue_date": "Issue date",
}

DOC_LABELS = {"aadhaar": "Aadhaar card", "pan": "PAN card", "dl": "Driving licence",
              "none": "None / other card"}

# EasyOCR allow-lists used for an extra, constrained OCR pass.
ALLOWLISTS = {
    "aadhaar_number": "0123456789 X",
    "vid": "0123456789 ",
    "pan_number": "ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789",
    "dl_number": "ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789 -",
    "dob": "0123456789/-.",
    "issue_date": "0123456789/-.",
    "yob": "0123456789",
    "blood_group": "ABO+-ve",
}

# --------------------------------------------------------------------------------------
# Reference data
# --------------------------------------------------------------------------------------
INDIAN_STATES = {
    "ANDHRA PRADESH": "AP", "ARUNACHAL PRADESH": "AR", "ASSAM": "AS", "BIHAR": "BR", "CHHATTISGARH": "CG",
    "GOA": "GA", "GUJARAT": "GJ", "HARYANA": "HR", "HIMACHAL PRADESH": "HP", "JHARKHAND": "JH",
    "KARNATAKA": "KA", "KERALA": "KL", "MADHYA PRADESH": "MP", "MAHARASHTRA": "MH", "MANIPUR": "MN",
    "MEGHALAYA": "ML", "MIZORAM": "MZ", "NAGALAND": "NL", "ODISHA": "OD", "PUNJAB": "PB", "RAJASTHAN": "RJ",
    "SIKKIM": "SK", "TAMIL NADU": "TN", "TELANGANA": "TG", "TRIPURA": "TR", "UTTAR PRADESH": "UP",
    "UTTARAKHAND": "UK", "WEST BENGAL": "WB", "ANDAMAN AND NICOBAR ISLANDS": "AN", "CHANDIGARH": "CH",
    "DADRA AND NAGAR HAVELI AND DAMAN AND DIU": "DD", "DELHI": "DL", "JAMMU AND KASHMIR": "JK",
    "LADAKH": "LA", "LAKSHADWEEP": "LD", "PUDUCHERRY": "PY",
}
STATE_ALIASES = {
    "ORISSA": "ODISHA", "UTTARANCHAL": "UTTARAKHAND", "PONDICHERRY": "PUDUCHERRY", "NCT OF DELHI": "DELHI",
    "NEW DELHI": "DELHI", "JAMMU & KASHMIR": "JAMMU AND KASHMIR", "J&K": "JAMMU AND KASHMIR",
    "ANDAMAN & NICOBAR": "ANDAMAN AND NICOBAR ISLANDS", "DAMAN AND DIU": "DADRA AND NAGAR HAVELI AND DAMAN AND DIU",
    "DADRA AND NAGAR HAVELI": "DADRA AND NAGAR HAVELI AND DAMAN AND DIU",
}
# RTO state codes used in DL numbers (includes old codes still in circulation).
DL_STATE_CODES = set(INDIAN_STATES.values()) | {"OR", "TS", "UA", "DN"}
DL_CODE_ALIASES = {"OR": "OD", "TS": "TG", "UA": "UK", "DN": "DD"}

PAN_ENTITY_TYPES = {
    "P": "Individual", "C": "Company", "H": "Hindu Undivided Family", "F": "Firm", "A": "Association of Persons",
    "T": "Trust", "B": "Body of Individuals", "L": "Local Authority", "J": "Artificial Juridical Person",
    "G": "Government",
}

BLOOD_GROUPS = {"A+", "A-", "B+", "B-", "AB+", "AB-", "O+", "O-"}

VEHICLE_CLASSES = {
    "MCWG", "MCWOG", "MC50CC", "MCEX", "LMV", "LMV-NT", "LMV-TR", "LMV-T", "LMV-TRANS", "HMV", "HGMV", "HPMV",
    "HTV", "MGV", "MMV", "LGV", "TRANS", "TRAILER", "TRCTOR", "TRACTOR", "3W-NT", "3W-T", "3W-CAB", "3W-GV",
    "INVCRG", "E-RIKSHAW", "E-RICKSHAW", "ERIKSHAW", "PSV", "HPV", "ADPVEH", "FVG", "MCGWOG", "CAB",
}

GENDERS = {"MALE": "MALE", "FEMALE": "FEMALE", "TRANSGENDER": "TRANSGENDER", "M": "MALE", "F": "FEMALE",
           "T": "TRANSGENDER"}

# Words printed on cards that must never be part of a name.
# Long label words are matched fuzzily (OCR mangles them: "DEPARTMEV", "Fathcr"); short ones exactly,
# so that real names such as "MALA" are not mistaken for "MALE".
NAME_LABEL_WORDS_FUZZY = {
    "INCOME", "DEPARTMENT", "GOVERNMENT", "PERMANENT", "ACCOUNT", "NUMBER", "FATHER", "FATHERS", "MOTHER",
    "MOTHERS", "SIGNATURE", "ADDRESS", "IDENTIFICATION", "AUTHORITY", "DRIVING", "LICENCE", "LICENSE",
    "HUSBAND",
}
NAME_STOPWORDS = NAME_LABEL_WORDS_FUZZY | {
    "TAX", "GOVT", "INDIA", "CARD", "NAME", "DOB", "BIRTH", "DATE", "UNIQUE", "UNION",
}
NAME_PREFIX_RE = re.compile(
    r"^\s*(?:[SDWC]\s*[/\\|I1lNi]?\s*[/\\|IlNi]?\s*[SDWO]?\s*[/\\|I1lNi]?\s*[DO]?\s*(?:OF)?\s*[:;.\-]+|"
    r"S\s*/\s*O|D\s*/\s*O|W\s*/\s*O|C\s*/\s*O|SON\s+OF|DAUGHTER\s+OF|WIFE\s+OF|CARE\s+OF)\s*",
    re.IGNORECASE,
)

# Letter <-> digit confusions produced by OCR.
TO_DIGIT = {"O": "0", "D": "0", "Q": "0", "U": "0", "C": "0", "I": "1", "L": "1", "|": "1", "!": "1", "J": "1",
            "T": "7", "Z": "2", "S": "5", "B": "8", "G": "6", "A": "4", "Y": "4", "E": "8", "H": "4", "?": "2"}
TO_ALPHA = {"0": "O", "1": "I", "2": "Z", "3": "B", "4": "A", "5": "S", "6": "G", "7": "T", "8": "B", "9": "P"}

# --------------------------------------------------------------------------------------
# Small helpers
# --------------------------------------------------------------------------------------
_VERHOEFF_D = [
    [0, 1, 2, 3, 4, 5, 6, 7, 8, 9], [1, 2, 3, 4, 0, 6, 7, 8, 9, 5], [2, 3, 4, 0, 1, 7, 8, 9, 5, 6],
    [3, 4, 0, 1, 2, 8, 9, 5, 6, 7], [4, 0, 1, 2, 3, 9, 5, 6, 7, 8], [5, 9, 8, 7, 6, 0, 4, 3, 2, 1],
    [6, 5, 9, 8, 7, 1, 0, 4, 3, 2], [7, 6, 5, 9, 8, 2, 1, 0, 4, 3], [8, 7, 6, 5, 9, 3, 2, 1, 0, 4],
    [9, 8, 7, 6, 5, 4, 3, 2, 1, 0],
]
_VERHOEFF_P = [
    [0, 1, 2, 3, 4, 5, 6, 7, 8, 9], [1, 5, 7, 6, 2, 8, 3, 0, 9, 4], [5, 8, 0, 3, 7, 9, 6, 1, 4, 2],
    [8, 9, 1, 6, 0, 4, 3, 5, 2, 7], [9, 4, 5, 3, 1, 2, 6, 8, 7, 0], [4, 2, 8, 6, 5, 7, 3, 9, 0, 1],
    [2, 7, 9, 3, 8, 0, 6, 4, 1, 5], [7, 0, 4, 6, 9, 1, 3, 2, 5, 8],
]


def verhoeff_valid(number: str) -> bool:
    """Aadhaar numbers carry a Verhoeff check digit as the 12th digit."""
    c = 0
    for i, ch in enumerate(reversed(number)):
        c = _VERHOEFF_D[c][_VERHOEFF_P[i % 8][int(ch)]]
    return c == 0


def similarity(a: str, b: str) -> float:
    return SequenceMatcher(None, a, b).ratio() if a and b else 0.0


def token_sort_similarity(a: str, b: str) -> float:
    """Order-independent similarity: 'SWAPNIL NANDA' == 'NANDA SWAPNIL'."""
    return max(similarity(a, b), similarity(" ".join(sorted(a.split())), " ".join(sorted(b.split()))))


# Letter pairs EasyOCR commonly confuses in printed card fonts.
OCR_CONFUSABLE = {frozenset(p) for p in ("HK", "IL", "IJ", "OD", "OQ", "UV", "MN", "EF", "CG", "RK", "TI",
                                          "BE", "PR", "NH", "UO", "AH", "YV", "WV", "TL")}


def ocr_equivalent(a: str, b: str) -> bool:
    """True when a and b differ only by known OCR letter confusions (same length per word)."""
    if sorted(map(len, a.split())) != sorted(map(len, b.split())):
        return False
    diffs = 0
    remaining = list(b.split())  # align words by best similarity (order independent)
    for x in a.split():
        y = max((w for w in remaining if len(w) == len(x)), key=lambda w: similarity(x, w), default=None)
        if y is None:
            return False
        remaining.remove(y)
        for cx, cy in zip(x, y):
            if cx != cy:
                if frozenset((cx, cy)) not in OCR_CONFUSABLE:
                    return False
                diffs += 1
    return diffs <= max(1, len(a.replace(" ", "")) // 6)


def hamming(a: str, b: str) -> int:
    if len(a) != len(b):
        return max(len(a), len(b))
    return sum(x != y for x, y in zip(a, b))


def positional_fix(text: str, pattern: str):
    """Coerce each char to the class required by `pattern` ('A' letter, '9' digit, '?' any).

    Returns (fixed_text, list_of_corrections) or (None, []) when a char cannot be coerced.
    """
    out, fixes = [], []
    for i, (ch, kind) in enumerate(zip(text, pattern)):
        new = ch
        if kind == "9" and not ch.isdigit():
            new = TO_DIGIT.get(ch)
        elif kind == "A" and not ch.isalpha():
            new = TO_ALPHA.get(ch)
        if new is None:
            return None, []
        if new != ch:
            fixes.append(f"pos {i + 1}: '{ch}' -> '{new}'")
        out.append(new)
    return "".join(out), fixes


def to_native(obj):
    """Convert numpy types so that the report is JSON serialisable."""
    if isinstance(obj, dict):
        return {str(k): to_native(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [to_native(v) for v in obj]
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.floating):
        return round(float(obj), 4)
    if isinstance(obj, float):
        return round(obj, 4)
    if isinstance(obj, np.ndarray):
        return to_native(obj.tolist())
    return obj


def parse_date(text: str):
    """Parse DD/MM/YYYY, DD-MM-YYYY, DD.MM.YYYY or YYYY-MM-DD; returns date or None."""
    text = (text or "").strip()
    for fmt in ("%d/%m/%Y", "%d-%m-%Y", "%d.%m.%Y", "%Y-%m-%d", "%d %m %Y", "%d%m%Y"):
        try:
            return datetime.strptime(text, fmt).date()
        except ValueError:
            continue
    return None


def age_on(d: date, today: date | None = None) -> int:
    today = today or date.today()
    return today.year - d.year - ((today.month, today.day) < (d.month, d.day))


def canonical_state(text: str):
    t = re.sub(r"[^A-Z& ]", " ", (text or "").upper())
    t = re.sub(r"\s+", " ", t).strip()
    if not t:
        return None
    t = STATE_ALIASES.get(t, t)
    if t in INDIAN_STATES:
        return t
    # substring (handles "GOVERNMENT OF ASSAM")
    for s in sorted(INDIAN_STATES, key=len, reverse=True):
        if s in t:
            return s
    for alias, s in STATE_ALIASES.items():
        if alias in t:
            return s
    m = get_close_matches(t, list(INDIAN_STATES) + list(STATE_ALIASES), n=1, cutoff=0.75)
    if m:
        return STATE_ALIASES.get(m[0], m[0])
    return None


def normalize_name(text: str) -> str:
    t = re.sub(r"[^A-Za-z ]", " ", text or "").upper()
    return re.sub(r"\s+", " ", t).strip()


def normalize_address(text: str) -> str:
    t = (text or "").upper()
    t = re.sub(r"\b([SDWC])\s*[/\\|I1]\s*O\b", r"\1/O", t)
    t = re.sub(r"[^A-Z0-9/ ]", " ", t)
    return re.sub(r"\s+", " ", t).strip()


def find_pincode(text: str):
    m = re.findall(r"(?<!\d)([1-9]\d{2}\s?\d{3})(?!\d)", text or "")
    return m[-1].replace(" ", "") if m else None


def keyword_in(kw: str, letters: str) -> bool:
    """Keyword search on A-Z-only text. Long keywords (>= 9 letters) may have a few OCR letter
    substitutions ("INCQMETALDEPARTMEMT" -> INCOMETAXDEPARTMENT); short ones must match exactly."""
    if kw in letters:
        return True
    n = len(kw)
    if n < 9:
        return False
    allowed = n // 6
    first = kw[:2]
    for i in range(len(letters) - n + 1):
        w = letters[i:i + n]
        if w[:2] != first and w[-2:] != kw[-2:]:  # cheap pre-filter: one end must be right
            continue
        if sum(a != b for a, b in zip(w, kw)) <= allowed:
            return True
    return False


# --------------------------------------------------------------------------------------
# PDF input (pypdfium2): each page is rendered to an image; a digital PDF's text layer
# (e.g. a downloaded e-Aadhaar) is also used for keywords / ID numbers.
# --------------------------------------------------------------------------------------
PDF_RENDER_LONG_SIDE = 2000   # pixels for the longer side of a rendered digital (vector) page
PDF_MAX_LONG_SIDE = 4000      # cap for scanned pages rendered at their picture's own resolution
MAX_PDF_PAGES = 5             # pages checked; the best page is used


class PdfPasswordError(ValueError):
    """The PDF is encrypted and the password is missing or wrong."""


def is_pdf(data) -> bool:
    return isinstance(data, (bytes, bytearray)) and data[:1024].lstrip()[:5] == b"%PDF-"


def trim_white_margins(img, thresh=245, pad=12, return_offset=False):
    """Cut plain white page margins around the content (PDF pages are mostly paper)."""
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    ys, xs = np.where(gray < thresh)
    if len(xs) < 50:
        return (img, (0, 0)) if return_offset else img
    h, w = gray.shape
    x1, x2 = max(0, xs.min() - pad), min(w, xs.max() + pad + 1)
    y1, y2 = max(0, ys.min() - pad), min(h, ys.max() + pad + 1)
    return (img[y1:y2, x1:x2], (int(x1), int(y1))) if return_offset else img[y1:y2, x1:x2]


def render_pdf_region(data: bytes, password: str | None, page_index: int, scale: float, offset, box,
                      target_width: int = PDF_CROP_WIDTH):
    """Re-render one region of a digital PDF page sharper. box is xyxy in the rendered (trimmed) page
    image made at `scale` with trim `offset`; the result is about target_width pixels wide."""
    import pypdfium2 as pdfium
    doc = pdfium.PdfDocument(bytes(data), password=password or None)
    try:
        page = doc[page_index]
        w_pt, h_pt = page.get_size()
        x1, y1, x2, y2 = [(v + o) / scale for v, o in zip(box, (*offset, *offset))]   # points from top-left
        new_scale = max(scale, target_width / max(x2 - x1, 1e-3))
        # crop = (left, bottom, right, top) amounts to cut off, in points
        crop = (max(0.0, x1), max(0.0, h_pt - y2), max(0.0, w_pt - x2), max(0.0, y1))
        rgb = np.array(page.render(scale=new_scale, crop=crop).to_pil().convert("RGB"))
        page.close()
    finally:
        doc.close()
    return cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)


def load_pdf_pages(data: bytes, password: str | None = None, max_pages: int = MAX_PDF_PAGES):
    """Render PDF pages. Returns (pages, total_page_count); each page is
    {"number", "image" (BGR), "text_lines", "width_pt", "height_pt"}."""
    try:
        import pypdfium2 as pdfium
    except ImportError as exc:  # pragma: no cover
        raise ValueError("PDF support needs the 'pypdfium2' package (pip install pypdfium2==4.30.0)") from exc
    try:
        doc = pdfium.PdfDocument(bytes(data), password=password or None)
    except pdfium.PdfiumError as exc:
        msg = str(exc).lower()
        if "password" in msg:
            raise PdfPasswordError(
                "This PDF is password protected. " + ("The password is wrong. " if password else "") +
                "For a downloaded e-Aadhaar the password is the first 4 letters of the name in CAPITALS "
                "followed by the year of birth, e.g. ASHA1990.") from exc
        raise ValueError(f"Could not open the PDF: {exc}") from exc
    pages = []
    try:
        total = len(doc)
        for i in range(min(total, max_pages)):
            page = doc[i]
            w_pt, h_pt = page.get_size()
            scale, kind = PDF_RENDER_LONG_SIDE / max(w_pt, h_pt, 1), "vector"
            # Scanned / photo page (one big picture): render it at the picture's own resolution.
            # Enlarging a photo only adds blur and makes OCR worse.
            try:
                pics = []
                for obj in page.get_objects(filter=[pdfium.raw.FPDF_PAGEOBJ_IMAGE], max_depth=3):
                    l, b, r, t = obj.get_pos()
                    pw, ph = obj.get_size()
                    pics.append(((r - l) * (t - b), pw / max(r - l, 1e-3)))
                if pics:
                    area, native = max(pics)
                    if area >= 0.25 * w_pt * h_pt:
                        scale = min(native, PDF_MAX_LONG_SIDE / max(w_pt, h_pt, 1))
                        kind = "scanned"
            except Exception:  # noqa: BLE001 - fall back to the default render size
                pass
            rgb = np.array(page.render(scale=scale).to_pil().convert("RGB"))
            text = ""
            try:
                textpage = page.get_textpage()
                text = textpage.get_text_bounded()
                textpage.close()
            except Exception:  # noqa: BLE001 - a broken text layer must not stop the image path
                text = ""
            page.close()
            lines = [l.strip() for l in re.split(r"[\r\n]+", text) if l.strip()]
            image, offset = trim_white_margins(cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR), return_offset=True)
            pages.append({"number": i + 1, "image": image, "trim_offset": offset, "scale": scale,
                          "text_lines": lines, "width_pt": w_pt, "height_pt": h_pt, "kind": kind,
                          "render_scale": round(scale, 3)})
    finally:
        doc.close()
    if not pages:
        raise ValueError("The PDF has no pages.")
    return pages, total


def find_page_ids(lines):
    """Valid Aadhaar / PAN / DL numbers anywhere in whole-page OCR lines [(text, conf), ...].

    Returns {field: [{"value", "count", "ocr_confidence"}]}, only values that pass the field rule.
    A 16-digit VID or card number is not taken as an Aadhaar number (no digit may touch the match).
    """
    text = " ".join(t for t, _ in lines)
    up = text.upper()
    found = {}

    def add(field, value, parts):
        confs = [c for t, c in lines if any(p in t for p in parts)] or [0.5]
        e = found.setdefault(field, {}).setdefault(value, {"value": value, "count": 0, "ocr_confidence": 0.0})
        e["count"] += 1
        e["ocr_confidence"] = max(e["ocr_confidence"], float(np.mean(confs)))

    for m in re.finditer(r"(?<!\d)(?<!\d )(\d{4}) ?(\d{4}) ?(\d{4})(?! ?\d)", text):
        v = "".join(m.groups())
        if not rule_aadhaar(v):
            add("aadhaar_number", v, m.groups())
    for m in re.finditer(r"(?<![A-Z0-9])([A-Z]{5}\d{4}[A-Z])(?![A-Z0-9])", up):
        if not rule_pan(m.group(1)):
            add("pan_number", m.group(1), [m.group(1)])
    for m in re.finditer(r"(?<![A-Z0-9])([A-Z]{2})[ -]?(\d{2})[ -]?(\d{4})[ -]?(\d{7})(?!\d)", up):
        v = "".join(m.groups())
        if not rule_dl(v):
            add("dl_number", v, [m.group(4)])
    return {f: sorted(vals.values(), key=lambda e: -e["count"]) for f, vals in found.items()}


# --------------------------------------------------------------------------------------
# Field rules: each validator takes a *clean* string and returns a list of rule errors.
# They are used for BOTH the user's form input and the OCR output.
# --------------------------------------------------------------------------------------
def rule_name(v: str):
    errs = []
    if not v:
        return ["Name is empty"]
    if not re.fullmatch(r"[A-Za-z]+(?: [A-Za-z]+)*", v):
        errs.append("Name may only contain letters A-Z / a-z and single spaces")
    letters = re.sub(r"[^A-Za-z]", "", v)
    if len(letters) < 2:
        errs.append("Name must contain at least 2 letters")
    if len(v) > 100:
        errs.append("Name must be at most 100 characters")
    if re.search(r"(.)\1\1\1", letters, re.IGNORECASE):
        errs.append("Name has the same letter repeated 4+ times")
    return errs


def rule_aadhaar(v: str):
    if not re.fullmatch(r"\d+", v or ""):
        return ["Aadhaar number may only contain digits 0-9"]
    errs = []
    if len(v) != 12:
        errs.append(f"Aadhaar number must have exactly 12 digits (got {len(v)})")
        return errs
    if v[0] in "01":
        errs.append("Aadhaar number cannot start with 0 or 1")
    if len(set(v)) == 1:
        errs.append("Aadhaar number cannot be all the same digit")
    if not verhoeff_valid(v):
        errs.append("Aadhaar number fails the Verhoeff checksum")
    return errs


def rule_vid(v: str):
    if not re.fullmatch(r"\d+", v or ""):
        return ["VID may only contain digits 0-9"]
    if len(v) != 16:
        return [f"VID must have exactly 16 digits (got {len(v)})"]
    return []


def rule_pan(v: str):
    if not re.fullmatch(r"[A-Z]{5}[0-9]{4}[A-Z]", v or ""):
        return ["PAN must be 10 characters: 5 letters, 4 digits, 1 letter (e.g. ABCPE1234F)"]
    if v[3] not in PAN_ENTITY_TYPES:
        return [f"4th PAN character '{v[3]}' is not a valid holder type ({', '.join(PAN_ENTITY_TYPES)})"]
    return []


def rule_dl(v: str):
    if not re.fullmatch(r"[A-Z]{2}\d{13}", v or ""):
        return ["DL number must be 15 characters: 2-letter state code + 2-digit RTO + 4-digit year + 7 digits"]
    errs = []
    if v[:2] not in DL_STATE_CODES:
        errs.append(f"'{v[:2]}' is not a valid Indian state code")
    year = int(v[4:8])
    if not 1950 <= year <= date.today().year:
        errs.append(f"DL issue year {year} is not plausible")
    return errs


def rule_date(v: str, field="dob"):
    d = parse_date(v)
    if d is None:
        return ["Date must be a real date in DD/MM/YYYY format"]
    errs = []
    if d > date.today():
        errs.append("Date cannot be in the future")
    if field == "dob" and age_on(d) > 120:
        errs.append("Age would be over 120 years")
    if d.year < 1900:
        errs.append("Year must be 1900 or later")
    return errs


def rule_yob(v: str):
    if not re.fullmatch(r"\d{4}", v or ""):
        return ["Year of birth must be 4 digits"]
    if not 1900 <= int(v) <= date.today().year:
        return ["Year of birth is not plausible"]
    return []


def rule_gender(v: str):
    return [] if v in ("MALE", "FEMALE", "TRANSGENDER") else ["Gender must be Male, Female or Transgender"]


def rule_address(v: str):
    errs = []
    if len(re.sub(r"[^A-Za-z0-9]", "", v or "")) < 10:
        errs.append("Address is too short (min 10 letters/digits)")
    if not re.fullmatch(r"[A-Za-z0-9 ,./\-#()&:;'\n]+", v or ""):
        errs.append("Address contains unsupported characters")
    pin = find_pincode(v)
    if pin is None:
        errs.append("Address should contain a 6-digit PIN code (first digit 1-9)")
    return errs


def rule_state(v: str):
    return [] if canonical_state(v) else ["Not a recognised Indian state / union territory"]


def rule_blood_group(v: str):
    return [] if v in BLOOD_GROUPS else [f"Blood group must be one of {', '.join(sorted(BLOOD_GROUPS))}"]


def rule_vehicle(v: str):
    items = [x for x in re.split(r"[ ,]+", v or "") if x]
    if not items:
        return ["Vehicle class is empty"]
    bad = [x for x in items if x not in VEHICLE_CLASSES]
    return [f"Unknown vehicle class: {', '.join(bad)}"] if bad else []


def rule_rto(v: str):
    return [] if len(v or "") >= 2 else ["RTO is empty"]


RULES = {
    "name": rule_name, "father_name": rule_name, "aadhaar_number": rule_aadhaar, "vid": rule_vid,
    "pan_number": rule_pan, "dl_number": rule_dl, "dob": lambda v: rule_date(v, "dob"),
    "issue_date": lambda v: rule_date(v, "issue_date"), "yob": rule_yob, "gender": rule_gender,
    "address": rule_address, "state": rule_state, "blood_group": rule_blood_group, "vehicle_type": rule_vehicle,
    "rto": rule_rto,
}


def normalize_user_value(field: str, value):
    """Normalise what the user typed into the canonical form the rules expect."""
    v = "" if value is None else str(value).strip()
    if field in ("name", "father_name"):
        return re.sub(r"\s+", " ", v)
    if field in ("aadhaar_number", "vid"):
        return re.sub(r"[\s\-]", "", v)
    if field in ("pan_number", "dl_number"):
        return re.sub(r"[\s\-/]", "", v).upper()
    if field in ("dob", "issue_date"):
        d = parse_date(v)
        return d.strftime("%d/%m/%Y") if d else v
    if field == "gender":
        return GENDERS.get(v.upper(), v.upper())
    if field == "blood_group":
        return re.sub(r"\s|VE$", "", v.upper()).replace("POSITIVE", "+").replace("NEGATIVE", "-")
    if field == "vehicle_type":
        return " ".join(x for x in re.split(r"[ ,;/]+", v.upper()) if x)
    if field == "state":
        return canonical_state(v) or v.upper()
    return v


def validate_user_form(form: dict, doc_type: str | None):
    """Apply the field rules to the values the user typed in the form."""
    out = {}
    for field, raw in form.items():
        if raw is None or str(raw).strip() == "":
            continue
        value = normalize_user_value(field, raw)
        rule = RULES.get(field)
        errors = rule(value) if rule else []
        warnings = []
        if field == "dob" and not errors and doc_type == "dl" and age_on(parse_date(value)) < 16:
            errors.append("Driving licence holder must be at least 16 years old")
        out[field] = {"input": raw, "normalized": value, "valid": not errors, "errors": errors,
                      "warnings": warnings}
    # cross-field rules on the form itself
    pan = out.get("pan_number")
    nm = out.get("name")
    if pan and pan["valid"] and nm and nm["valid"] and pan["normalized"][3] == "P":
        surname = nm["normalized"].split()[-1].upper()
        if pan["normalized"][4] != surname[0] and pan["normalized"][4] != nm["normalized"].upper()[0]:
            pan["warnings"].append(
                f"5th PAN character '{pan['normalized'][4]}' usually equals the first letter of the surname "
                f"('{surname[0]}')")
    dl = out.get("dl_number")
    dob = out.get("dob")
    if dl and dl["valid"] and dob and dob["valid"]:
        issue_year = int(dl["normalized"][4:8])
        birth_year = parse_date(dob["normalized"]).year
        if issue_year - birth_year < 16:
            dl["errors"].append(f"DL issued in {issue_year} when holder was under 16 (born {birth_year})")
            dl["valid"] = False
    st_ = out.get("state")
    if dl and dl["valid"] and st_ and st_["valid"]:
        code = DL_CODE_ALIASES.get(dl["normalized"][:2], dl["normalized"][:2])
        if INDIAN_STATES.get(canonical_state(st_["normalized"])) != code:
            dl["warnings"].append(f"DL state code '{dl['normalized'][:2]}' does not match state "
                                  f"'{st_['normalized']}'")
    return out


# --------------------------------------------------------------------------------------
# OCR cleaners: lines -> candidate value
# Each line is a dict(text, conf, cx, cy, h).  Returns dict(value, corrections, errors).
# --------------------------------------------------------------------------------------
def _join(lines):
    return " ".join(l["text"] for l in lines)


def _strip_label(text: str, labels):
    for lab in labels:
        text = re.sub(lab, " ", text, flags=re.IGNORECASE)
    return text


def _is_label_line(text: str) -> bool:
    words = re.findall(r"[A-Za-z]+", text.upper())
    if not words:
        return True
    # A single long label word ("DEPARIMEVT", "Fathcr") or a NAME-like word ("Mame") inside a
    # multi-word line marks a printed header: names never contain these words.
    strong = any((len(w) >= 5 and get_close_matches(w, NAME_LABEL_WORDS_FUZZY, n=1, cutoff=0.75)) or
                 (len(words) >= 2 and len(w) == 4 and hamming(w, "NAME") <= 1) for w in words)
    hits = sum(1 for w in words if w in NAME_STOPWORDS)
    return strong or hits / len(words) >= 0.5 or "|" in text


def clean_name(lines):
    fixes = []
    good_conf = max((l["conf"] for l in lines), default=0)
    label_rows = [l for l in lines if "|" in l["text"] or _is_label_line(NAME_PREFIX_RE.sub("", l["text"]))]
    kept = []
    for l in lines:
        t = l["text"]
        if l not in label_rows and len(lines) > len(label_rows) + 1 and \
                any(abs(l["cy"] - r["cy"]) < 0.4 * min(l["h"], r["h"]) for r in label_rows):
            fixes.append(f"dropped '{t}' (on the same row as a printed label)")
            continue
        if "|" in t:  # bilingual header "पिता का नाम | Father's Name"
            fixes.append(f"dropped label line '{t}'")
            continue
        t2 = NAME_PREFIX_RE.sub("", t)
        if t2 != t:
            fixes.append(f"removed relation prefix from '{t}'")
        t = t2
        if _is_label_line(t):
            fixes.append(f"dropped label line '{l['text']}'")
            continue
        letters = sum(c.isalpha() for c in t)
        if l["conf"] < 0.3 and good_conf >= 0.5 and (letters < 3 or letters < 0.7 * len(t.replace(" ", ""))):
            fixes.append(f"dropped low-confidence line '{l['text']}' ({l['conf']:.2f})")
            continue
        if l is lines[0] and len(lines) > 1 and any(
                get_close_matches(w, ["INCOME", "DEPARTMENT", "GOVERNMENT", "INCOMETAX"], n=1, cutoff=0.6)
                for w in re.findall(r"[A-Za-z]{5,}", t.upper())):
            fixes.append(f"dropped '{t}' (card header above the name)")
            continue
        word = t.strip(" :.;").upper()
        if l is lines[0] and len(lines) > 1 and len(word) == 4 and hamming(word, "NAME") <= 1:
            fixes.append(f"dropped '{t}' (misread 'Name' label)")
            continue
        kept.append(t)
    raw = " ".join(kept)
    mapped = ""
    for ch in raw:
        if ch.isdigit() and ch in TO_ALPHA:
            fixes.append(f"'{ch}' -> '{TO_ALPHA[ch]}'")
            mapped += TO_ALPHA[ch]
        else:
            mapped += ch
    value = normalize_name(mapped)
    value = " ".join(w for w in value.split() if w not in NAME_STOPWORDS)
    return {"value": value, "corrections": fixes}


def clean_aadhaar(lines):
    text = _strip_label(_join(lines), [r"aadhaar\s*(no|number)?", r"aadhar", r"\bVID\b.*$"]).upper()
    masked = re.search(r"([X*]{4})\s*([X*]{4})\s*([0-9OILSZB]{4})", text)
    if masked:
        last4, fx = positional_fix(masked.group(3), "9999")
        if last4:
            return {"value": "XXXXXXXX" + last4, "corrections": fx + ["masked Aadhaar: only last 4 digits"],
                    "masked": True}
    fixes = []
    # keep 4-char groups separated by spaces: e.g. "4286 1942 4629"
    groups = re.findall(r"[0-9A-Z|!?]{4}", re.sub(r"[^0-9A-Z|!? ]", " ", text))
    digits_only = re.sub(r"\D", "", text)
    candidates = []
    if len(digits_only) >= 12:
        for i in range(len(digits_only) - 11):
            candidates.append((digits_only[i:i + 12], []))
    joined = "".join(groups)
    for i in range(0, max(0, len(joined) - 11)):
        fx_val, fx = positional_fix(joined[i:i + 12], "9" * 12)
        if fx_val:
            candidates.append((fx_val, fx))
    for cand, fx in candidates:
        if not rule_aadhaar(cand):
            return {"value": cand, "corrections": fixes + fx}
    if candidates:
        return {"value": candidates[0][0], "corrections": fixes + candidates[0][1]}
    return {"value": digits_only, "corrections": fixes}


def clean_vid(lines):
    text = _strip_label(_join(lines), [r"V\s*[I1l|]\s*D\s*[:;.]?"]).upper()
    fixes = []
    mapped = ""
    for ch in text:
        if ch in TO_DIGIT and not ch.isdigit():
            mapped += TO_DIGIT[ch]
            fixes.append(f"'{ch}' -> '{TO_DIGIT[ch]}'")
        else:
            mapped += ch
    digits = re.sub(r"\D", "", mapped)
    if len(digits) > 16:
        digits = digits[-16:]
        fixes.append("trimmed to last 16 digits")
    return {"value": digits, "corrections": fixes}


def clean_pan(lines):
    useful = [l for l in lines if not re.search(r"perman|account|number|income|tax|depar|card", l["text"], re.I)]
    sources = [re.sub(r"[^A-Z0-9]", "", l["text"].upper()) for l in (useful or lines)]
    joined = re.sub(r"[^A-Z0-9]", "", _join(useful or lines).upper())
    for k, texts in enumerate((sources, [joined])):  # prefer a PAN read inside one OCR line
        best = None
        for text in texts:
            for i in range(0, max(1, len(text) - 9)):
                win = text[i:i + 10]
                if len(win) < 10:
                    break
                fixed, fx = positional_fix(win, "AAAAA9999A")
                if fixed and not rule_pan(fixed) and (best is None or len(fx) < len(best[1])):
                    best = (fixed, fx)
        if best:
            return {"value": best[0], "corrections": best[1] + (["joined across OCR lines"] if k else [])}
    return {"value": joined[:10], "corrections": []}


def clean_dl(lines):
    text = _strip_label(_join(lines), [r"\bD\.?\s*L\.?\s*(No|Number)\b[.:;]*", r"licen[cs]e\s*no[.:;]*"]).upper()
    text = re.sub(r"[^A-Z0-9]", "", text)
    best = None
    for length, note in ((15, None), (16, "16-char legacy number"), (14, "only 14 characters read")):
        for i in range(0, max(1, len(text) - length + 1)):
            win = text[i:i + length]
            if len(win) < length:
                break
            fixed, fx = positional_fix(win, "AA" + "9" * (length - 2))
            if not fixed:
                continue
            ok = fixed[:2] in DL_STATE_CODES and 1950 <= int(fixed[4:8]) <= date.today().year
            score = (ok, length == 15, -len(fx))
            if best is None or score > best[0]:
                best = (score, fixed, fx + ([note] if note else []))
        if best and best[0][0] and best[0][1]:
            break
    if best:
        return {"value": best[1], "corrections": best[2]}
    return {"value": text, "corrections": []}


DATE_RE = re.compile(r"(\d{1,2})\s*[/\-.,]\s*(\d{1,2})\s*[/\-.,]\s*(\d{4})")


def _fix_year(dd, mm, yyyy, fixes):
    y = int(yyyy)
    if not 1900 <= y <= date.today().year:
        for wrong, right in (("4", "1"), ("7", "1"), ("8", "1"), ("1", "2"), ("6", "1")):
            if yyyy[0] == wrong:
                cand = right + yyyy[1:]
                if 1900 <= int(cand) <= date.today().year:
                    fixes.append(f"year '{yyyy}' -> '{cand}'")
                    return cand
    return yyyy


def clean_date(lines, field="dob"):
    fixes = []
    text = _strip_label(_join(lines), [r"\b[I1l]?D\s*O\s*B\b", r"date\s*of\s*birth", r"issue\s*(dt|date)",
                                       r"year\s*of\s*birth", r"\bDOB\b"])
    candidates = []
    for source in (text, "".join(TO_DIGIT.get(c, c) if c.isalpha() else c for c in text.upper())):
        for m in DATE_RE.finditer(source):
            candidates.append(m.groups())
        if candidates:
            if source is not text:
                fixes.append("mapped letters to digits")
            break
    if not candidates:
        digits = re.sub(r"\D", "", text)
        if 8 < len(digits) <= 10:  # separators misread as digits: "2701102017", "020541977"
            candidates.append((digits[:2], digits[2:4], digits[-4:]))
        for i in range(0, max(0, len(digits) - 7)):
            w = digits[i:i + 8]
            candidates.append((w[:2], w[2:4], w[4:]))
        if candidates:
            fixes.append("date read without separators")
    for dd, mm, yyyy in candidates:
        local = []
        yyyy = _fix_year(dd, mm, yyyy, local)
        v = f"{int(dd):02d}/{int(mm):02d}/{yyyy}"
        if not rule_date(v, field):
            return {"value": v, "corrections": fixes + local}
    if candidates:
        dd, mm, yyyy = candidates[0]
        return {"value": f"{dd}/{mm}/{yyyy}", "corrections": fixes}
    return {"value": re.sub(r"\s+", " ", text).strip(), "corrections": fixes}


def clean_yob(lines):
    text = _strip_label(_join(lines), [r"year\s*of\s*birth", r"\bYOB\b"])
    m = re.findall(r"(?<!\d)(\d{4})(?!\d)", text)
    if m:
        fixes = []
        y = _fix_year("01", "01", m[0], fixes)
        return {"value": y, "corrections": fixes}
    return {"value": re.sub(r"\D", "", text), "corrections": []}


def clean_gender(lines):
    words = re.findall(r"[A-Za-z]+", _join(lines).upper())
    for w in words:
        m = get_close_matches(w, ["FEMALE", "MALE", "TRANSGENDER"], n=1, cutoff=0.7)
        if m:
            return {"value": m[0], "corrections": [] if m[0] == w else [f"'{w}' -> '{m[0]}'"]}
    return {"value": " ".join(words), "corrections": []}


def clean_address(lines):
    fixes = []
    text = _join(lines)
    m = re.search(r"\baddress\W*", text, flags=re.IGNORECASE)
    if m and m.start() < 0.4 * len(text):  # drop the label and any junk before it
        t2 = text[m.end():]
    else:
        t2 = re.sub(r"^\s*(add|addr)\b\W*", "", text, flags=re.IGNORECASE)
    if t2 != text:
        fixes.append("removed 'Address' label")
    t2 = re.sub(r"[^A-Za-z0-9 ,./\-#()&:;'\n]", " ", t2)
    t3 = re.sub(r"\b([SDWC])\s*[IJ1l|\\]\s*[O0]\b", r"\1/O", t2, flags=re.IGNORECASE)
    if t3 != t2:
        fixes.append("fixed S/O, D/O, W/O, C/O")
    t3 = re.sub(r"\bPIN\s*[:;.]?\s*", "PIN ", t3, flags=re.IGNORECASE)
    value = re.sub(r"\s+", " ", t3).strip(" ,;")
    return {"value": value, "corrections": fixes, "pincode": find_pincode(value)}


def clean_state(lines):
    text = _join(lines)
    st_ = canonical_state(text)
    if st_:
        return {"value": st_, "corrections": [] if st_ == text.strip().upper() else [f"'{text}' -> '{st_}'"]}
    return {"value": text.strip().upper(), "corrections": []}


def clean_blood_group(lines):
    text = _strip_label(_join(lines).upper(), [r"B\s*L\s*D\.?\s*G\s*R\.?", r"BLOOD\s*GROUP"])
    text = text.replace(" ", "")
    fixes = []
    m = re.search(r"(AB|A8|A|B|8|O|0|D)([+\-])", text)
    if m:
        g = {"0": "O", "D": "O", "8": "B", "A8": "AB"}.get(m.group(1), m.group(1))
        if g != m.group(1):
            fixes.append(f"'{m.group(1)}' -> '{g}'")
        return {"value": g + m.group(2), "corrections": fixes}
    return {"value": text, "corrections": fixes}


def clean_vehicle(lines):
    items, fixes = [], []
    for tok in re.split(r"[\s,]+", _join(lines).upper()):
        tok = tok.strip(".:;")
        if not tok:
            continue
        if tok in VEHICLE_CLASSES:
            items.append(tok)
            continue
        m = get_close_matches(tok, VEHICLE_CLASSES, n=1, cutoff=0.7)
        if m:
            items.append(m[0])
            fixes.append(f"'{tok}' -> '{m[0]}'")
    return {"value": " ".join(dict.fromkeys(items)), "corrections": fixes}


def clean_rto(lines):
    text = re.sub(r"\s+", " ", _join(lines).upper()).strip()
    m = re.match(r"^([A-Z0-9]{2})([A-Z0-9]{2})\b", text.replace(" ", ""))
    if m and len(text.replace(" ", "")) <= 6:
        fixed, fx = positional_fix(text.replace(" ", "")[:4], "AA99")
        if fixed and fixed[:2] in DL_STATE_CODES:
            return {"value": fixed, "corrections": fx}
    return {"value": text, "corrections": []}


CLEANERS = {
    "name": clean_name, "father_name": clean_name, "aadhaar_number": clean_aadhaar, "vid": clean_vid,
    "pan_number": clean_pan, "dl_number": clean_dl, "dob": lambda l: clean_date(l, "dob"),
    "issue_date": lambda l: clean_date(l, "issue_date"), "yob": clean_yob, "gender": clean_gender,
    "address": clean_address, "state": clean_state, "blood_group": clean_blood_group,
    "vehicle_type": clean_vehicle, "rto": clean_rto,
}


# --------------------------------------------------------------------------------------
# Comparison of user value vs OCR value
# --------------------------------------------------------------------------------------
def compare_field(field, user_val, ocr_val, ocr_conf, extra=None):
    """Return (status, similarity, note). status in MATCH / PARTIAL / MISMATCH."""
    extra = extra or {}
    if field in ("aadhaar_number", "vid", "pan_number", "dl_number"):
        if extra.get("masked") and field == "aadhaar_number":
            ok = user_val[-4:] == ocr_val[-4:]
            return ("PARTIAL" if ok else "MISMATCH", 1.0 if ok else 0.0,
                    "card is masked; only the last 4 digits could be compared")
        sim = similarity(user_val, ocr_val)
        if user_val == ocr_val:
            return "MATCH", 1.0, ""
        d = hamming(user_val, ocr_val)
        if d == 1:
            return "PARTIAL", sim, "differs by 1 character (possible OCR error)"
        return "MISMATCH", sim, f"differs by {d} characters"
    if field in ("name", "father_name"):
        a, b = normalize_name(user_val), normalize_name(ocr_val)
        sim = token_sort_similarity(a, b)
        # initials: "M S DHONI" vs "MAHENDRA SINGH DHONI"
        if sim < 0.9 and a.split() and b.split() and len(a.split()) == len(b.split()):
            if all(x == y or (len(x) == 1 and y.startswith(x)) or (len(y) == 1 and x.startswith(y))
                   for x, y in zip(a.split(), b.split())):
                return "PARTIAL", sim, "matches with initials"
        if a == b or " ".join(sorted(a.split())) == " ".join(sorted(b.split())):
            return "MATCH", 1.0, "" if a == b else "same words in a different order"
        if ocr_equivalent(a, b):
            return "MATCH", sim, "differs only by common OCR letter confusions"
        if sim >= 0.75:
            return "PARTIAL", sim, "names are similar but not identical"
        return "MISMATCH", sim, ""
    if field in ("dob", "issue_date"):
        du, do = parse_date(user_val), parse_date(ocr_val)
        if du and do and du == do:
            return "MATCH", 1.0, ""
        if du and do and (du.day, du.month) == (do.month, do.day) and du.year == do.year:
            return "PARTIAL", 0.8, "day and month swapped"
        sim = similarity(user_val, ocr_val)
        if sim >= 0.9:
            return "PARTIAL", sim, "differs by one digit (possible OCR error)"
        return "MISMATCH", sim, ""
    if field == "yob":
        return ("MATCH", 1.0, "") if user_val[-4:] == ocr_val[-4:] else ("MISMATCH", 0.0, "")
    if field == "address":
        ua, oa = normalize_address(user_val), normalize_address(ocr_val)
        utok = [t for t in ua.split() if len(t) > 1]
        otok = oa.split()
        hit = sum(1 for t in utok if t in otok or get_close_matches(t, otok, n=1, cutoff=0.8))
        sim = hit / len(utok) if utok else 0.0
        pin_u, pin_o = find_pincode(ua), find_pincode(oa)
        pin_ok = pin_u is not None and pin_u == pin_o
        note = f"PIN {'matches' if pin_ok else 'differs / missing'}; {sim:.0%} of address words found"
        if pin_ok and sim >= 0.6:
            return "MATCH", sim, note
        if pin_ok or sim >= 0.5:
            return "PARTIAL", sim, note
        return "MISMATCH", sim, note
    if field == "state":
        a, b = canonical_state(user_val), canonical_state(ocr_val)
        return ("MATCH", 1.0, "") if a and a == b else ("MISMATCH", similarity(user_val, ocr_val), "")
    if field == "vehicle_type":
        a, b = set(user_val.split()), set(ocr_val.split())
        if a == b:
            return "MATCH", 1.0, ""
        inter = len(a & b) / len(a | b) if a | b else 0.0
        return ("PARTIAL" if inter else "MISMATCH"), inter, f"card: {', '.join(sorted(b)) or '-'}"
    # gender, blood group, rto
    ok = user_val.upper().replace(" ", "") == ocr_val.upper().replace(" ", "")
    return ("MATCH", 1.0, "") if ok else ("MISMATCH", similarity(user_val.upper(), ocr_val.upper()), "")


# --------------------------------------------------------------------------------------
# Main class
# --------------------------------------------------------------------------------------
class IDCardVerifier:
    def __init__(self, model_path: str = BEST_MODEL_PATH, conf: float = 0.35, iou: float = 0.45,
                 imgsz: int = 800, gpu: bool | None = None, languages=("en",),
                 use_locator: bool = True, locator_path: str = LOCATOR_MODEL_PATH):
        import torch
        import easyocr
        from ultralytics import YOLO

        self.gpu = torch.cuda.is_available() if gpu is None else gpu
        self.device = 0 if self.gpu else "cpu"
        self.model = YOLO(model_path)
        self.model_path = model_path
        self.conf, self.iou, self.imgsz = conf, iou, imgsz
        self.reader = easyocr.Reader(list(languages), gpu=self.gpu, verbose=False)
        # Card locator: optional; without its weights the pipeline is unchanged.
        self.locator_path = locator_path
        self.locator = YOLO(locator_path) if use_locator and locator_path and os.path.exists(locator_path) else None

    def locate_cards(self, img):
        """Whole cards on the image (incl. the cut-out cards of an e-Aadhaar letter), best first.
        Returns [{"class", "confidence", "bbox" (xyxy pixels)}]; empty when the locator is off."""
        if self.locator is None:
            return []
        r = self.locator.predict(img, imgsz=640, conf=LOCATOR_CONF, device=self.device, verbose=False)[0]
        boxes = [{"class": LOCATOR_CLASSES[int(c)], "confidence": round(float(cf), 3),
                  "bbox": [round(float(v), 1) for v in b]}
                 for c, cf, b in zip(r.boxes.cls.tolist(), r.boxes.conf.tolist(), r.boxes.xyxy.tolist())]
        return sorted(boxes, key=lambda b: -b["confidence"])[:LOCATOR_MAX_BOXES]

    # ---------------- image quality ----------------
    @staticmethod
    def quality_checks(img):
        h, w = img.shape[:2]
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        # measure sharpness at a fixed width: Laplacian variance drops on large, smooth photos
        norm = cv2.resize(gray, (1000, max(1, int(h * 1000 / w))), interpolation=cv2.INTER_AREA) if w > 1000 else gray
        blur = float(cv2.Laplacian(norm, cv2.CV_64F).var())
        bright = float(gray.mean())
        warnings = []
        if min(h, w) < 300:
            warnings.append(f"Low resolution ({w}x{h}); text may be unreadable. Upload at least 600 px wide.")
        if blur < 60:
            warnings.append(f"Image looks blurry (sharpness {blur:.0f} < 60).")
        if bright < 50:
            warnings.append("Image is too dark.")
        elif bright > 225:
            warnings.append("Image is over-exposed / too bright.")
        return {"width": w, "height": h, "sharpness": blur, "brightness": bright, "warnings": warnings}

    # ---------------- detection ----------------
    def _predict(self, img):
        res = self.model.predict(img, conf=self.conf, iou=self.iou, imgsz=self.imgsz, device=self.device,
                                 verbose=False)[0]
        dets = []
        for b in res.boxes:
            x1, y1, x2, y2 = [float(v) for v in b.xyxy[0]]
            dets.append({"class": self.model.names[int(b.cls)], "confidence": float(b.conf),
                         "bbox": [x1, y1, x2, y2]})
        return dets

    # ---------------- orientation ----------------
    @staticmethod
    def _rotate_bound(img, angle):
        """Rotate by `angle` degrees (counter-clockwise) without cropping the corners."""
        h, w = img.shape[:2]
        M = cv2.getRotationMatrix2D((w / 2, h / 2), angle, 1.0)
        c, s = abs(M[0, 0]), abs(M[0, 1])
        nw, nh = int(h * s + w * c), int(h * c + w * s)
        M[0, 2] += nw / 2 - w / 2
        M[1, 2] += nh / 2 - h / 2
        return cv2.warpAffine(img, M, (nw, nh), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)

    @staticmethod
    def _rot90(img, k):
        return {0: img, 90: cv2.rotate(img, cv2.ROTATE_90_CLOCKWISE), 180: cv2.rotate(img, cv2.ROTATE_180),
                270: cv2.rotate(img, cv2.ROTATE_90_COUNTERCLOCKWISE)}[k]

    def text_angle(self, img):
        """Dominant text-line angle in degrees (-90..90) from EasyOCR's CRAFT text regions, or None."""
        h, w = img.shape[:2]
        s = min(1.0, 1000 / max(h, w))
        small = cv2.resize(img, None, fx=s, fy=s, interpolation=cv2.INTER_AREA) if s < 1 else img
        hor, free = self.reader.detect(small, slope_ths=0.0, ycenter_ths=0.0, height_ths=0.0, width_ths=0.0,
                                       add_margin=0.0, min_size=8)
        angles, weights = [], []
        for x1, x2, y1, y2 in hor[0]:
            if x2 - x1 > 1.5 * (y2 - y1):
                angles.append(0.0)
                weights.append(x2 - x1)
        for poly in free[0]:
            (_, _), (rw, rh), a = cv2.minAreaRect(np.array(poly, dtype=np.float32))
            if rw < rh:
                rw, rh, a = rh, rw, a + 90
            if rw >= 1.5 * rh:  # only elongated regions are text lines
                angles.append((a + 90) % 180 - 90)
                weights.append(rw)
        if not angles:
            return None
        angles, weights = np.array(angles), np.array(weights)
        hist = np.zeros(180)
        for a, wt in zip(angles, weights):
            hist[int(round(a)) % 180] += wt
        hist = np.convolve(np.r_[hist[-3:], hist, hist[:3]], np.ones(7), "valid")  # circular smoothing
        peak = int(np.argmax(hist))
        diff = ((angles - peak) + 90) % 180 - 90
        sel = np.abs(diff) <= 4
        est = float(peak + np.average(diff[sel], weights=weights[sel]))
        return (est + 90) % 180 - 90

    @staticmethod
    def _find_card_quad(img):
        """Find the 4 corners of a card photographed on a background (for perspective correction)."""
        h, w = img.shape[:2]
        s = min(1.0, 800 / max(h, w))
        small = cv2.resize(img, None, fx=s, fy=s, interpolation=cv2.INTER_AREA) if s < 1 else img
        gray = cv2.GaussianBlur(cv2.cvtColor(small, cv2.COLOR_BGR2GRAY), (5, 5), 0)
        edges = cv2.dilate(cv2.Canny(gray, 50, 150), np.ones((3, 3), np.uint8), iterations=2)
        cnts, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        area_img = small.shape[0] * small.shape[1]
        for c in sorted(cnts, key=cv2.contourArea, reverse=True)[:5]:
            area = cv2.contourArea(c)
            if not 0.2 * area_img <= area <= 0.92 * area_img:
                continue
            approx = cv2.approxPolyDP(c, 0.02 * cv2.arcLength(c, True), True)
            if len(approx) != 4 or not cv2.isContourConvex(approx):
                continue
            pts = approx.reshape(4, 2).astype(np.float32) / s
            sm, df = pts.sum(1), np.diff(pts, axis=1).ravel()
            quad = np.array([pts[np.argmin(sm)], pts[np.argmin(df)], pts[np.argmax(sm)], pts[np.argmax(df)]])
            wid = max(np.linalg.norm(quad[1] - quad[0]), np.linalg.norm(quad[2] - quad[3]))
            hei = max(np.linalg.norm(quad[3] - quad[0]), np.linalg.norm(quad[2] - quad[1]))
            if min(wid, hei) < 50 or not 1.3 <= max(wid, hei) / min(wid, hei) <= 1.9:  # ID-1 card = 1.586
                continue
            return quad, (int(wid), int(hei))
        return None

    @staticmethod
    def _warp(img, quad, size):
        w, h = size
        dst = np.array([[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]], dtype=np.float32)
        return cv2.warpPerspective(img, cv2.getPerspectiveTransform(quad.astype(np.float32), dst), (w, h),
                                   flags=cv2.INTER_CUBIC)

    def _deskew(self, img):
        """Make text lines horizontal (two passes). Returns (image, total_angle)."""
        total = 0.0
        for limit in (3.0, 1.0):  # < 3 degrees on the first pass is mostly estimation noise
            a = self.text_angle(img)
            if a is None:
                break
            a = (a + 45) % 90 - 45  # residual tilt; 90/180/270 is decided separately
            if abs(a) < limit:
                break
            img = self._rotate_bound(img, a)
            total += a
        return img, total

    PROBE_ORDER = ["aadhaar_number", "pan_number", "dl_number", "vid", "dob", "name", "father_name", "gender"]

    def _orientation_score(self, img):
        """Score an orientation by YOLO detections + whether OCR reads valid, confident text."""
        dets = self._predict(img)
        has_card = any(d["class"] in CARD_CLASSES for d in dets)
        score = (1.0 if has_card else 0.0) + 0.15 * sum(d["confidence"] for d in dets if d["class"] in CLASS_TO_FIELD)
        probes, seen = [], set()
        cand = [d for d in dets if CLASS_TO_FIELD.get(d["class"]) in self.PROBE_ORDER]
        cand.sort(key=lambda d: (self.PROBE_ORDER.index(CLASS_TO_FIELD[d["class"]]), -d["confidence"]))
        for d in cand:
            field = CLASS_TO_FIELD[d["class"]]
            if field in seen:
                continue
            seen.add(field)
            variants = self._crop_variants(img, d["bbox"], field)
            lines = self._readtext(variants[-1][1] if len(variants) > 1 and variants[1][0] == "upscaled"
                                   else variants[0][1]) if variants else []
            cleaned = CLEANERS[field](lines) if lines else {"value": "", "corrections": []}
            value = cleaned["value"]
            conf = float(np.mean([l["conf"] for l in lines])) if lines else 0.0
            # Upside-down text can be coerced into a valid pattern ("DDOPA0000E"), so a probe only
            # counts when it needed few corrections and OCR was reasonably confident.
            valid = bool(value) and not RULES[field](value) and len(cleaned["corrections"]) <= 2 and conf >= 0.25
            weight = 1.0 if field in ("aadhaar_number", "pan_number", "dl_number", "vid") else \
                0.5 if field == "dob" else 0.3 if field == "gender" else 0.2
            score += conf + (weight if valid else 0.0)
            probes.append({"field": field, "value": value, "valid": valid, "ocr_confidence": conf})
            if len(probes) == 3:
                break
        strong = has_card and len(dets) >= 4 and any(p["valid"] and p["field"] in ID_FIELD.values()
                                                     and p["ocr_confidence"] >= 0.5 for p in probes) \
            and np.mean([p["ocr_confidence"] for p in probes]) >= 0.55
        return score, dets, probes, strong

    def normalize_orientation(self, img):
        """Perspective-correct, deskew and choose the 0/90/180/270 orientation.

        Returns (image, detections, info).  Bounding boxes refer to the returned image.
        """
        info = {"perspective_corrected": False, "deskew_angle": 0.0, "rotation": 0, "uncertain": False,
                "candidates": []}
        UPRIGHT_PRIOR = 0.4  # most uploads are already upright
        # Straighten first (cheap, ~0.1 s): even a 10 degree tilt makes field crops cut off text.
        straight, angle = self._deskew(img)
        first = "deskewed" if abs(angle) >= 1 else "original"
        # fast path: upright after deskew and clearly readable
        s0, d0, p0, strong0 = self._orientation_score(straight)
        s0 += UPRIGHT_PRIOR
        if first == "deskewed" and abs(angle) < 6 and not strong0:
            # a small estimated tilt may be noise: keep it only if it reads better than the original
            so, do, po, strongo = self._orientation_score(img)
            so += UPRIGHT_PRIOR + 0.1
            info["candidates"].append({"base": "original", "rotation": 0, "score": so, "probes": po})
            if so >= s0:
                straight, angle, first, s0, d0, p0, strong0 = img, 0.0, "original", so, do, po, strongo
        info["candidates"].append({"base": first, "rotation": 0, "score": s0, "probes": p0})
        if strong0:
            info.update(deskew_angle=round(angle, 2), best_score=s0, margin=None)
            return straight, d0, info

        bases = [(first, straight, angle, False)]
        quad = self._find_card_quad(img)
        if quad is not None:
            warped, _ = self._deskew(self._warp(img, *quad))
            bases.append(("perspective", warped, 0.0, True))

        upright = {"score": s0, "img": straight, "dets": d0, "rotation": 0, "angle": angle, "persp": False,
                   "probes": p0}
        best = upright
        scores, found_strong = [s0], False
        for name, base, angle, persp in bases:
            for k in (0, 90, 180, 270):
                if name == first and k == 0:
                    continue  # already scored
                im = self._rot90(base, k)
                s, d, p, strong = self._orientation_score(im)
                info["candidates"].append({"base": name, "rotation": k, "score": s, "probes": p})
                scores.append(s)
                if s > best["score"]:
                    best = {"score": s, "img": im, "dets": d, "rotation": k, "angle": angle, "persp": persp,
                            "probes": p}
                if strong:  # clearly readable: stop searching
                    found_strong = True
                    break
            if found_strong:
                break
        # Leave the upright orientation only on clear evidence: a real lead AND at least one valid read.
        switched = best is not upright
        if switched and not found_strong and (best["score"] - s0 < 0.3 or not any(p["valid"] for p in best["probes"])):
            best, switched = upright, False
            info["kept_upright"] = "no orientation was clearly better"
        top = sorted(scores, reverse=True)
        margin = (top[0] - top[1]) if len(top) > 1 else top[0]
        info.update(rotation=best["rotation"], deskew_angle=round(best["angle"], 2),
                    perspective_corrected=best["persp"], best_score=best["score"], margin=margin,
                    uncertain=bool(not found_strong and
                                   (not any(p["valid"] for p in best["probes"]) or (switched and margin < 0.3))))
        return best["img"], best["dets"], info

    def detect(self, img, auto_orient=True):
        """Returns (image_used, detections, orientation_info)."""
        if auto_orient:
            return self.normalize_orientation(img)
        return img, self._predict(img), {"perspective_corrected": False, "deskew_angle": 0.0, "rotation": 0,
                                         "uncertain": False, "candidates": [], "disabled": True}

    def page_text(self, img, extra_text="", text_lines=None):
        """Whole-page OCR: keywords and valid ID numbers anywhere on the image (used for doc type and
        for matching an ID number printed several times, e.g. on an e-Aadhaar letter).
        extra_text: text already read from field boxes, also searched for keywords.
        text_lines: the text layer of a digital PDF page (exact text, used next to the OCR)."""
        t0 = datetime.now()
        h, w = img.shape[:2]
        s = min(1.0, PAGE_OCR_MAX_SIDE / max(h, w))
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        if s < 1:
            gray = cv2.resize(gray, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
        lines = [(t, float(c)) for _, t, c in self.reader.readtext(gray, detail=1, batch_size=32) if c >= 0.2]
        lines += [(t, 1.0) for t in (text_lines or [])]
        letters = re.sub(r"[^A-Z]", "", (" ".join(t for t, _ in lines) + " " + extra_text).upper())
        keywords = {t: [k for k in kws if keyword_in(k, letters)] for t, kws in DOC_KEYWORDS.items()}
        other = {name: [k for k in kws if keyword_in(k, letters)] for name, kws in OTHER_DOC_KEYWORDS.items()}
        return {"ran": True, "seconds": (datetime.now() - t0).total_seconds(), "lines": len(lines),
                "pdf_text_lines": len(text_lines or []),
                "keywords": {t: k for t, k in keywords.items() if k},
                "other_documents": {n: k for n, k in other.items() if k},
                "ids": find_page_ids(lines)}

    def decide_doc_type(self, dets, class_reads, img, force_page=False, text_lines=None):
        """Decide Aadhaar / PAN / DL from evidence that checks out (see MIN_DOC_POINTS above).

        class_reads: {yolo class: best OCR read of that class}.
        Returns (doc_type or None, confidence, card_box, evidence, cards, page).
        """
        cards = sorted([d for d in dets if d["class"] in CARD_CLASSES], key=lambda d: -d["confidence"])
        evidence = {t: {"points": 0, "id_number": None, "keywords": [], "valid_fields": [],
                        "failed_fields": [], "card_box": False, "strong": False, "qualifies": False}
                    for t in ID_FIELD}
        for c, r in sorted(class_reads.items()):
            f = CLASS_TO_FIELD[c]
            for t, ev in evidence.items():
                if f not in DOC_FIELDS[t]:
                    continue
                if f == ID_FIELD[t]:
                    if r["valid"]:
                        ev["id_number"] = {"value": r["value"], "source": f"'{c}' box"}
                    else:
                        ev["failed_fields"].append(c)
                elif r["valid"] and r["ocr_confidence"] >= MIN_FIELD_OCR_CONF:
                    ev["valid_fields"].append(c)
                else:
                    ev["failed_fields"].append(c)

        # The card-box class is only supporting evidence (+1): it can never make a type qualify alone.
        for c in cards:
            if c["confidence"] >= 0.5:
                evidence[CARD_CLASSES[c["class"]]]["card_box"] = True

        def score():
            for ev in evidence.values():
                ev["strong"] = bool(ev["id_number"] or ev["keywords"])
                ev["points"] = (ID_POINTS if ev["id_number"] else 0) + (KEYWORD_POINTS if ev["keywords"] else 0) \
                    + len(ev["valid_fields"]) + (CARD_BOX_POINTS if ev.get("card_box") else 0)
                ev["qualifies"] = ev["strong"] and ev["points"] >= MIN_DOC_POINTS
            return [t for t, ev in evidence.items() if ev["qualifies"]]

        ok = score()
        page = {"ran": False}
        # Fast path: exactly one type qualifies and its ID number was read from its own box.
        if force_page or not (len(ok) == 1 and evidence[ok[0]]["id_number"]):
            page = self.page_text(img, " ".join(r["raw_text"] for r in class_reads.values()), text_lines)
            for t, ev in evidence.items():
                ev["keywords"] = page["keywords"].get(t, [])
                ids = page["ids"].get(ID_FIELD[t], [])
                if not ev["id_number"] and len(ids) == 1:
                    ev["id_number"] = {"value": ids[0]["value"], "source": "page text"}
            ok = score()
        if ok and page.get("other_documents"):
            # e.g. a voter ID with "Election Commission" printed: keywords alone are not enough then
            ok = [t for t in ok if evidence[t]["id_number"]]
        if not ok:
            return None, 0.0, None, evidence, cards, page
        ok.sort(key=lambda t: (-evidence[t]["points"], not evidence[t]["id_number"]))
        doc_type = ok[0]
        conf = min(0.99, evidence[doc_type]["points"] / 6)
        # The card box is used only as a geometric frame, and only when its class agrees.
        same = [c for c in cards if CARD_CLASSES[c["class"]] == doc_type]
        return doc_type, conf, (same[0] if same else None), evidence, cards, page

    @staticmethod
    def _inside_fraction(box, card):
        x1, y1, x2, y2 = box
        cx1, cy1, cx2, cy2 = card
        ix = max(0, min(x2, cx2) - max(x1, cx1))
        iy = max(0, min(y2, cy2) - max(y1, cy1))
        return ix * iy / max(1.0, (x2 - x1) * (y2 - y1))

    @staticmethod
    def _box_rules(det, card_box, img_shape, doc_type):
        """Return a reason string when a field box must be rejected, else None."""
        x1, y1, x2, y2 = det["bbox"]
        area = max(1.0, (x2 - x1) * (y2 - y1))
        H, W = img_shape[:2]
        field = CLASS_TO_FIELD.get(det["class"])
        if doc_type and field and field not in DOC_FIELDS[doc_type]:
            return f"'{det['class']}' is not a field of {with_article(DOC_LABELS[doc_type])}"
        ref_area = W * H
        if card_box and not card_box.get("unreliable"):
            cx1, cy1, cx2, cy2 = card_box["bbox"]
            ref_area = max(1.0, (cx2 - cx1) * (cy2 - cy1))
            if IDCardVerifier._inside_fraction(det["bbox"], card_box["bbox"]) < 0.5:
                return "box lies outside the detected card"
        limit = 0.45 if field == "address" else 0.25
        if area / ref_area > limit and det["class"] not in GRAPHIC_CLASSES:
            return f"box covers {area / ref_area:.0%} of the card (too large for a '{det['class']}' field)"
        return None

    # ---------------- OCR ----------------
    def _readtext(self, img, allowlist=None):
        kw = {"detail": 1, "paragraph": False}
        if allowlist:
            kw["allowlist"] = allowlist
        out = []
        for box, text, conf in self.reader.readtext(img, **kw):
            pts = np.array(box, dtype=float)
            out.append({"text": text, "conf": float(conf), "cx": float(pts[:, 0].mean()),
                        "cy": float(pts[:, 1].mean()), "h": float(pts[:, 1].max() - pts[:, 1].min())})
        # reading order: rows by y, then x
        out.sort(key=lambda l: l["cy"])
        rows, cur = [], []
        for l in out:
            if cur and abs(l["cy"] - np.mean([c["cy"] for c in cur])) > 0.6 * max(8, np.mean([c["h"] for c in cur])):
                rows.append(cur)
                cur = []
            cur.append(l)
        if cur:
            rows.append(cur)
        return [l for row in rows for l in sorted(row, key=lambda l: l["cx"])]

    def _crop_variants(self, img, bbox, field):
        H, W = img.shape[:2]
        x1, y1, x2, y2 = bbox
        pad = max(3, int(0.12 * (y2 - y1)))
        x1, y1 = max(0, int(x1) - pad), max(0, int(y1) - pad)
        x2, y2 = min(W, int(x2) + pad), min(H, int(y2) + pad)
        crop = img[y1:y2, x1:x2]
        if crop.size == 0:
            return []
        gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
        h, w = gray.shape
        variants = [("original", gray)]
        if h < 40:
            s = min(4.0, 64.0 / max(h, 1))
            variants.append(("upscaled", cv2.resize(gray, None, fx=s, fy=s, interpolation=cv2.INTER_CUBIC)))
        else:
            clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
            variants.append(("contrast", clahe.apply(gray)))
        if h > 1.6 * w:  # vertical text (e.g. Aadhaar issue date)
            variants.append(("rot90cw", cv2.rotate(gray, cv2.ROTATE_90_CLOCKWISE)))
            variants.append(("rot90ccw", cv2.rotate(gray, cv2.ROTATE_90_COUNTERCLOCKWISE)))
        return variants

    def ocr_field(self, img, det, field):
        """Run multi-pass OCR on a field box and return the best cleaned candidate."""
        variants = self._crop_variants(img, det["bbox"], field)
        passes = [(name, im, None) for name, im in variants]
        if field in ALLOWLISTS and variants:
            passes.append((variants[-1][0] + "+allowlist", variants[-1][1], ALLOWLISTS[field]))
        cleaner, rule = CLEANERS[field], RULES[field]
        candidates = []
        for name, im, allow in passes:
            lines = self._readtext(im, allow)
            if not lines:
                continue
            cleaned = cleaner(lines)
            value = cleaned["value"]
            errors = rule(value) if value else ["nothing readable"]
            if field == "aadhaar_number" and cleaned.get("masked"):
                errors = []
            conf = float(np.mean([l["conf"] for l in lines]))
            score = (0 if errors else 1.0) + 0.5 * conf - 0.03 * len(cleaned["corrections"]) + \
                (0.05 if value else -1)
            candidates.append({"pass": name, "raw_text": " | ".join(l["text"] for l in lines),
                               "ocr_confidence": conf, "value": value, "valid": not errors,
                               "errors": errors, "corrections": cleaned["corrections"],
                               "extra": {k: v for k, v in cleaned.items() if k not in ("value", "corrections")},
                               "score": score})
        if not candidates:
            return {"pass": None, "raw_text": "", "ocr_confidence": 0.0, "value": "", "valid": False,
                    "errors": ["OCR could not read any text in this box"], "corrections": [], "extra": {},
                    "score": -1, "all_passes": []}
        candidates.sort(key=lambda c: -c["score"])
        best = dict(candidates[0])
        best["all_passes"] = [{"pass": c["pass"], "raw_text": c["raw_text"], "value": c["value"],
                               "valid": c["valid"], "ocr_confidence": c["ocr_confidence"]} for c in candidates]
        return best

    # ---------------- full pipeline ----------------
    def process(self, image, form: dict | None = None, expected_doc_type: str | None = None,
                auto_orient: bool = True, manual_rotation: int = 0, pdf_password: str | None = None,
                pdf_page: int | None = None):
        """Detect, OCR, validate and (optionally) verify against the user's form.

        image: path, BGR numpy array, or raw bytes of an image OR a PDF.
        form:  {field: value} using the keys in FORM_FIELDS.
        expected_doc_type: 'aadhaar' | 'pan' | 'dl' | 'none' (the type the user claims to upload;
                           'none' = a random / other card, verified with an empty form).
        auto_orient: perspective-correct, deskew and pick the upright 0/90/180/270 orientation.
        manual_rotation: rotate clockwise by 0/90/180/270 before anything else (user override).
        pdf_password: password of an encrypted PDF (e.g. e-Aadhaar).
        pdf_page: 1-based page to check; None = check up to MAX_PDF_PAGES pages and use the best one.
        Returns (report, image_used). For a PDF, image_used is the rendered page that was used.
        """
        t0 = datetime.now()
        data = self._read_bytes(image)
        if data is None or not is_pdf(data):
            report, img_used = self._process_image(self._load(image if data is None else data), form,
                                                   expected_doc_type, auto_orient, manual_rotation)
            report["source"] = {"type": "image"}
            return report, img_used

        pages, total = load_pdf_pages(data, pdf_password,
                                      max_pages=max(MAX_PDF_PAGES, pdf_page or 0))
        if pdf_page is not None:
            if not 1 <= pdf_page <= total:
                raise ValueError(f"Page {pdf_page} does not exist; the PDF has {total} page(s).")
            pages = [p for p in pages if p["number"] == pdf_page]
        results = []
        for p in pages:
            renderer = None
            if p["kind"] == "vector":  # a digital page can be re-rendered sharper around a located card
                renderer = (lambda box, p=p: render_pdf_region(data, pdf_password, p["number"] - 1, p["scale"],
                                                               p["trim_offset"], box))
            rep, im = self._process_image(p["image"], form, expected_doc_type, auto_orient, manual_rotation,
                                          text_lines=p["text_lines"], region_renderer=renderer)
            results.append((self._page_rank(rep, expected_doc_type), p, rep, im))
            if (rep.get("verification") or {}).get("decision") == "VERIFIED":
                break  # good enough, skip the remaining pages
        rank, best_page, report, img_used = max(results, key=lambda r: r[0])
        report["source"] = {
            "type": "pdf", "pages_in_pdf": total, "pages_checked": [r[1]["number"] for r in results],
            "page_used": best_page["number"], "text_layer": bool(best_page["text_lines"]),
            "page_kind": best_page["kind"], "render_scale": best_page["render_scale"],
            "rendered_size_px": [int(best_page["image"].shape[1]), int(best_page["image"].shape[0])],
            "encrypted": bool(pdf_password),
            "page_results": [{"page": r[1]["number"], "document": r[2]["document"]["label"],
                              "points": (r[2]["document"]["evidence"].get(r[2]["document"]["type"]) or {})
                              .get("points", 0),
                              "decision": (r[2].get("verification") or {}).get("decision")} for r in results]}
        if len(results) > 1:
            report["warnings"].insert(0, f"PDF: checked page(s) {', '.join(str(r[1]['number']) for r in results)}"
                                         f" of {total}; using page {best_page['number']}.")
        if total > len(pages) and pdf_page is None:
            report["warnings"].append(f"Only the first {len(pages)} of {total} PDF pages were checked.")
        report["processing_time_sec"] = (datetime.now() - t0).total_seconds()
        return report, img_used

    @staticmethod
    def _page_rank(report, expected_doc_type):
        """Pick the PDF page that best shows the document: claimed type first, then evidence, then decision."""
        doc = report["document"]
        dec = (report.get("verification") or {}).get("decision")
        # With "none" claimed, a page that IS an ID card must win, so the user is told about it.
        claimed = doc["type"] == expected_doc_type and expected_doc_type != "none"
        return (claimed, doc["type"] != "none",
                (doc["evidence"].get(doc["type"]) or {}).get("points", 0),
                {"VERIFIED": 3, "NEEDS_REVIEW": 2, "REJECTED": 1}.get(dec, 0))

    def _process_image(self, img, form, expected_doc_type, auto_orient, manual_rotation, text_lines=None,
                       region_renderer=None):
        """Read the whole image as before; if the card locator finds cards that are not already filling the
        image (e.g. the cut-out cards of an e-Aadhaar letter), also read each card crop and keep whichever
        reading gives the best-supported result. The whole-image result wins ties."""
        t0 = datetime.now()
        whole, whole_img, whole_int = self._process_view(img, form, expected_doc_type, auto_orient,
                                                         manual_rotation, text_lines)
        whole_int["view"] = "whole image"
        info = {"enabled": self.locator is not None, "used": False}
        if self.locator is not None:
            info["weights"] = os.path.relpath(self.locator_path, BASE_DIR)
        if self.locator is None:
            whole["locator"] = info
            return whole, whole_img

        src = self._rot90(img, int(manual_rotation) % 360) if manual_rotation else img
        H, W = src.shape[:2]
        boxes = self.locate_cards(src)
        info["boxes"] = [dict(b, area_share=round((b["bbox"][2] - b["bbox"][0]) * (b["bbox"][3] - b["bbox"][1]) /
                                                  (W * H), 3)) for b in boxes]
        if not boxes:
            info["skipped"] = "no card located"
        elif any(b["area_share"] > LOCATOR_SKIP_AREA for b in info["boxes"]):
            info["skipped"] = f"a card covers more than {LOCATOR_SKIP_AREA:.0%} of the image (already a tight card)"
        if "skipped" in info:
            whole["locator"] = info
            return whole, whole_img

        # Read every located card on its own.
        views = []
        for i, b in enumerate(boxes):
            crop, meta = self._crop_card(src, b["bbox"], region_renderer if not manual_rotation else None)
            if crop is None:
                continue
            rep, cimg, internal = self._process_view(crop, form, expected_doc_type, auto_orient, 0, None,
                                                     low_res=meta["low_res"])
            internal["view"] = f"card {i + 1} crop"
            views.append({"id": i, "box": b, "meta": meta, "report": rep, "img": cimg, "int": internal})

        # Combine ALL readings of the same card (whole image + its located cards); per field the clearest
        # read is used, whether it matches the form or not. Never pick the view that happens to verify:
        # a crop without a field (e.g. the back card has no DOB) must not hide a mismatch seen elsewhere.
        # Only when the image shows two different credible ID numbers (two people) is each ID read alone.
        def cred_id(internal):
            t = internal["doc_type"]
            e = (internal["extracted"].get(ID_FIELD[t]) or {}) if t else {}
            if e.get("valid") and len(e.get("corrections", [])) <= 2 and (e.get("ocr_confidence") or 0) >= 0.4:
                return t, e["value"]
            return None

        whole_m = ("whole", whole, whole_int)
        ids = {cred_id(m[2]) for m in [whole_m] + [("crop", v["report"], v["int"]) for v in views]} - {None}
        if len(ids) <= 1:
            cands = [{"name": "whole image + located cards", "members": [whole_m] +
                      [("crop", v["report"], v["int"]) for v in views], "views": views}]
        else:
            cands = []
            for idv in sorted(ids):
                vs = [v for v in views if cred_id(v["int"]) == idv]
                if vs:
                    cands.append({"name": "located card(s) " + ", ".join(str(v["id"] + 1) for v in vs) +
                                  f" ({DOC_LABELS[idv[0]]} {idv[1]})",
                                  "members": [("crop", v["report"], v["int"]) for v in vs], "views": vs})
        scored = []
        for c in cands:
            merged = self._merge_members(c["members"], form, expected_doc_type)
            if merged is None:
                continue
            if merged["doc_type"] and merged["doc_type"] != whole_int["doc_type"] and \
                    not any(cred_id(m[2]) for m in c["members"] if m[2]["doc_type"] == merged["doc_type"]):
                # A crop may change the document type only with a credible ID number: a blurry crop can
                # turn joined, heavily corrected OCR text into a pattern-valid but fake number.
                continue
            scored.append((self._candidate_rank(merged, expected_doc_type, False), c, merged))
        crop_used = False
        if scored:
            rank, best, merged = max(scored, key=lambda s: s[0])
            crop_used = merged["doc_type"] != whole_int["doc_type"] or \
                any(e.get("view") != "whole image" for e in merged["extracted"].values())
        info["views"] = [{"card": v["id"] + 1, "class": v["box"]["class"], "confidence": v["box"]["confidence"],
                          "bbox": v["box"]["bbox"], "crop_size_px": v["meta"]["crop_size"],
                          "read_size_px": [int(v["img"].shape[1]), int(v["img"].shape[0])],
                          "source": v["meta"]["source"], "low_res": v["meta"]["low_res"],
                          "document": v["report"]["document"]["label"],
                          "decision": (v["report"].get("verification") or {}).get("decision")} for v in views]
        info["candidates"] = [{"name": c["name"], "document": DOC_LABELS[m["doc_type"] or "none"],
                               "decision": (m["verification"] or {}).get("decision")} for _, c, m in scored]
        info["chosen"] = best["name"] if crop_used else "whole image"
        if not crop_used:
            whole["locator"] = info
            whole["processing_time_sec"] = (datetime.now() - t0).total_seconds()
            return whole, whole_img

        # A crop reading won: build the report on the uploaded image (after manual rotation).
        info["used"] = True
        report = self._report_from_crops(whole, best, merged, src, manual_rotation)
        report["locator"] = info
        report["processing_time_sec"] = (datetime.now() - t0).total_seconds()
        return to_native(report), src

    def _crop_card(self, img, bbox, region_renderer=None):
        """Crop a located card with padding from the full-resolution image (or re-render it from a
        digital PDF); upscale small crops. Returns (crop, meta)."""
        H, W = img.shape[:2]
        x1, y1, x2, y2 = bbox
        px, py = LOCATOR_PAD * (x2 - x1), LOCATOR_PAD * (y2 - y1)
        x1, y1 = int(max(0, x1 - px)), int(max(0, y1 - py))
        x2, y2 = int(min(W, x2 + px)), int(min(H, y2 + py))
        if x2 - x1 < 20 or y2 - y1 < 20:
            return None, None
        meta = {"offset": [x1, y1], "crop_size": [x2 - x1, y2 - y1], "source": "image crop", "scale": 1.0}
        crop = None
        if region_renderer is not None:
            try:
                crop = region_renderer([x1, y1, x2, y2])
                meta["source"] = "PDF region re-rendered"
            except Exception:  # noqa: BLE001 - fall back to the image crop
                crop = None
        if crop is None:
            crop = img[y1:y2, x1:x2]
        meta["low_res"] = bool(crop.shape[1] < CROP_LOW_RES_WIDTH)
        if crop.shape[1] < CROP_MIN_WIDTH:
            f = CROP_MIN_WIDTH / crop.shape[1]
            crop = cv2.resize(crop, None, fx=f, fy=f, interpolation=cv2.INTER_CUBIC)
        meta["scale"] = crop.shape[1] / (x2 - x1)   # read-image pixels per source pixel
        return crop, meta

    def _merge_members(self, members, form, expected_doc_type):
        """Combine the readings of one candidate (one view, or an Aadhaar front + back pair):
        per field the best valid read; one document type, or None when the members disagree."""
        typed = [m for m in members if m[2]["doc_type"]]
        doc_type = max(typed, key=lambda m: m[2]["evidence"][m[2]["doc_type"]]["points"])[2]["doc_type"] \
            if typed else None
        # readings that decided on another document type belong to another card: leave them out
        members = [m for m in members if m[2]["doc_type"] in (None, doc_type)]
        allowed = set(DOC_FIELDS.get(doc_type, [])) if doc_type else None
        extracted = {}
        # Per field: a valid read wins; between valid reads the whole image wins (today's result is kept),
        # so crops only fill fields the whole image missed or could not read; then OCR confidence.
        def key(kind, e):
            return (bool(e["valid"]), kind == "whole", e["ocr_confidence"] or 0)
        for kind, _, internal in members:
            for f, e in internal["extracted"].items():
                if allowed is not None and f not in allowed:
                    continue
                cur = extracted.get(f)
                if cur is None or key(kind, e) > key(cur["_kind"], cur):
                    extracted[f] = dict(e, view=internal.get("view"), _kind=kind)
        extracted = {f: {k: v for k, v in e.items() if k != "_kind"} for f, e in extracted.items()}
        best_ev = max((m[2]["evidence"].get(doc_type) for m in members if doc_type), default=None,
                      key=lambda e: e["points"] if e else -1)
        page_ids = {}
        for _, _, internal in members:
            for f, vals in internal["page_ids"].items():
                seen = {p["value"] for p in page_ids.get(f, [])}
                page_ids.setdefault(f, []).extend(p for p in vals if p["value"] not in seen)
        ctx = {"doc_id_verified": any(m[2]["context"]["doc_id_verified"] and m[2]["doc_type"] == doc_type
                                      for m in members),
               "suspected": sorted({t for m in members for t in m[2]["context"]["suspected"]}),
               "doc_confidence": max(m[2]["doc_conf"] or 0 for m in members),
               "orientation_uncertain": all(m[2]["context"]["orientation_uncertain"] for m in members),
               "quality_warnings": [], "page_ids": page_ids}
        verification = None
        if form is not None or expected_doc_type == "none":
            verification = self.verify(form or {}, extracted, doc_type, expected_doc_type, ctx)
        return {"doc_type": doc_type, "extracted": extracted, "evidence": best_ev, "context": ctx,
                "verification": verification, "doc_conf": ctx["doc_confidence"]}

    @staticmethod
    def _candidate_rank(m, expected_doc_type, is_whole):
        """Best-supported reading first: VERIFIED, then the claimed type, then any ID type, then evidence
        points, then matched fields; the whole image wins ties (today's behaviour)."""
        ver = m["verification"] or {}
        matched = sum(1 for r in ver.get("fields", {}).values() if r["status"] == "MATCH")
        claimed = expected_doc_type not in (None, "none") and m["doc_type"] == expected_doc_type
        valid_fields = sum(1 for e in m["extracted"].values() if e["valid"])
        return (ver.get("decision") == "VERIFIED", claimed, m["doc_type"] is not None,
                (m["evidence"] or {}).get("points", 0), matched, is_whole, valid_fields)

    def _report_from_crops(self, whole, cand, merged, src, manual_rotation):
        """Report for a reading made on card crops; boxes are mapped back onto the uploaded image."""
        report = {k: v for k, v in whole.items() if k not in ("verification", "locator")}
        report["image"] = dict(whole["image"], processed_width=src.shape[1], processed_height=src.shape[0],
                               rotation_applied=0, bbox_reference="all bounding boxes refer to the uploaded image "
                               "(after manual rotation); fields were read from the located card crop(s)")
        doc_type = merged["doc_type"]
        views = cand["views"]
        best_doc = max((v["report"]["document"] for v in views),
                       key=lambda d: (d["type"] == (doc_type or "none"),
                                      (d["evidence"].get(d["type"]) or {}).get("points", 0)))
        report["document"] = dict(best_doc, type=doc_type or "none", label=DOC_LABELS[doc_type or "none"],
                                  confidence=merged["doc_conf"], bbox=None, card_box_reliable=False,
                                  detected_from=best_doc.get("detected_from"))
        # Detections: the located cards plus field boxes mapped back (only when the crop was not rotated).
        detections, did = [], 0
        for v in views:
            b = v["box"]
            detections.append({"id": did, "class": f"card: {b['class']}", "field": None,
                               "confidence": b["confidence"], "bbox": b["bbox"], "bbox_format": "xyxy (pixels)",
                               "kind": "card", "used": True, "source": "card locator"})
            did += 1
            o = v["report"]["orientation"]
            mappable = not o["rotation"] and not o["perspective_corrected"] and abs(o["deskew_angle"]) < 0.5
            if not mappable:
                continue
            ox, oy = v["meta"]["offset"]
            s = v["meta"]["scale"]
            for d in v["report"]["detections"]:
                if d["kind"] == "card":
                    continue
                bx = [round(d["bbox"][0] / s + ox, 1), round(d["bbox"][1] / s + oy, 1),
                      round(d["bbox"][2] / s + ox, 1), round(d["bbox"][3] / s + oy, 1)]
                detections.append(dict(d, id=did, bbox=bx, source=f"card {v['id'] + 1} crop"))
                did += 1
        report["detections"] = detections
        extracted = {}
        for f, e in merged["extracted"].items():
            extracted[f] = {k: v for k, v in e.items() if k not in ("extra", "bbox", "detection_id", "view")}
            extracted[f]["source"] = f"{e['source']} on {e.get('view') or 'card crop'}"
        report["extracted_fields"] = extracted
        warnings = [w for w in whole["warnings"] if not w.startswith(("Orientation auto-fixed",
                                                                        "Card orientation is uncertain"))]
        warnings.insert(0, f"Card locator: readings combined from {cand['name']}; each field uses its clearest "
                           "reading (see extracted_fields source).")
        if any(v["meta"]["low_res"] for v in views):
            warnings.append("A located card is small in the image (under "
                            f"{CROP_LOW_RES_WIDTH} px wide): its fields can match but cannot prove a mismatch. "
                            "Upload a sharper image or the original PDF for a full check.")
        report["warnings"] = warnings
        if merged["verification"] is not None:
            report["verification"] = merged["verification"]
        return report

    def _process_view(self, img, form, expected_doc_type, auto_orient, manual_rotation, text_lines=None,
                      low_res=False):
        """Read one image (the whole upload or one located card crop). Returns (report, image_used, internal)."""
        t0 = datetime.now()
        if manual_rotation:
            img = self._rot90(img, int(manual_rotation) % 360)
        quality = self.quality_checks(img)
        img_used, dets, orient = self.detect(img, auto_orient)
        rotation = orient["rotation"]

        # 1. Read every text box once (top-2 per class); the reads are cached and reused below.
        ocr_cache = {}

        def read(cls, bbox):
            key = (cls, tuple(round(v, 1) for v in bbox))
            if key not in ocr_cache:
                ocr_cache[key] = self.ocr_field(img_used, {"bbox": list(key[1])}, CLASS_TO_FIELD[cls])
            return ocr_cache[key]

        class_reads = {}
        for cls in {d["class"] for d in dets if d["class"] in CLASS_TO_FIELD}:
            boxes = sorted((d for d in dets if d["class"] == cls and d["confidence"] >= MIN_FIELD_CONF
                            and self._box_rules(d, None, img_used.shape, None) is None),
                           key=lambda d: -d["confidence"])[:2]
            reads = [read(cls, d["bbox"]) for d in boxes]
            if reads:
                class_reads[cls] = max(reads, key=lambda r: r["score"])

        # 2. Document type from evidence that checks out (+ whole-page OCR when not conclusive).
        doc_type, doc_conf, card_box, evidence, cards, page = self.decide_doc_type(
            dets, class_reads, img_used, force_page=expected_doc_type == "none", text_lines=text_lines)
        warnings = list(quality["warnings"])
        card_says = {CARD_CLASSES[c["class"]] for c in cards if c["confidence"] >= 0.5}
        if doc_type is None and card_says:
            warnings.append("The card-box class suggested " + " / ".join(DOC_LABELS[t] for t in sorted(card_says)) +
                            ", but no valid ID number or printed keyword of it was found; treating the image "
                            "as None / other card.")
        elif doc_type is not None and card_says and doc_type not in card_says:
            warnings.append(f"Card-box class said {' / '.join(DOC_LABELS[t] for t in sorted(card_says))}, but the "
                            f"verified evidence ({self._evidence_text(evidence[doc_type])}) is of "
                            f"{with_article(DOC_LABELS[doc_type])}; using the evidence.")
        if page.get("other_documents"):
            warnings.append("Text of another document found on the image: " +
                            ", ".join(page["other_documents"]) + ".")

        fixes = []
        if orient["perspective_corrected"]:
            fixes.append("perspective corrected")
        if abs(orient["deskew_angle"]) >= 1:
            fixes.append(f"straightened by {orient['deskew_angle']:+.1f} degrees")
        if rotation:
            fixes.append(f"rotated {rotation} degrees clockwise")
        if fixes:
            warnings.append("Orientation auto-fixed: " + ", ".join(fixes) + ".")
        if orient["uncertain"] and auto_orient:
            warnings.append("Card orientation is uncertain; for best results retake the photo upright and flat.")
        qualified = [t for t in evidence if evidence[t]["qualifies"]]
        if len(qualified) > 1 and doc_type:
            warnings.append("Evidence of more than one document type found (" +
                            ", ".join(f"{DOC_LABELS[t]} {evidence[t]['points']} pts" for t in qualified) +
                            f"); using {DOC_LABELS[doc_type]}.")
        if doc_type is None:
            warnings.append("No valid Aadhaar, PAN or driving licence number or printed keyword found: "
                            "document type is None / other card.")

        if card_box is not None:
            texts = [d for d in dets if d["class"] in CLASS_TO_FIELD]
            inside = [d for d in texts if self._inside_fraction(d["bbox"], card_box["bbox"]) >= 0.5]
            if texts and len(inside) < 0.5 * len(texts):
                warnings.append("Card box does not contain most fields; ignoring it for box checks.")
                card_box = dict(card_box, unreliable=True)

        detections, per_field = [], {}
        for i, d in enumerate(sorted(dets, key=lambda d: -d["confidence"])):
            entry = {"id": i, "class": d["class"], "field": CLASS_TO_FIELD.get(d["class"]),
                     "confidence": d["confidence"], "bbox": [round(v, 1) for v in d["bbox"]],
                     "bbox_format": "xyxy (pixels)", "kind": "card" if d["class"] in CARD_CLASSES else
                     "graphic" if d["class"] in GRAPHIC_CLASSES else "text", "used": False}
            if entry["kind"] == "text":
                reason = self._box_rules(d, card_box, img_used.shape, doc_type)
                if reason:
                    entry["rejected_reason"] = reason
                else:
                    per_field.setdefault(entry["field"], []).append(entry)
            elif entry["kind"] == "card" and card_box is not None and d["bbox"] == card_box["bbox"]:
                entry["used"] = True
            detections.append(entry)

        # OCR the top-2 boxes of each field and keep the best candidate.
        extracted = {}
        for field, entries in per_field.items():
            best_entry, best_ocr = None, None
            for e in entries[:2]:
                ocr = read(e["class"], e["bbox"])
                e["ocr"] = {k: v for k, v in ocr.items() if k not in ("score", "extra")}
                rank = ocr["score"] + 0.3 * e["confidence"]
                if best_ocr is None or rank > best_ocr[0]:
                    best_entry, best_ocr = e, (rank, ocr)
            for e in entries:
                if e is not best_entry:
                    e["rejected_reason"] = e.get("rejected_reason") or "duplicate box; a better one was used"
            best_entry["used"] = True
            ocr = best_ocr[1]
            extracted[field] = {"value": ocr["value"], "valid": ocr["valid"], "errors": ocr["errors"],
                                "corrections": ocr["corrections"], "raw_text": ocr["raw_text"],
                                "ocr_confidence": ocr["ocr_confidence"], "detection_confidence":
                                    best_entry["confidence"], "bbox": best_entry["bbox"],
                                "detection_id": best_entry["id"], "extra": ocr["extra"],
                                "source": f"'{best_entry['class']}' box"}
            if low_res:
                extracted[field]["low_res"] = True

        # 3. The ID number may be printed several times (e-Aadhaar letter): if the user's number is not
        #    what the box gave, look at the whole page before calling it a mismatch.
        id_field = ID_FIELD.get(doc_type)
        if id_field and form and form.get(id_field) and not page.get("ran"):
            box_val = (extracted.get(id_field) or {}).get("value")
            if normalize_user_value(id_field, form[id_field]) != box_val:
                page = self.page_text(img_used, text_lines=text_lines)
        page_ids = page.get("ids", {})
        if id_field and len(page_ids.get(id_field, [])) == 1:
            p = page_ids[id_field][0]
            cur = extracted.get(id_field)
            if cur is None or not cur["valid"]:
                extracted[id_field] = {"value": p["value"], "valid": True, "errors": [], "corrections": [],
                                       "raw_text": p["value"], "ocr_confidence": p["ocr_confidence"],
                                       "detection_confidence": None, "bbox": None, "detection_id": None,
                                       "extra": {}, "source": f"page text (seen {p['count']}x)"}

        self._cross_checks(extracted, doc_type, warnings)

        report = {
            "image": {k: v for k, v in quality.items() if k != "warnings"} | {
                "rotation_applied": rotation, "manual_rotation": int(manual_rotation),
                "processed_width": img_used.shape[1], "processed_height": img_used.shape[0],
                "bbox_reference": "all bounding boxes refer to the processed (orientation-corrected) image"},
            "orientation": {"auto": auto_orient, "rotation": rotation, "deskew_angle": orient["deskew_angle"],
                            "perspective_corrected": orient["perspective_corrected"],
                            "uncertain": orient["uncertain"], "score": orient.get("best_score"),
                            "margin": orient.get("margin"),
                            "candidates": [{k: v for k, v in c.items() if k != "probes"} |
                                           {"probes": [f"{p['field']}={'valid' if p['valid'] else 'invalid'}"
                                                       f"@{p['ocr_confidence']:.2f}" for p in c["probes"]]}
                                           for c in orient["candidates"]]},
            "model": {"weights": os.path.relpath(self.model_path, BASE_DIR), "conf_threshold": self.conf,
                      "iou_threshold": self.iou, "imgsz": self.imgsz, "device": "cuda" if self.gpu else "cpu"},
            "document": {"type": doc_type or "none", "label": DOC_LABELS[doc_type or "none"],
                         "confidence": doc_conf, "bbox": card_box["bbox"] if card_box else None,
                         "card_box_reliable": bool(card_box) and not card_box.get("unreliable"),
                         "detected_from": "verified evidence (field OCR rules, page keywords)" if doc_type
                         else None,
                         "min_points_required": MIN_DOC_POINTS,
                         "evidence": {t: dict(e, label=DOC_LABELS[t]) for t, e in evidence.items()},
                         "page_text": {k: v for k, v in page.items()},
                         "card_box_classes": [{"class": c["class"], "confidence": c["confidence"]}
                                              for c in cards]},
            "detections": detections,
            "extracted_fields": {f: {k: v for k, v in e.items() if k != "extra"} for f, e in extracted.items()},
            "warnings": warnings,
        }
        context = {"doc_id_verified": bool(doc_type and evidence[doc_type]["id_number"]),
                   # some real evidence, but not enough to confirm (e.g. "DRIVING LICENCE" printed, no number)
                   "suspected": [t for t, e in evidence.items() if e["strong"] and not e["qualifies"]],
                   "doc_confidence": doc_conf, "orientation_uncertain": orient["uncertain"],
                   "quality_warnings": quality["warnings"], "page_ids": page_ids}
        if form is None and expected_doc_type == "none":
            form = {}  # nothing to compare; still give a decision (NOT_ID_CARD or NEEDS_REVIEW)
        if form is not None:
            report["verification"] = self.verify(form, extracted, doc_type, expected_doc_type, context)
        report["processing_time_sec"] = (datetime.now() - t0).total_seconds()
        internal = {"doc_type": doc_type, "doc_conf": doc_conf, "evidence": evidence, "extracted": extracted,
                    "context": context, "page_ids": page_ids}
        return to_native(report), img_used, internal

    @staticmethod
    def _evidence_text(ev):
        parts = []
        if ev["id_number"]:
            parts.append(f"valid ID number from {ev['id_number']['source']}")
        if ev["keywords"]:
            parts.append("printed " + "/".join(ev["keywords"]))
        if ev["valid_fields"]:
            parts.append("fields " + ", ".join(ev["valid_fields"]))
        return "; ".join(parts) or "nothing"

    @staticmethod
    def _cross_checks(extracted, doc_type, warnings):
        dob = extracted.get("dob")
        if dob and dob["valid"]:
            d = parse_date(dob["value"])
            a = age_on(d)
            if doc_type == "dl" and a < 16:
                dob["valid"] = False
                dob["errors"].append(f"Age {a} is below the minimum driving age")
            yob = extracted.get("yob")
            if yob and yob["valid"] and int(yob["value"]) != d.year:
                warnings.append("Year of birth does not match date of birth on the card.")
        dl = extracted.get("dl_number")
        if dl and dl["valid"] and dob and dob["valid"]:
            if int(dl["value"][4:8]) - parse_date(dob["value"]).year < 16:
                warnings.append("DL issue year from the DL number is before the holder turned 16.")
        st_ = extracted.get("state")
        if dl and dl["valid"] and st_ and st_["valid"]:
            code = DL_CODE_ALIASES.get(dl["value"][:2], dl["value"][:2])
            if INDIAN_STATES.get(canonical_state(st_["value"])) != code:
                warnings.append(f"DL state code '{dl['value'][:2]}' does not match the state on the card.")
        pan = extracted.get("pan_number")
        nm = extracted.get("name")
        if pan and pan["valid"] and nm and nm["value"] and pan["value"][3] == "P":
            initials = {w[0] for w in nm["value"].split()}
            if pan["value"][4] not in initials:
                warnings.append("5th PAN character does not match any initial of the name on the card.")

    @staticmethod
    def verify(form, extracted, doc_type, expected_doc_type=None, context=None):
        context = context or {"doc_id_verified": True, "doc_confidence": 1.0, "orientation_uncertain": False}
        if doc_type == "none":
            doc_type = None
        user = validate_user_form(form, expected_doc_type or doc_type)
        fields, issues = {}, []
        expect_none = expected_doc_type == "none"
        # A card-type mismatch is trusted only when a valid ID number of the detected type was read.
        sure_doc = bool(context.get("doc_id_verified")) and context.get("doc_confidence", 0) >= 0.6
        type_mismatch = bool(expected_doc_type and doc_type and expected_doc_type != doc_type)
        if type_mismatch:
            issues.append(f"You selected {DOC_LABELS[expected_doc_type]} but the image "
                          f"{'is' if sure_doc else 'looks like'} {with_article(DOC_LABELS[doc_type])}.")
        if doc_type is None and not expect_none:
            issues.append("No Aadhaar, PAN or driving licence detected in the image (None / other card).")
        for field, u in user.items():
            row = {"label": FIELD_LABELS.get(field, field), "user_value": u["normalized"],
                   "user_input_valid": u["valid"], "user_input_errors": u["errors"],
                   "user_input_warnings": u["warnings"], "extracted_value": None, "extracted_valid": None,
                   "ocr_confidence": None, "similarity": 0.0, "status": None, "note": ""}
            e = extracted.get(field)
            if field == "dob" and e is None and extracted.get("yob"):  # old Aadhaar: year of birth only
                e = dict(extracted["yob"])
                field_cmp, ucmp = "yob", u["normalized"][-4:]
            else:
                field_cmp, ucmp = field, u["normalized"]
            if not u["valid"]:
                row["status"] = "INVALID_INPUT"
                row["note"] = "; ".join(u["errors"])
            elif e is None:
                row["status"] = "NOT_FOUND"
                row["note"] = "field not detected on the uploaded image"
            else:
                row.update(extracted_value=e["value"], extracted_valid=e["valid"],
                           ocr_confidence=e["ocr_confidence"])
                if not e["value"]:
                    row["status"], row["note"] = "NOT_FOUND", "OCR could not read this field"
                else:
                    status, sim, note = compare_field(field_cmp, ucmp, e["value"], e["ocr_confidence"],
                                                      e.get("extra"))
                    # A mismatch on unreadable OCR is not proof of fraud -> manual review.
                    min_conf = 0.4 if field in ("aadhaar_number", "vid", "pan_number", "dl_number") else 0.3
                    if status == "MISMATCH" and (e["ocr_confidence"] < min_conf or not e["valid"] or
                                                 len(e["corrections"]) >= 3):
                        status, note = "LOW_CONFIDENCE", (note + "; " if note else "") + \
                            "OCR text is unclear, needs manual review"
                    elif status == "MISMATCH" and e.get("low_res"):
                        # read from a small located card (e.g. the cut-out card on a low-resolution letter photo)
                        status, note = "LOW_CONFIDENCE", (note + "; " if note else "") + \
                            "read from a small card crop; a mismatch there is not proof, needs manual review"
                    row.update(status=status, similarity=sim, note=note)
            # ID number printed more than once (e-Aadhaar letter): if the only valid number on the whole
            # page is the user's, it matches even when the chosen box was misread or missing.
            page_vals = {p["value"] for p in context.get("page_ids", {}).get(field, [])}
            if u["valid"] and row["status"] in ("NOT_FOUND", "MISMATCH", "LOW_CONFIDENCE", "PARTIAL") \
                    and page_vals == {u["normalized"]}:
                row.update(status="MATCH", similarity=1.0, extracted_value=u["normalized"], extracted_valid=True,
                           note="matched the number printed on the page (whole-page OCR)")
            fields[field] = row

        statuses = {f: r["status"] for f, r in fields.items()}
        id_field = ID_FIELD.get(doc_type)
        compared = [s for s in statuses.values() if s in ("MATCH", "PARTIAL", "MISMATCH", "LOW_CONFIDENCE")]
        checkable = [s for s in statuses.values() if s != "INVALID_INPUT"]
        unreadable = sum(1 for s in checkable if s in ("NOT_FOUND", "LOW_CONFIDENCE"))
        # Bad photo: orientation unsure, or most submitted fields could not be read.
        bad_photo = bool(context.get("orientation_uncertain")) or (
            len(checkable) >= 2 and unreadable >= 0.5 * len(checkable))
        retake = "Please retake the photo: card upright, flat, fully visible, in good light."
        mismatched = [FIELD_LABELS[f] for f, s in statuses.items() if s == "MISMATCH"]
        if any(s == "INVALID_INPUT" for s in statuses.values()):
            decision = "INVALID_INPUT"
            issues.append("Some form values break the field rules; fix them and resubmit.")
        elif expect_none:
            # The user says this is not an Aadhaar / PAN / DL.
            suspected = context.get("suspected") or []
            if doc_type is None and suspected:
                decision = "NEEDS_REVIEW"
                issues.append("The image looks like " + " / ".join(with_article(DOC_LABELS[t]) for t in suspected) +
                              " (printed text or number found), but it could not be confirmed.")
                issues.append(retake)
            elif doc_type is None:
                decision = "NOT_ID_CARD"
                issues.append("No valid Aadhaar, PAN or driving licence number and no printed keyword of them "
                              "was found: the image is treated as None / other card.")
            else:
                decision = "NEEDS_REVIEW"
        elif doc_type is None:
            decision = "NEEDS_REVIEW"
            issues.append(retake)
        elif type_mismatch:
            # Fields of the claimed type are naturally "not found" on a different card, so only an
            # uncertain orientation (not missing fields) blocks the rejection when the other type's
            # ID number was verified.
            decision = "REJECTED" if sure_doc and not context.get("orientation_uncertain") else "NEEDS_REVIEW"
            if decision == "NEEDS_REVIEW":
                issues.append(retake)
        elif mismatched and bad_photo:
            decision = "NEEDS_REVIEW"
            issues.append("Mismatched fields on a hard-to-read photo (not rejected): " + ", ".join(mismatched))
            issues.append(retake)
        elif mismatched:
            decision = "REJECTED"
            issues.append("Mismatched fields: " + ", ".join(mismatched))
        elif bad_photo and compared and any(s != "MATCH" for s in statuses.values() if s != "NOT_FOUND"):
            decision = "NEEDS_REVIEW"  # (if every readable field matched, the photo was evidently fine)
            issues.append(retake)
        elif not compared:
            decision = "NEEDS_REVIEW"
            issues.append("None of the form fields could be read from the image.")
            issues.append(retake)
        elif id_field in statuses and statuses[id_field] != "MATCH":
            decision = "NEEDS_REVIEW"
            issues.append(f"{FIELD_LABELS[id_field]} could not be confirmed ({statuses[id_field]}).")
        elif any(s in ("PARTIAL", "LOW_CONFIDENCE") for s in compared):
            decision = "NEEDS_REVIEW"
            issues.append("Some fields only partially match: " + ", ".join(
                FIELD_LABELS[f] for f, s in statuses.items() if s in ("PARTIAL", "LOW_CONFIDENCE")))
        else:
            decision = "VERIFIED"
        not_found = [FIELD_LABELS[f] for f, s in statuses.items() if s == "NOT_FOUND"]
        if not_found and decision == "VERIFIED":
            issues.append("Not on this side of the card (not checked): " + ", ".join(not_found))
        score = float(np.mean([r["similarity"] for r in fields.values() if r["status"] != "NOT_FOUND"] or [0]))
        return {"decision": decision, "match_score": score, "expected_document_type": expected_doc_type,
                "detected_document_type": doc_type, "fields": fields, "issues": issues,
                "summary": {s: sum(1 for v in statuses.values() if v == s) for s in set(statuses.values())}}

    # ---------------- helpers ----------------
    @staticmethod
    def _read_bytes(image):
        """Raw bytes of a path / bytes input (None for a numpy image)."""
        if isinstance(image, np.ndarray):
            return None
        if isinstance(image, (bytes, bytearray)):
            return bytes(image)
        with open(str(image), "rb") as f:
            return f.read()

    @staticmethod
    def _load(image):
        if isinstance(image, np.ndarray):
            return image
        if isinstance(image, (bytes, bytearray)):
            img = cv2.imdecode(np.frombuffer(image, np.uint8), cv2.IMREAD_COLOR)
        else:
            img = cv2.imdecode(np.fromfile(str(image), np.uint8), cv2.IMREAD_COLOR)
        if img is None:
            raise ValueError("Could not decode the image")
        return img

    @staticmethod
    def annotate(img, report):
        """Draw boxes coloured by verification status (BGR image)."""
        out = img.copy()
        status_by_field = {f: r["status"] for f, r in report.get("verification", {}).get("fields", {}).items()}
        colors = {"MATCH": (60, 180, 75), "PARTIAL": (0, 165, 255), "LOW_CONFIDENCE": (0, 165, 255),
                  "MISMATCH": (40, 40, 220), "INVALID_INPUT": (40, 40, 220)}
        scale = max(0.4, min(out.shape[:2]) / 900)
        thick = max(1, int(round(2 * scale)))
        for d in report["detections"]:
            x1, y1, x2, y2 = map(int, d["bbox"])
            if d.get("rejected_reason"):
                color = (150, 150, 150)
            elif d["kind"] == "card":
                color = (200, 120, 0)
            elif d["kind"] == "graphic":
                color = (180, 80, 160)
            else:
                color = colors.get(status_by_field.get(d["field"]), (230, 160, 0))
            cv2.rectangle(out, (x1, y1), (x2, y2), color, thick)
            label = f"{d['class']} {d['confidence']:.2f}"
            (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5 * scale, 1)
            ty = max(th + 4, y1)
            cv2.rectangle(out, (x1, ty - th - 4), (x1 + tw + 4, ty), color, -1)
            cv2.putText(out, label, (x1 + 2, ty - 3), cv2.FONT_HERSHEY_SIMPLEX, 0.5 * scale, (255, 255, 255), 1,
                        cv2.LINE_AA)
        return out


# --------------------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------------------
def main(argv=None):
    p = argparse.ArgumentParser(description="Verify an Indian ID card image against form data.")
    p.add_argument("--image", required=True, help="card image (jpg/png/...) or PDF")
    p.add_argument("--pdf-password", help="password of an encrypted PDF (e-Aadhaar: e.g. ASHA1990)")
    p.add_argument("--page", type=int, help="PDF page to check (default: best of the first pages)")
    p.add_argument("--form", help="JSON string with the form values")
    p.add_argument("--form-file", help="JSON file with the form values")
    p.add_argument("--doc-type", choices=["aadhaar", "pan", "dl", "none"],
                   help="document type the user claims ('none' = some other / random card)")
    p.add_argument("--weights", default=BEST_MODEL_PATH)
    p.add_argument("--conf", type=float, default=0.35)
    p.add_argument("--cpu", action="store_true")
    p.add_argument("--no-locator", action="store_true", help="do not crop located cards (whole image only)")
    p.add_argument("--no-auto-orient", action="store_true", help="disable perspective/deskew/rotation fixes")
    p.add_argument("--rotate", type=int, default=0, choices=[0, 90, 180, 270],
                   help="rotate the image clockwise before processing")
    p.add_argument("--out", help="write the JSON report here (default: stdout)")
    p.add_argument("--annotated", help="write the annotated image here")
    a = p.parse_args(argv)

    form = None
    if a.form_file:
        with open(a.form_file, encoding="utf-8") as f:
            form = json.load(f)
    elif a.form:
        form = json.loads(a.form)

    v = IDCardVerifier(a.weights, conf=a.conf, gpu=False if a.cpu else None, use_locator=not a.no_locator)
    try:
        report, img_used = v.process(a.image, form, a.doc_type, auto_orient=not a.no_auto_orient,
                                     manual_rotation=a.rotate, pdf_password=a.pdf_password, pdf_page=a.page)
    except ValueError as exc:  # unreadable image, bad PDF, missing / wrong PDF password
        sys.exit(f"error: {exc}")
    text = json.dumps(report, indent=2, ensure_ascii=False)
    if a.out:
        with open(a.out, "w", encoding="utf-8") as f:
            f.write(text)
    else:
        sys.stdout.reconfigure(encoding="utf-8")
        print(text)
    if a.annotated:
        cv2.imwrite(a.annotated, IDCardVerifier.annotate(img_used, report))


if __name__ == "__main__":
    main()

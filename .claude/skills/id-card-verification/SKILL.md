---
name: id-card-verification
description: Work on verification.py, the ID card OCR + verification engine (YOLOv8 field detection, EasyOCR, field rules, orientation fixing, form matching, JSON report). Use when running, debugging, extending or testing verification of Aadhaar, PAN or driving licence images, adding a field or rule, or changing match/decision logic.
---

# ID card verification engine (`verification.py`)

`verification.py` takes an ID card image plus the values a user typed into a form, reads the card
and reports whether they match. `app.py` is only a UI on top of it (see the `id-card-app` skill).

## Environment

- Python: `C:\id_card\venv-gpu\python.exe` (Python 3.12, torch cu128, CUDA GPU). `venv-gpu` has no
  activate script, so call its executables directly.
- Packages added for this work: `easyocr`, `streamlit`. EasyOCR pulls in `opencv-python-headless`,
  which overwrites `cv2`; `opencv-python==4.13.0.92` was force-reinstalled afterwards so the notebooks
  keep the original cv2. If `cv2.__version__` is not 4.13 after installing something, run
  `venv-gpu\python.exe -m pip install --force-reinstall --no-deps opencv-python==4.13.0.92`.
- Model: `runs/detect/ID_Card_Detection/multi_class_final_small/weights/best.pt` (YOLOv8s,
  mAP50-95 0.763; better than the nano run at 0.745). 26 classes, see `Data/Unified_Dataset_2_3_v2/unified_data.yaml`.
- Do not modify the existing project files (notebooks, `Data/`, `runs/`, `requirements.txt`, README).
  Put experiments and scratch scripts outside the repo.

## Running

```powershell
# full verification, JSON to stdout
.\venv-gpu\python.exe verification.py --image card.jpg --doc-type pan --form-file form.json
# write report + annotated image
.\venv-gpu\python.exe verification.py --image card.jpg --doc-type aadhaar --form-file form.json --out result.json --annotated boxes.jpg
# detection + OCR only (no form), orientation fix off, manual rotation
.\venv-gpu\python.exe verification.py --image card.jpg --no-auto-orient --rotate 90
```

From Python:

```python
from verification import IDCardVerifier
v = IDCardVerifier()                      # loads YOLO + EasyOCR once (~10 s); reuse the object
report, img_used = v.process("card.jpg", {"name": "Man Singh", "aadhaar_number": "4286 1942 4629"},
                             expected_doc_type="aadhaar", auto_orient=True, manual_rotation=0)
boxes = IDCardVerifier.annotate(img_used, report)   # BGR image with coloured boxes
```

`process` accepts a path, raw bytes or a BGR numpy array. Bounding boxes in the report refer to
`img_used` (the orientation-corrected image), not to the original upload.

## Pipeline (`IDCardVerifier.process`)

1. `quality_checks`: resolution, sharpness (Laplacian variance measured at 1000 px width), brightness.
2. `normalize_orientation`, only when `auto_orient`:
   - `_deskew` straightens text lines using EasyOCR's CRAFT boxes (`text_angle`); tilts under 3° are ignored as noise.
   - Fast path: if the straightened image is clearly readable (card box, ≥4 boxes, a valid ID number at OCR conf ≥0.5), stop here.
   - Otherwise score 0/90/180/270 on the deskewed image and on a perspective-warped image (`_find_card_quad` + `_warp`) with `_orientation_score`. The score combines YOLO detections with quick OCR probes; a probe only counts as valid with ≤2 corrections and OCR conf ≥0.25, because upside-down text can be coerced into valid patterns.
   - Keep the upright image unless another orientation leads by ≥0.3 *and* has a valid probe. Otherwise mark `orientation.uncertain`.
3. `decide_doc_type`: the most confident card box (`aadhar_card` / `pan_card` / `dl_card`), else class votes. It needs at least 2 supporting field boxes, or the image is treated as no card (YOLO "sees" cards in noise).
4. Box rules (`_box_rules`): drop fields that don't belong to the card type, boxes outside the card, and oversized boxes. Ignore the card box when most fields fall outside it.
5. `ocr_field`: read each crop several ways (original, upscaled if <40 px or CLAHE, rotated for vertical crops, plus an allow-list pass). Each pass goes through `CLEANERS[field]`, then `RULES[field]`; the best-scoring candidate wins. The top 2 duplicate boxes per field are tried.
6. `_cross_checks`: DL age ≥16, DL issue year vs DOB, DL state code vs state, PAN 5th letter vs name initials (warning only).
7. `verify(form, extracted, doc_type, expected_doc_type, context)`: validate the user's input with the same rules, compare field by field, decide.

## Key tables (edit these to extend)

| Name | Purpose |
|---|---|
| `CLASS_TO_FIELD` | YOLO class → form field (`relation_with` and `father` both map to `father_name`) |
| `DOC_FIELDS` / `FORM_FIELDS` | fields allowed on each card / shown in the form |
| `ID_FIELD` | main ID field per document; it must MATCH for VERIFIED |
| `RULES` | `rule_*` validators that return a list of error strings; shared by user input and OCR |
| `CLEANERS` | `clean_*` functions: OCR lines → `{"value", "corrections", ...}` |
| `ALLOWLISTS` | character sets for the constrained OCR pass |
| `TO_DIGIT` / `TO_ALPHA` + `positional_fix` | letter↔digit repair by position (e.g. PAN pattern `AAAAA9999A`) |
| `OCR_CONFUSABLE` | letter pairs treated as equal when matching names (H/K, I/L, T/L, ...) |
| `NAME_LABEL_WORDS_FUZZY` / `NAME_STOPWORDS` | printed labels to strip from names (fuzzy only for words ≥5 letters) |

### Adding a field

1. Map the YOLO class in `CLASS_TO_FIELD` and add the field to `DOC_FIELDS` / `FORM_FIELDS` and `FIELD_LABELS`.
2. Write `rule_<field>` (return `[]` when valid) and `clean_<field>` (lines are dicts with `text`, `conf`, `cx`, `cy`, `h`, in reading order). Register both.
3. If needed, add a branch in `normalize_user_value` and `compare_field` (the default is exact match).

## Field rules

- Name / father: `[A-Za-z]+( [A-Za-z]+)*`, ≥2 letters, ≤100 chars, no letter repeated 4+ times.
- Aadhaar: 12 digits, cannot start with 0/1, Verhoeff checksum (`verhoeff_valid`). Masked `XXXX XXXX 1234` compares the last 4 digits only.
- VID: 16 digits. PAN: `[A-Z]{5}[0-9]{4}[A-Z]`, 4th char in `PAN_ENTITY_TYPES`.
- DL: `[A-Z]{2}\d{13}`, state code in `DL_STATE_CODES`, year 1950..today.
- Dates: real `DD/MM/YYYY`, not in the future, age ≤120. Year repair (`4993` → `1993`) only when it produces a plausible year.
- Address: ≥10 alphanumerics with a 6-digit PIN (first digit 1-9). Matched on PIN + share of words found.

## Decision logic (`verify`)

Per-field status: `MATCH`, `PARTIAL` (1-char ID difference, near name, swapped day/month), `MISMATCH`,
`LOW_CONFIDENCE` (a mismatch on unclear OCR: conf <0.3, or <0.4 for ID numbers, invalid value, or ≥3 corrections),
`NOT_FOUND`, `INVALID_INPUT`.

Overall decision, in order:
1. `INVALID_INPUT` when any form value breaks a rule.
2. `NEEDS_REVIEW` when no card was found.
3. A card-type mismatch is `REJECTED` only if the card box was confident (≥0.6) and the photo is fine; otherwise `NEEDS_REVIEW`.
4. A mismatch is `REJECTED`, but only on a good photo. On a bad photo (orientation uncertain, or ≥50% of fields unreadable) it is `NEEDS_REVIEW` with a retake message. **Never reject because of a bad photo.**
5. `NEEDS_REVIEW` when the ID field isn't a MATCH or any field is partial.
6. Otherwise `VERIFIED`. Fields not on this side of the card (e.g. address on the Aadhaar front) are listed, not penalised.

## Report JSON (top-level keys)

`image`, `model`, `orientation`, `document`, `detections` (each with `class`, `confidence`, `bbox` xyxy,
`kind`, `used`, `rejected_reason`, `ocr` with all passes), `extracted_fields`, `warnings`,
`verification` (`decision`, `match_score`, `fields`, `issues`, `summary`), `processing_time_sec`.

## Testing a change

There is no test suite in the repo. Write throwaway scripts outside it and check:

1. **Batch:** run `process()` on every image in `Data/Unified_Dataset_2_3_v2/test/images` (82 images) and count valid values per field. Baseline: Aadhaar 46/46, PAN 28/30, names 60/61, DOB 53/58. Diff extracted values against the previous run to catch regressions.
2. **Scenarios:** use known cards, e.g. `Detection_01173574530010_aadharFront*` (Man Singh, 4286 1942 4629, 02/10/1994, Male), `Detection_KYC_NEW-2F6201399311*` (Suhagini Marandi / Jhaban Marandi, 01/01/1996, GRLPM6322K), `DL_0_DL12_0404_1_*` (Prateek Bisht / Rajesh Bisht, 11-07-1989, MH02 20120037319, O+, LMV MCWG). Correct form → VERIFIED; wrong ID → REJECTED; rule-breaking input → INVALID_INPUT; one-letter name typo or 1-char ID difference → NEEDS_REVIEW.
3. **Orientation:** the same cards rotated 90/180/270, tilted ±10/25/40/60°, and perspective-warped should all be VERIFIED.
4. **Junk:** blank, noise and non-card images must give NEEDS_REVIEW, never REJECTED.

Run scripts with `PYTHONIOENCODING=utf-8` so card text prints on Windows. Speed is about 0.8–1.4 s per image on the GPU (orientation search is most of it).

## Known limits

- Images under ~300 px (e.g. `DL_dl103`, 241×209) are unreadable; they get a low-resolution warning.
- The vertical issue date on older Aadhaar cards is usually unreadable.
- EasyOCR is English-only here; Hindi text is ignored or appears as junk that the cleaners strip.
- The model was trained without rotation augmentation (`degrees=0` in the notebook tuning), which is why the orientation step exists.

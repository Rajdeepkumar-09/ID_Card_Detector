---
name: id-card-verification
description: Work on verification.py, the ID card OCR + verification engine (YOLOv8 field detection, EasyOCR, field rules, orientation fixing, evidence-based document type incl. None / other card, PDF input, form matching, JSON report). Use when running, debugging, extending or testing verification of Aadhaar, PAN or driving licence images or PDFs, adding a field, rule or keyword, or changing document-type, match or decision logic.
---

# ID card verification engine (`verification.py`)

`verification.py` takes an ID card image plus the values a user typed into a form, reads the card
and reports whether they match. `app.py` is only a UI on top of it (see the `id-card-app` skill).

## Environment

- Python: `C:\id_card\venv-gpu\python.exe` (Python 3.12, torch cu128, CUDA GPU). `venv-gpu` has no
  activate script, so call its executables directly.
- Packages added for this work: `easyocr`, `streamlit`, `pypdfium2==4.30.0` (PDF input; chosen over
  AGPL PyMuPDF; not in `requirements.txt`, which must not be edited — tell the user to add it). EasyOCR pulls in `opencv-python-headless`,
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
# random / other card: no form, decision NOT_ID_CARD or NEEDS_REVIEW
.\venv-gpu\python.exe verification.py --image card.jpg --doc-type none
# PDF (e-Aadhaar is encrypted: first 4 letters of name in CAPS + birth year), optional page
.\venv-gpu\python.exe verification.py --image eaadhaar.pdf --pdf-password ASHA1990 --doc-type aadhaar --form-file form.json --page 1
```

From Python:

```python
from verification import IDCardVerifier
v = IDCardVerifier()                      # loads YOLO + EasyOCR once (~10 s); reuse the object
report, img_used = v.process("card.jpg", {"name": "Man Singh", "aadhaar_number": "4286 1942 4629"},
                             expected_doc_type="aadhaar", auto_orient=True, manual_rotation=0)
boxes = IDCardVerifier.annotate(img_used, report)   # BGR image with coloured boxes
```

`process` accepts a path, raw bytes (image **or PDF**) or a BGR numpy array, plus
`pdf_password=` and `pdf_page=` (1-based). Bounding boxes in the report refer to `img_used` (the
orientation-corrected image, or the rendered PDF page), not to the original upload. Bad files raise
`ValueError`; a missing/wrong PDF password raises `PdfPasswordError` (a `ValueError` subclass).
`report["source"]` says `{"type": "image"}` or gives the PDF details (pages checked, page used,
`page_kind` scanned/vector, text layer, per-page results).

## PDF input (`process` → `load_pdf_pages` → `_process_image` per page)

- `is_pdf(bytes)` checks the `%PDF-` header; images go straight to `_process_image`.
- `load_pdf_pages` (pypdfium2) renders up to `MAX_PDF_PAGES` (5). A **scanned** page (one picture
  covering ≥25% of the page) is rendered at the picture's own resolution (capped at
  `PDF_MAX_LONG_SIDE` 4000 px): upscaling a photo only blurs digits and broke DOB reads. A **vector**
  page (real e-Aadhaar) is rendered at `PDF_RENDER_LONG_SIDE` 2000 px. White margins are trimmed
  (`trim_white_margins`). The page text layer (`get_text_bounded`) is passed on as `text_lines`.
- Each page runs `_process_image`; stop early on VERIFIED. `_page_rank` picks the page: claimed type
  first (except when "none" is claimed — then an ID page must win so the user is told), then any ID
  type, then evidence points, then decision.

## Pipeline (`IDCardVerifier._process_image`, one image or rendered PDF page)

1. `quality_checks`: resolution, sharpness (Laplacian variance measured at 1000 px width), brightness.
2. `normalize_orientation`, only when `auto_orient`:
   - `_deskew` straightens text lines using EasyOCR's CRAFT boxes (`text_angle`); tilts under 3° are ignored as noise.
   - Fast path: if the straightened image is clearly readable (card box, ≥4 boxes, a valid ID number at OCR conf ≥0.5), stop here.
   - Otherwise score 0/90/180/270 on the deskewed image and on a perspective-warped image (`_find_card_quad` + `_warp`) with `_orientation_score`. The score combines YOLO detections with quick OCR probes; a probe only counts as valid with ≤2 corrections and OCR conf ≥0.25, because upside-down text can be coerced into valid patterns.
   - Keep the upright image unless another orientation leads by ≥0.3 *and* has a valid probe. Otherwise mark `orientation.uncertain`.
3. **Read every field box first**: top 2 boxes per YOLO class (conf ≥ `MIN_FIELD_CONF` 0.4, not oversized)
   through `ocr_field` → `class_reads`. Reads are cached (`read(cls, bbox)`) and reused in step 6.
4. `decide_doc_type(dets, class_reads, img, force_page, text_lines)`, see **Document type** below.
   Returns `None` for "None / other card".
5. Box rules (`_box_rules`): drop fields that don't belong to the decided type, boxes outside the card, and oversized boxes. The card box is only a geometric frame, and only when its class agrees with the decided type; it is ignored when most fields fall outside it.
6. `ocr_field`: read each crop several ways (original, upscaled if <40 px or CLAHE, rotated for vertical crops, plus an allow-list pass). Each pass goes through `CLEANERS[field]`, then `RULES[field]`; the best-scoring candidate wins. The top 2 duplicate boxes per field are tried.
7. ID number printed several times (e-Aadhaar letter): if the user's ID differs from the box value, run `page_text` (if not run yet). Exactly one valid ID on the page fills a missing/invalid extracted ID (`source: "page text"`), and `verify` marks the ID MATCH when that single page number equals the user's.
8. `_cross_checks`: DL age ≥16, DL issue year vs DOB, DL state code vs state, PAN 5th letter vs name initials (warning only).
9. `verify(form, extracted, doc_type, expected_doc_type, context)`: validate the user's input with the same rules, compare field by field, decide.

## Document type (`decide_doc_type`): never from the card-box class alone

The card-box class is often wrong (an e-Aadhaar letter came out as `dl_card` 0.87), and on unfamiliar
layouts the field classes are wrong too (enrolment no. boxed as `dl_no`, "Authority" as `state`). So a
detected field only counts when its OCR passes its rule. Points per type:

| Evidence | Points |
|---|---|
| ID number passing its rule (from its box, or exactly one on the page after page OCR) | `ID_POINTS` +3, strong |
| keyword from `DOC_KEYWORDS` in page / box text | `KEYWORD_POINTS` +2, strong |
| each other field whose OCR passes its rule with OCR conf ≥ `MIN_FIELD_OCR_CONF` 0.3 | +1 |
| card-box class agrees (conf ≥0.5) | `CARD_BOX_POINTS` +1, support only |
| field whose OCR fails its rule | 0 (listed in `failed_fields`) |

A type qualifies with ≥ `MIN_DOC_POINTS` (4) points **and** a strong item; highest points wins. If
`OTHER_DOC_KEYWORDS` (voter ID, passport, ration card) are printed, only types with a valid ID number
stay. Nothing qualifies → `None`. Types with strong evidence that did not qualify go to `verify` as
`suspected`.

- **Fast path:** whole-page OCR is skipped when exactly one type qualifies with an ID number from its own
  box. Otherwise (and always when `expected_doc_type="none"`) `page_text` runs EasyOCR on the whole image
  (grayscale, ≤ `PAGE_OCR_MAX_SIDE` 1600 px, `batch_size=32`: a dense letter takes ~2 s instead of ~7 s),
  plus the box raw texts and the PDF text layer.
- `keyword_in`: matches on A-Z-only text. Keywords ≥9 letters allow `len//6` letter substitutions
  ("INCQMETALDEPARTMEMT" → INCOMETAXDEPARTMENT); short ones must be exact. Don't add short generic words
  ("VID" would match "DAVID").
- `find_page_ids`: Aadhaar 12 digits with no digit touching the match (so a 16-digit VID or credit-card
  number is not taken), PAN, DL; each must pass its rule.
- Report: `document.evidence[type]` has `points`, `id_number` (`value`, `source`), `keywords`,
  `valid_fields`, `failed_fields`, `card_box`, `strong`, `qualifies`; `document.page_text` has `ran`,
  `seconds`, `keywords`, `other_documents`, `ids`, `pdf_text_lines`; plus `document.card_box_classes`.

## Key tables (edit these to extend)

| Name | Purpose |
|---|---|
| `CLASS_TO_FIELD` | YOLO class → form field (`relation_with` and `father` both map to `father_name`) |
| `DOC_FIELDS` / `FORM_FIELDS` | fields allowed on each card / shown in the form |
| `ID_FIELD` | main ID field per document; it must MATCH for VERIFIED |
| `DOC_LABELS` / `FORM_FIELDS["none"]` | include `"none"` = "None / other card" (empty form) |
| `DOC_KEYWORDS` / `OTHER_DOC_KEYWORDS` | printed words per document type / other documents (A-Z only, no spaces) |
| `MIN_DOC_POINTS`, `ID_POINTS`, `KEYWORD_POINTS`, `CARD_BOX_POINTS`, `MIN_FIELD_OCR_CONF` | document-type scoring |
| `MAX_PDF_PAGES`, `PDF_RENDER_LONG_SIDE`, `PDF_MAX_LONG_SIDE`, `PAGE_OCR_MAX_SIDE` | PDF and page-OCR sizes |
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
2. User chose **none**: `NOT_ID_CARD` when no type qualified and nothing is `suspected`;
   `NEEDS_REVIEW` ("looks like a … but could not be confirmed") when something is suspected;
   `NEEDS_REVIEW` ("You selected None … but the image is an Aadhaar card") when a type qualified.
3. `NEEDS_REVIEW` when no card was found (user chose a real type).
4. A card-type mismatch is `REJECTED` when the detected type's ID number was verified
   (`doc_id_verified`, conf ≥0.6) and the orientation is certain. Missing fields don't block it: the
   claimed type's fields are naturally absent on another card. Otherwise `NEEDS_REVIEW`.
5. A mismatch is `REJECTED`, but only on a good photo. On a bad photo (orientation uncertain, or ≥50% of fields unreadable) it is `NEEDS_REVIEW` with a retake message. **Never reject because of a bad photo.**
6. `NEEDS_REVIEW` when the ID field isn't a MATCH or any field is partial.
7. Otherwise `VERIFIED`. Fields not on this side of the card (e.g. address on the Aadhaar front) are listed, not penalised.

## Report JSON (top-level keys)

`image`, `model`, `orientation`, `document` (type, label, confidence, `evidence`, `page_text`,
`card_box_classes`), `source` (image, or PDF details), `detections` (each with `class`, `confidence`, `bbox` xyxy,
`kind`, `used`, `rejected_reason`, `ocr` with all passes), `extracted_fields` (each with `source`: box or
page text), `warnings`,
`verification` (`decision`, `match_score`, `fields`, `issues`, `summary`), `processing_time_sec`.

## Testing a change

There is no test suite in the repo. Write throwaway scripts outside it and check:

1. **Batch:** run `process()` on every image in `Data/Unified_Dataset_2_3_v2/test/images` (82 images) and count valid values per field. Baseline: Aadhaar 46/46, PAN 28/30, names 60/61, DOB 53/58. Diff extracted values against the previous run to catch regressions. Document-type baseline (evidence rule): Aadhaar 46/46, PAN 28/30, DL 4/6; the 4 that come out as None are `DL_dl103` (tiny), `DL_dl96` (keyword only), `KUMOD1993` and `Sample_Image-29` (blurry PAN). Mean ~2 s/image.
2. **Scenarios:** use known cards, e.g. `Detection_01173574530010_aadharFront*` (Man Singh, 4286 1942 4629, 02/10/1994, Male), `Detection_KYC_NEW-2F6201399311*` (Suhagini Marandi / Jhaban Marandi, 01/01/1996, GRLPM6322K), `DL_0_DL12_0404_1_*` (Prateek Bisht / Rajesh Bisht, 11-07-1989, MH02 20120037319, O+, LMV MCWG). Correct form → VERIFIED; wrong ID → REJECTED; rule-breaking input → INVALID_INPUT; one-letter name typo or 1-char ID difference → NEEDS_REVIEW.
3. **Orientation:** the same cards rotated 90/180/270, tilted ±10/25/40/60°, and perspective-warped should all be VERIFIED.
4. **Junk:** blank, noise and non-card images must give NEEDS_REVIEW (or `NOT_ID_CARD` with doc type `none`), never REJECTED.
5. **e-Aadhaar letters** (A4 print-outs with the cut-out cards; the user's examples sit untracked in the repo root and contain real personal data, never commit them): must be Aadhaar, not DL; correct form → VERIFIED; choosing PAN → REJECTED.
6. **Random cards:** draw cards with `cv2.putText` (student ID with name / DOB / address, an "ELECTION COMMISSION" voter look-alike, a credit card with a 16-digit number) → `NOT_ID_CARD`.
7. **PDF:** build test PDFs outside the repo (`pip install --target <scratch>/pylib reportlab pypdf`): scanned single page, image + text layer, encrypted (pypdf default RC4; AES needs `cryptography`), multi-page (random / blank / PAN), broken file, page out of range. A scanned PDF must give the same result as the JPG.

Run scripts with `PYTHONIOENCODING=utf-8` so card text prints on Windows. Speed is about 0.8–1.4 s per image on the GPU (orientation search is most of it).

## Card locator (phase 5, `_process_image` → `_process_view`)

- `LOCATOR_MODEL_PATH` = `runs/detect/Card_Locator/locator_v8n-2/weights/best.pt` (YOLOv8n, classes
  `LOCATOR_CLASSES`: aadhaar_front, aadhaar_back, pan_card, dl_card, other_card). Missing file or
  `use_locator=False` / CLI `--no-locator` → pipeline exactly as before.
- `_process_image` always reads the whole image first (`_process_view`, the old pipeline). Then
  `locate_cards` (conf ≥ `LOCATOR_CONF` 0.5, ≤ `LOCATOR_MAX_BOXES` 4). Skipped when no card is found or a
  card covers > `LOCATOR_SKIP_AREA` 80% (tight card photo: 56 of the 82 test images).
- Each card: `_crop_card` pads 5%, crops from full resolution (digital PDF: `render_pdf_region`
  re-renders it ~`PDF_CROP_WIDTH` 1200 px; `load_pdf_pages` keeps `trim_offset` + `scale` for this),
  upscales to `CROP_MIN_WIDTH` 800. Crops narrower than `CROP_LOW_RES_WIDTH` 600 mark their fields
  `low_res`: in `verify` a MISMATCH from such a field becomes LOW_CONFIDENCE.
- `_merge_members`: one candidate = whole image + all located cards (only split per card when two
  different credible ID numbers are seen = two people). Per field: valid beats invalid, then the whole
  image wins, then OCR confidence, so crops only fill fields the whole image missed. Fields not in
  `DOC_FIELDS[type]` are dropped. A crop may change the document type only with a credible ID number
  (valid, ≤2 corrections, conf ≥0.4). Never pick "the view that verifies".
- When a crop field is used, `_report_from_crops` maps field boxes back onto the upload (only for crop
  views that were not rotated/warped) and adds the locator boxes. `report["locator"]` has `enabled`,
  `used`, `boxes`, `skipped`, `views`, `candidates`, `chosen`.
- Baseline with locator: 82-image batch identical to locator off (doc types and every valid field);
  ~+0.3 s/image. Letters: letter 1 VERIFIED (number, DOB, gender), letter 2 VERIFIED with name.

## Known limits

- Images under ~300 px (e.g. `DL_dl103`, 241×209) are unreadable; they get a low-resolution warning.
- The vertical issue date on older Aadhaar cards is usually unreadable.
- EasyOCR is English-only here; Hindi text is ignored or appears as junk that the cleaners strip.
- Whole-page OCR makes unclear cases slower (dense A4 letter: ~2–5 s extra).
- On e-Aadhaar letters the model rarely boxes name / DOB / gender, and the cut-out card text is ~10 px, so those reads are fragile (a scanned PDF may give NEEDS_REVIEW where the JPG gave VERIFIED). A real vector e-Aadhaar PDF renders sharp; its text layer is used only for type and ID so far, not for name / DOB.
- A Verhoeff-valid 12-digit number (10% of random numbers) boxed as `aadhaar number` earns +3; it still needs a 4th point to qualify.
- The model was trained without rotation augmentation (`degrees=0` in the notebook tuning), which is why the orientation step exists.

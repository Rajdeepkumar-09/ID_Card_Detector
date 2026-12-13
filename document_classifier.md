# Document classifier and verification engine explained

This document explains how the project decides whether an upload is an **Aadhaar card**, a
**PAN card**, a **driving licence (DL)** or **None / other card**, and how `verification.py`
checks the card against what the user typed in the form. File and line references
(`verification.py:1234`) point at the code as of 2026-12-13; line numbers shift when the file is
edited, so search for the function name if a reference is off.

All names and numbers in the examples are made up.

**Contents**

- Part 1: How the document type is decided (models, evidence points, each document type, worked examples)
- Part 2: `verification.py` explained, section by section (flow, orientation, OCR, field rules,
  decisions, card locator, report, app, running, requirements, testing)
- Part 3: Other things worth knowing

# Part 1: How the document type is decided

## 1. The big idea in one minute

When someone uploads a picture, the engine has to answer one question before it can check anything
else: **is this an Aadhaar card, a PAN card, a driving licence (DL), or something else (None / other card)?**

The answer is not "whatever the YOLO model says". The code adds up **points of evidence that checks out**
and only names a type when the points are high enough and at least one piece of evidence is "strong"
(a valid ID number or a printed keyword). If nothing qualifies, the image is **None / other card**.

All the line numbers below are for `verification.py` (written as `verification.py:1234`).

Short version of the flow:

1. Detect boxes with the field detector (YOLO).
2. Read the text inside every field box with EasyOCR (`class_reads`).
3. Give each document type points for every box whose text passes that field's rule.
4. If the answer is not obvious, read the whole page with EasyOCR to look for keywords and ID numbers.
5. Pick the type with enough points, or `None`.
6. Optionally let the card locator crop cards out of a cluttered image and read them again.

---

## 2. Why the YOLO card-box class is NOT trusted

The field detector has three "whole card" classes (`aadhar_card`, `pan_card`, `dl_card`), mapped in
`CARD_CLASSES` (`verification.py:73`). It is tempting to say "the box says `dl_card`, so it is a DL".
That broke in real use:

- An **e-Aadhaar letter** (an A4 print-out with the two cut-out Aadhaar cards) was boxed as `dl_card`
  with confidence 0.87. The letter looks nothing like the tight card photos the model was trained on.
- On unfamiliar layouts even the **field classes** are wrong: an enrolment number was boxed as `dl_no`,
  and the word "Authority" was boxed as `state`.

So the comment block at `verification.py:124-136` sets the rule: *a detected field only counts when its
OCR text passes that field's own rule*. A box is a guess about where something is. The text inside the box
is the proof.

What the card-box class still does:

| Use | Where |
|---|---|
| +1 support point when the class agrees and confidence >= 0.5 (never enough alone) | `verification.py:1445-1448` |
| Geometric frame for the box checks, only if its class equals the decided type | `verification.py:1477-1479` |
| A warning when the box class and the evidence disagree ("using the evidence") | `verification.py:1926-1934` |

---

## 3. The models

Three things work together. Only the first two are neural networks that find boxes; the third reads text.

| Model | File | Job |
|---|---|---|
| Field detector (YOLOv8s) | `runs/detect/ID_Card_Detection/multi_class_final_small/weights/best.pt` (`BEST_MODEL_PATH`, `verification.py:50`) | Finds fields and card boxes on one image. 26 classes. |
| Card locator (YOLOv8n) | `runs/detect/Card_Locator/locator_v8n-2/weights/best.pt` (`LOCATOR_MODEL_PATH`, `verification.py:58`) | Finds whole cards on a cluttered image (e.g. the two cards on an e-Aadhaar letter). 5 classes. |
| EasyOCR (`self.reader`) | English only, created in `IDCardVerifier.__init__` (`verification.py:1147`) | Reads the text in each box, and the whole page when needed. |

The detector and locator are loaded in `IDCardVerifier.__init__` (`verification.py:1135-1150`). If the locator
weights file is missing, the locator is simply switched off and everything works as before.

### The 26 field-detector classes

From `Data/Unified_Dataset_2_3_v2/unified_data.yaml`:

| Group | Classes |
|---|---|
| Whole-card boxes | `aadhar_card`, `pan_card`, `dl_card` |
| Aadhaar-ish | `aadhaar number`, `vid`, `yob`, `issue date`, `uiai icon`, `uiai symbol`, `goi symbol` |
| PAN-ish | `pan number`, `pancard`, `father` |
| DL-ish | `dl_no`, `rto`, `state`, `blood_group`, `vehicle_type`, `relation_with` |
| Shared | `name`, `dob`, `gender`, `address` |
| Pictures (boxed, never read) | `photo`, `emblem`, `logo` |

`GRAPHIC_CLASSES` (`verification.py:76`) lists the classes that are only drawn, not read.
`CLASS_TO_FIELD` (`verification.py:78-95`) maps each text class to a form field. `CLASS_VOTES`
(`verification.py:98`) is an older table of class "hints"; the evidence rule does not depend on it.

### The 5 card-locator classes

`LOCATOR_CLASSES` (`verification.py:61`): `aadhaar_front`, `aadhaar_back`, `pan_card`, `dl_card`, `other_card`.
The design notes (local `fix_letter.md`, not in git) say the locator class is "not the document type". In the current code it
is not scored at all: its boxes are only used to crop cards (see section 11).

---

## 4. `decide_doc_type` step by step

The method is `IDCardVerifier.decide_doc_type` (`verification.py:1420`). It is called from `_process_view`
(`verification.py:1923`), which is the function that reads one image.

### Step 1: read every field box first (`class_reads`)

Before any decision, `_process_view` OCRs the text boxes (`verification.py:1904-1920`):

- For each YOLO class that maps to a field, take the **top 2 boxes** with YOLO confidence >=
  `MIN_FIELD_CONF` (0.4, `verification.py:138`) that pass the basic box checks.
- Run each through `ocr_field` (several OCR passes, a cleaner, and the field's rule).
- Keep the better read of the two. Result: `class_reads = {yolo_class: best_read}`.
- Reads are cached, so the later step that fills `extracted_fields` does not OCR the same box again.

Each read carries `value`, `valid` (did the rule accept it?), `ocr_confidence` and `raw_text`.

### Step 2: the points table

The constants (`verification.py:137-140`):

| Constant | Value | Meaning |
|---|---|---|
| `MIN_DOC_POINTS` | 4 | Points needed for a type to qualify |
| `MIN_FIELD_CONF` | 0.4 | YOLO confidence needed before a box is read at all |
| `MIN_FIELD_OCR_CONF` | 0.3 | OCR confidence a non-ID field needs to earn its point |
| `ID_POINTS` | 3 | A valid ID number (strong) |
| `KEYWORD_POINTS` | 2 | A printed keyword of that document (strong) |
| `CARD_BOX_POINTS` | 1 | The YOLO card-box class agrees (support only) |

Every other valid field is worth +1. Summary:

| Evidence | Points | Strong? |
|---|---|---|
| ID number that passes its rule | +3 | yes |
| At least one keyword from `DOC_KEYWORDS` | +2 (once, however many keywords) | yes |
| Each other field whose OCR passes its rule with OCR conf >= 0.3 | +1 each | no |
| Card-box class agrees (YOLO conf >= 0.5) | +1 | no |
| A field whose OCR fails its rule | 0 (listed in `failed_fields`) | no |

How the loop works (`verification.py:1430-1443`): for every read, for every type `t`, if the field is allowed on
that type (`DOC_FIELDS`, `verification.py:107`) then

- if it is the type's ID field (`ID_FIELD`, `verification.py:122`) and valid: store it as `id_number`;
- else if valid and OCR conf >= 0.3: add the class to `valid_fields` (+1);
- otherwise: add it to `failed_fields` (0 points).

Notice that **shared fields count for every type** that allows them. A valid `name` or `dob` gives +1 to
Aadhaar, PAN and DL alike. That is harmless, because a type can never qualify on those points alone.

`score()` (`verification.py:1450-1456`) turns this into numbers:

```python
ev["strong"]    = bool(ev["id_number"] or ev["keywords"])
ev["points"]    = ID_POINTS*(id) + KEYWORD_POINTS*(keywords) + len(valid_fields) + CARD_BOX_POINTS*(card box)
ev["qualifies"] = ev["strong"] and ev["points"] >= MIN_DOC_POINTS
```

### Step 3: "strong" evidence and the qualifies rule

A type **qualifies** only if it has **both**:

1. at least one strong item (a valid ID number or a keyword), **and**
2. at least 4 points in total.

Why both? Four points from "name, DOB, address, card box" would describe almost any card (a student ID
has all of those). Requiring a strong item means something specific to that document was verified.
And one strong item alone is not enough either: a valid ID number is 3 points, so it still needs at
least one more valid field or the card-box point. A keyword alone (2 points) needs two more.

### Step 4: the fast path, or whole-page OCR

Reading the whole page with EasyOCR is slow (a dense A4 letter takes a few seconds), so it only runs when needed
(`verification.py:1458-1468`):

- **Fast path (no page OCR):** exactly one type qualifies *and* its ID number came from its own box.
- **Otherwise** `page_text` runs. It always runs when the user chose "None" (`force_page=True`, set at
  `verification.py:1924`), so a "None" claim is never answered from field boxes alone.

`page_text` (`verification.py:1398-1418`) does this:

1. Converts the image to grayscale, shrinks it so the longer side is at most `PAGE_OCR_MAX_SIDE` = 1600
   (`verification.py:154`), and reads it with `batch_size=32` (faster).
2. Adds the **PDF text layer** lines, if the input was a digital PDF (`text_lines`, confidence 1.0).
3. Strips everything except A-Z from all that text, plus the raw text of the field boxes.
4. Looks for `DOC_KEYWORDS` and `OTHER_DOC_KEYWORDS` using `keyword_in`.
5. Calls `find_page_ids` to list every valid Aadhaar / PAN / DL number anywhere on the page.

Back in `decide_doc_type` (`verification.py:1463-1467`): each type gets its keywords from the page, and if its
box gave no valid ID but the page has **exactly one** valid ID of that type, that becomes the type's `id_number`
with source `"page text"`. (Two different valid numbers on the page: ambiguous, so none is taken.) Then `score()` runs again.

### The keyword tables

`DOC_KEYWORDS` (`verification.py:143-147`), written as A-Z only without spaces:

| Type | Keywords |
|---|---|
| Aadhaar | `AADHAAR`, `AADHAR`, `UNIQUEIDENTIFICATION`, `UIDAI`, `ENROLMENTNO`, `ENROLLMENTNO` |
| PAN | `INCOMETAXDEPARTMENT`, `INCOMETAX`, `PERMANENTACCOUNTNUMBER`, `PERMANENTACCOUNT` |
| DL | `DRIVINGLICENCE`, `DRIVINGLICENSE`, `TRANSPORTDEPARTMENT`, `UNIONOFINDIADRIVING`, `MCWG` |

### `keyword_in`: fuzzy keyword matching

`keyword_in(kw, letters)` (`verification.py:402-418`) handles OCR mistakes:

- If the keyword appears exactly, it matches.
- Keywords shorter than 9 letters must match **exactly** (so a short word like "VID" is never used: it would
  match inside "DAVID").
- Keywords of 9+ letters may have `len // 6` wrong letters, e.g. `INCQMETALDEPARTMEMT` still matches
  `INCOMETAXDEPARTMENT`. A cheap pre-check (the first or last two letters must be right) keeps it fast.

### `find_page_ids`: valid numbers anywhere on the page

`find_page_ids` (`verification.py:530-557`) searches the page text with regular expressions, then keeps only
numbers that pass the field rule (`rule_aadhaar`, `rule_pan`, `rule_dl`):

- Aadhaar: `4 digits, 4 digits, 4 digits` with optional spaces and **no extra digit touching it**, so a
  16-digit VID or a 16-digit credit-card number is not mistaken for an Aadhaar number.
- PAN: 5 letters, 4 digits, 1 letter, with no letter or digit next to it.
- DL: 2 letters, 2 digits, 4 digits, 7 digits (spaces or hyphens allowed between groups).

### Step 5: other documents (voter ID, passport)

`OTHER_DOC_KEYWORDS` (`verification.py:149-153`):

| Document | Keywords |
|---|---|
| Voter ID | `ELECTIONCOMMISSION`, `ELECTORPHOTO`, `ELECTORSPHOTO` |
| Passport | `PASSPORT`, `REPUBLICOFINDIA` |
| Ration card | `RATIONCARD` |

If any of these is printed, the code keeps only types that have a **valid ID number**
(`verification.py:1469-1471`). So a voter ID that happens to say "Government of India" cannot become a DL on a
keyword alone, but a real Aadhaar letter that mentions "Election Commission" still passes because it has a valid number.

### Step 6: choose the winner

`verification.py:1472-1479`:

- Nothing qualifies: return `None` (this is "None / other card"). The report still keeps the evidence.
- Otherwise sort by **most points first**, and on a tie prefer the type that has an ID number.
- `confidence = min(0.99, points / 6)`.
- If more than one type qualified, a warning lists them (`verification.py:1950-1954`).

### What happens to "almost" types: `suspected`

A type with a strong item that did **not** qualify (for example "DRIVING LICENCE" printed but no number) is
put in `context["suspected"]` (`verification.py:2056`). It does not change the type (still `None`), but it
changes the decision when the user chose None: `NEEDS_REVIEW` ("looks like a ... but could not be confirmed")
instead of `NOT_ID_CARD` (`verification.py:2181-2194`).

### The PDF text layer

For a PDF, `load_pdf_pages` (`verification.py:470-527`) renders each page to an image and also reads the page's
own text layer with pypdfium2 (`get_text_bounded`, `verification.py:510-518`). A real downloaded e-Aadhaar is a
"vector" PDF, so its text layer is exact. Those lines are passed as `text_lines` into `page_text`
(`verification.py:1410`) and count with confidence 1.0, next to the OCR text. They are used for keywords and ID
numbers only, not for name or DOB. Each page is analysed separately and `_page_rank` (`verification.py:1650`)
picks the best page (claimed type first, then any ID type, then points, then decision).

---

## 5. Aadhaar

### What makes a number a valid Aadhaar number

`rule_aadhaar` (`verification.py:580-593`) checks:

| Check | Why |
|---|---|
| Digits only | |
| Exactly 12 digits | the card has 12 |
| Does not start with 0 or 1 | Aadhaar numbers never do |
| Not all the same digit | |
| Passes the **Verhoeff checksum** | the 12th digit is a check digit |

### Verhoeff in plain words

The last digit of an Aadhaar number is not random. It is computed from the other 11 digits with the
Verhoeff algorithm, so a single wrong digit, or two neighbouring digits swapped, makes the check fail.
Think of it like a spelling check for numbers.

How `verhoeff_valid` (`verification.py:264-269`) works: it goes through the digits from right to left. For each
digit it (1) looks the digit up in a permutation table (`_VERHOEFF_P`, which depends on the digit's position),
and (2) combines the result with a running value `c` using a second table (`_VERHOEFF_D`, based on the
dihedral group D5, which is just a fixed "multiplication table" for 10 values). At the end, `c == 0` means valid.
You do not need the maths: the tables are copied from the standard algorithm.

A random 12-digit number passes about 1 time in 10. That is why a valid Aadhaar number is "strong" evidence
but still needs a fourth point (see section 12).

### Front and back

- **Front** (photo side): name, date of birth (or only year of birth `yob`), gender, the 12-digit number.
- **Back** (address side): address, the 12-digit number again, often a VID.
- The type decision does **not** try to tell front from back. Both sides print the number, so both can qualify.
  Fields that are simply not on the side shown are listed as "not on this side of the card" and are not penalised
  (`verification.py:2230`).
- `DOC_FIELDS["aadhaar"]` (`verification.py:108`): name, aadhaar_number, dob, yob, gender, address, vid, issue_date.

### VID

A Virtual ID is **16 digits** (`rule_vid`, `verification.py:596-601`). It earns a +1 point like any other valid field, but it is
not the main ID. The cleaner `clean_aadhaar` strips a trailing `VID ...` text (`verification.py:829`), and `find_page_ids`
refuses to read 12 digits out of a longer digit run, so a VID cannot be confused with the Aadhaar number.

### Masked numbers

Some cards print `XXXX XXXX 1234`. `clean_aadhaar` (`verification.py:828-854`) reads those as a masked number
(only the last 4 digits are kept and compared later).

### e-Aadhaar letter

A downloaded or printed e-Aadhaar is an A4 page with two cut-out cards, a lot of small text and the number printed
several times. The field detector often gets confused here. The evidence rule copes because:

- the page text contains keywords such as `AADHAAR`, `UIDAI`, `ENROLMENTNO` (+2, strong);
- exactly one valid 12-digit number on the page becomes the `id_number` (+3, strong, source `page text`);
- a `dl_card` box (the old mistake) only gives the DL type +1 and no strong evidence, so DL cannot qualify.

The card locator (section 11) then crops the two cards for a clearer read of name, DOB and gender.

---

## 6. PAN

### Pattern

`rule_pan` (`verification.py:604-609`): exactly 10 characters, `AAAAA9999A` (5 letters, 4 digits, 1 letter), for
example `ABCPE1234F`. The **4th character** must be a valid holder type.

`PAN_ENTITY_TYPES` (`verification.py:209-213`):

| 4th letter | Holder |
|---|---|
| P | Individual |
| C | Company |
| H | Hindu Undivided Family |
| F | Firm |
| A | Association of Persons |
| T | Trust |
| B | Body of Individuals |
| L | Local Authority |
| J | Artificial Juridical Person |
| G | Government |

(The 5th letter is the first letter of the holder's surname for individuals. The code only uses this as a
warning in `_cross_checks`, not for the type.)

### Fixing OCR mix-ups

`clean_pan` (`verification.py:874-890`) slides a 10-character window over the text and repairs look-alikes by
**position**: letter positions turn digits into letters (`0` to `O`, `5` to `S`...) and digit positions turn
letters into digits (`TO_ALPHA`, `TO_DIGIT`, `verification.py:244-246`, applied by `positional_fix`,
`verification.py:311`). The candidate with the fewest corrections wins, and the result must still pass `rule_pan`.

### Keywords and fields

- Keywords: `INCOMETAXDEPARTMENT`, `INCOMETAX`, `PERMANENTACCOUNTNUMBER`, `PERMANENTACCOUNT` (`verification.py:145`).
  The two long ones tolerate a couple of wrong letters; `INCOMETAX` (9 letters) allows one.
- `DOC_FIELDS["pan"]` (`verification.py:109`): name, father_name, dob, pan_number.
- The `father` class is a PAN hint in `CLASS_VOTES`, but in scoring it is just a field worth +1 (also on DL).

---

## 7. Driving licence (DL)

### Pattern

`rule_dl` (`verification.py:612-621`): exactly 15 characters, `[A-Z]{2}\d{13}`:

| Part | Length | Example (made up) |
|---|---|---|
| State code | 2 letters | `MH` |
| RTO (regional office) code | 2 digits | `02` |
| Year of issue | 4 digits | `2012` |
| Serial number | 7 digits | `0001234` |

Together: `MH0220120001234` (often printed `MH02 20120001234`).

Extra checks: the state code must be in `DL_STATE_CODES` and the year must be between 1950 and today.

`DL_STATE_CODES` (`verification.py:206`) = the two-letter codes in `INDIAN_STATES` (`verification.py:189-198`: AP, AR, AS,
BR, CG, GA, GJ, HR, HP, JH, KA, KL, MP, MH, MN, ML, MZ, NL, OD, PB, RJ, SK, TN, TG, TR, UP, UK, WB, AN, CH, DD, DL, JK,
LA, LD, PY) plus the older codes still found on cards: `OR`, `TS`, `UA`, `DN`. `DL_CODE_ALIASES`
(`verification.py:207`) maps these to the modern codes (`OR` to `OD`, `TS` to `TG`, `UA` to `UK`, `DN` to `DD`).

`clean_dl` (`verification.py:893-913`) also tries 14 and 16 character windows (with a note) because real cards
are sometimes read short or have a legacy format.

### Keywords and fields

- Keywords (`verification.py:146`): `DRIVINGLICENCE`, `DRIVINGLICENSE`, `TRANSPORTDEPARTMENT`, `UNIONOFINDIADRIVING`, `MCWG`.
  `MCWG` is short (4 letters), so it must match exactly. It is a vehicle class ("motorcycle with gear") printed on
  many licences.
- `DOC_FIELDS["dl"]` (`verification.py:110`): name, father_name, dob, dl_number, address, state, rto, blood_group,
  vehicle_type.
- The DL is the weakest of the three because its layout varies a lot between states and the test set has few
  examples (4 of 6 test DLs are typed correctly, see section 12).

---

## 8. None / other card

"None / other card" (`doc_type = None`, label from `DOC_LABELS`, `verification.py:171`, report type `"none"`) is
what you get when **no type qualifies**. It is a real answer, not an error. Typical cases:

| Case | What happens |
|---|---|
| Voter ID | `ELECTIONCOMMISSION` found and no valid Aadhaar/PAN/DL number: `other_documents` is set, so a keyword-only type cannot qualify (`verification.py:1469-1471`). A warning names the other document (`verification.py:1935-1937`). |
| Passport / ration card | Same, with `PASSPORT`, `REPUBLICOFINDIA`, `RATIONCARD`. |
| Student / company / bank card | Some fields may be valid (name, DOB, address) but none is an ID number or keyword, so no type is strong. |
| Blank or noise picture | No boxes, page OCR finds nothing, 0 points. |
| A real card that is too blurry | The ID number cannot be read, so even a real PAN can fall to None (two of the 82 test images). |

Messages when the type is None (`verification.py:1927-1930`, `1955-1957`): "No valid Aadhaar, PAN or driving
licence number or printed keyword found: document type is None / other card", and if the card-box class had
said something else, a warning that the box class was overruled.

What the user sees depends on what they claimed (`verification.py:2181-2196`):

| User chose | Engine type | Decision |
|---|---|---|
| None | None, nothing suspected | `NOT_ID_CARD` |
| None | None, something suspected | `NEEDS_REVIEW` ("looks like a ... but could not be confirmed") |
| None | an ID type qualified | `NEEDS_REVIEW` ("You selected None, but the image is an Aadhaar card") |
| Aadhaar / PAN / DL | None | `NEEDS_REVIEW` plus a retake tip (a bad photo is never "rejected") |

---

## 9. Worked examples

All values below are **made up**. "Assume valid" means the number passes its rule. Points are `ID +3`,
`keyword +2`, `field +1`, `card box +1`; a type needs 4 or more with one strong item.

### Example A: an Aadhaar card photo (tight crop, front side)

Name "Asha Verma", number `2345 6789 0124` (assume valid, imagine it passes the checksum), DOB `05/08/1992`, Female.

| Detected box (YOLO conf) | OCR result | Aadhaar | PAN | DL |
|---|---|---|---|---|
| `aadhaar number` (0.93) | valid number | +3 (strong) | - | - |
| `name` (0.88) | "Asha Verma", conf 0.9 | +1 | +1 | +1 |
| `dob` (0.90) | valid date | +1 | +1 | +1 |
| `gender` (0.85) | FEMALE | +1 | - | - |
| `aadhar_card` (0.91) | card box agrees | +1 | - | - |
| **Total** | | **7, qualifies** | 2, no strong | 2, no strong |

Only Aadhaar qualifies and its number came from its own box, so this is the **fast path**: no page OCR.
Confidence = `min(0.99, 7/6)` = 0.99.

### Example B: a PAN card photo

Name "Rahul Mehta", father "Suresh Mehta", DOB `12/03/1990`, PAN `ABCPE1234F`.

| Detected box | OCR result | Aadhaar | PAN | DL |
|---|---|---|---|---|
| `pan number` | `ABCPE1234F`, passes pattern, 4th letter `P` | - | +3 (strong) | - |
| `name` | valid | +1 | +1 | +1 |
| `father` | valid | - | +1 | +1 |
| `dob` | valid | +1 | +1 | +1 |
| `pan_card` box | agrees | - | +1 | - |
| **Total** | | 2, no strong | **7, qualifies** | 3, no strong |

Fast path again. The same card would not need the words "INCOME TAX DEPARTMENT" to be read at all.

### Example C: an e-Aadhaar letter

A4 page, two small cards. YOLO sees `dl_card` (0.87), reads an enrolment number inside a `dl_no` box (fails the DL
rule), boxes "Authority" as `state` (fails the state rule). Number printed once as `3456 7890 1235`
(assume valid), and the keywords AADHAAR and UIDAI printed.

| Step | Aadhaar | PAN | DL |
|---|---|---|---|
| Field boxes only | 0 (no valid box) | 0 | +1 card box; `dl_no` and `state` go to `failed_fields` |
| Qualifies after step 1? | no | no | no (not strong) |
| Fast path blocked (no type qualifies), so **page OCR runs** | | | |
| Keywords from page | +2 (strong) | 0 | 0 |
| One valid ID on the page, source `page text` | +3 (strong) | 0 | 0 |
| Possibly a valid name from a box | +1 | | +1 |
| **Total** | **6, qualifies** | 0 | 2, no strong |

The report warns that the card-box class said DL but the verified evidence is Aadhaar.
Then the card locator finds `aadhaar_front` and `aadhaar_back`, crops both from the full-resolution image, reads each,
and fills in fields (name, DOB, gender) that were missing on the whole page (section 11).

### Example D: a student ID card, user chose None or Aadhaar

Detected: `name` "Asha Verma" (valid), `dob` (valid), `address` (valid, with a 6-digit PIN), a `photo`, a `logo`.
There is an 8-digit student number, which no ID field accepts.

| Evidence | Aadhaar | PAN | DL |
|---|---|---|---|
| name | +1 | +1 | +1 |
| dob | +1 | +1 | +1 |
| address | +1 | - | +1 |
| ID number | none | none | none |
| keywords (page OCR) | none | none | none |
| **Total** | 3, no strong | 2, no strong | 3, no strong |

Nothing qualifies, so the type is **None**. If "UNIVERSITY STUDENT CARD" is printed that does not change anything, because
it is not a keyword of any of the three types. User chose None: `NOT_ID_CARD`. User chose Aadhaar: `NEEDS_REVIEW` with a retake tip.

### Example E: a blank (or noise) image

No boxes at all, page OCR finds no text or only junk, so every type has 0 points. The type is **None**, with a
quality warning (blurry, too dark or too bright). It is never "rejected" when the user claimed a real type; it ends as
`NEEDS_REVIEW`, or `NOT_ID_CARD` when the user chose None.

### Example F (bonus): a voter ID

`ELECTIONCOMMISSION` is printed, the number is `ABC1234567`. That is not a PAN (5 letters + 4 digits + 1 letter), so
no type has an ID number. Even if some field boxes give a few points, the `other_documents` filter removes any
type without an ID number. Result: None.

---

## 10. When the type also affects what happens next

Once the type is decided, `_process_view` uses it for the rest of the pipeline:

- `_box_rules` (`verification.py:1490`) drops fields that do not belong to the decided type (`DOC_FIELDS[type]`), boxes outside the
  card and oversized boxes.
- `ID_FIELD[type]` is the number that must MATCH the user's form for `VERIFIED`.
- The ID number printed several times on a letter can be recovered from `page_text`
  (`verification.py:2006-2021`).
- `verify` compares the detected type with the type the user chose and decides `REJECTED` / `NEEDS_REVIEW`
  (details are in a later part of this document).

---

## 11. How the card locator (phase 5) affects the type

Entry point: `_process_image` (`verification.py:1660`). The order is:

1. **Always read the whole image first** with `_process_view` (`verification.py:1666`). This is the original pipeline.
2. Run the locator (`locate_cards`, `verification.py:1152`; conf >= `LOCATOR_CONF` 0.5, at most `LOCATOR_MAX_BOXES` = 4 boxes).
3. **Skip** the locator when no card is found, or one card covers more than `LOCATOR_SKIP_AREA` (80%) of the
   image (`verification.py:1681-1687`). That is a tight card photo already (56 of the 82 test images).
4. Otherwise crop each card with 5% padding (`_crop_card`, `verification.py:1761`), from the full-resolution upload
   (or by re-rendering that region of a digital PDF), upscale small crops to 800 px wide, and run `_process_view`
   on each crop. Crops under 600 px wide are marked `low_res`.
5. Combine the readings of the whole image and the crops (`_merge_members`, `verification.py:1788`).

The rules that protect the type:

| Rule | Where | Meaning |
|---|---|---|
| The locator class is not scored | (not used in `decide_doc_type`) | Each crop decides its own type with the same evidence rule. |
| A crop may change the type only with a **credible ID number** | `verification.py:1729-1733` | `cred_id` (`verification.py:1704-1709`): valid, at most 2 corrections, OCR conf >= 0.4. A blurry crop can turn joined, heavily corrected text into a fake-looking but pattern-valid number. |
| The **whole image wins ties** | `_merge_members` key `(valid, is_whole, ocr_conf)` at `verification.py:1800-1801`; `_candidate_rank` (`verification.py:1830-1838`) | Crops only fill fields the whole image missed. |
| Two different credible IDs = two people | `verification.py:1711-1723` | Each located card is then read on its own, not merged. |
| Never pick "the view that verifies" | comment at `verification.py:1700-1703` | Otherwise a crop with a missing field could hide a mismatch seen elsewhere. |

Other things that stay the same: an Aadhaar front and back pair is combined into one answer, and readings that
decided on a *different* document type are dropped from the merge (`verification.py:1795`).

---

## 12. Known weaknesses of the type decision

1. **A valid-looking random number.** About 10% of random 12-digit numbers pass the Verhoeff check. A number
   boxed as `aadhaar number` earns +3 and still needs a fourth point, but a card with lots of valid fields could
   be mistaken for an Aadhaar. PAN and DL patterns are also fairly easy to hit by chance.
2. **Shared fields give points to every type.** A valid name, DOB or address adds +1 to several types. It is
   safe only because of the strong-evidence rule.
3. **Keyword-only cards are fragile.** A real DL with a keyword but an unreadable number (`DL_dl96` in the
   test set) falls to None; it ends as `suspected` rather than being typed.
4. **Tiny or blurry images.** Under about 300 px, or very blurry, the ID cannot be read (`DL_dl103`, two blurry
   PANs). They come out as None and get a retake warning. The 82-image baseline: Aadhaar 46/46, PAN 28/30, DL 4/6.
5. **English-only OCR.** Hindi and other scripts are ignored or become junk that the cleaners strip.
6. **A printed keyword on a different document.** Words such as "Income Tax", "Aadhaar" or "Driving Licence"
   on a leaflet, a photocopy cover page or a bank letter can give strong evidence. The other-document filter
   only covers voter ID, passport and ration card.
7. **Whole-page OCR is slow and fuzzy.** It costs a few seconds on a dense page, runs on a shrunken
   (1600 px) grayscale image, and fuzzy matching can occasionally accept a near-miss word.
8. **e-Aadhaar reads are fragile.** The cut-out card text is only about 10 px tall, so name/DOB/gender from
   the whole page are unreliable; the locator crops help, but a scanned PDF may still give `NEEDS_REVIEW` where
   the JPG gave `VERIFIED`.
9. **Two different IDs on one picture.** With two cards the locator splits them only when both IDs are
   credible; otherwise only one type is returned.
10. **No front/back awareness.** The type rule does not know which side it is looking at. Missing fields are
    handled later (`verify`) instead.
11. **The model was trained without rotation augmentation** (`degrees=0`), so rotated cards are
    rotated back by an orientation search before detection. If that search is wrong, every box (and so every
    point) is wrong.
12. **Thresholds are hand-picked.** `MIN_DOC_POINTS = 4`, `MIN_FIELD_OCR_CONF = 0.3` and the point values
    were tuned on 82 test images. A new layout or country may need new values.

# Part 2: `verification.py` explained, section by section


`verification.py` is the engine. It takes a picture (or a PDF) of an ID card plus the values a user typed into a form, reads the card, and decides whether the two agree. `app.py` is only a screen on top of it (section 10).

All line numbers below are for the current file (about 2,340 lines) and look like `verification.py:1234`. They will drift as the file changes, so search for the function name if a number is off.

How the card type is decided (`decide_doc_type`, `verification.py:1420`) is explained in depth in **Part 1**. In this part it appears only as one box in the flow chart.

Every name, number and ID in the examples below is made up (for example "Asha Verma" and PAN "ABCPE1234F").

---

## 1. The big picture

### 1.1 The flow in one diagram

```mermaid
flowchart TD
    A[Upload: image or PDF + form values] --> B[process<br/>verification.py:1590]
    B -->|image| D[_process_image]
    B -->|PDF| C[load_pdf_pages<br/>pypdfium2, password,<br/>scanned or vector page]
    C --> D
    D --> E[_process_view on the WHOLE image]
    D --> L{card locator<br/>finds cards?}
    L -->|no card, or one card fills over 80 percent| R[keep whole-image result]
    L -->|yes| F[_crop_card for each card<br/>pad, crop, upscale]
    F --> G[_process_view on each crop]
    E --> H[_merge_members<br/>per-field best read]
    G --> H
    H --> I[_candidate_rank<br/>pick best candidate]
    I --> J[_report_from_crops<br/>boxes mapped back to upload]
    E --> V
    R --> V
    J --> V[report JSON with decision]
    V --> K[annotate draws the boxes]
```

Inside `_process_view` (`verification.py:1894`) the steps are:

```mermaid
flowchart TD
    Q[quality_checks] --> O[normalize_orientation<br/>deskew, perspective, 0/90/180/270]
    O --> Y[YOLO field detection]
    Y --> R1[read top 2 boxes of every class<br/>ocr_field]
    R1 --> T[decide_doc_type - see Part 1]
    T --> BR[_box_rules: drop boxes that do not belong]
    BR --> R2[pick best read per field]
    R2 --> PG[page text fallback for the ID number]
    PG --> CC[_cross_checks]
    CC --> VF[verify: compare with the form and decide]
```

### 1.2 The same flow in words

1. `process` (`verification.py:1590`) looks at the first bytes of the file. If it starts with `%PDF-` (`is_pdf`, `verification.py:434`) it is a PDF; otherwise it is an image.
2. A PDF is turned into page images by `load_pdf_pages` (`verification.py:470`). Each page then goes through the same image path.
3. `_process_image` (`verification.py:1660`) always reads the **whole image first** by calling `_process_view`. Then, if the card locator (a small second YOLO model) finds cards that do not already fill the picture, it reads each card crop too and merges the readings.
4. `_process_view` does the real work: quality checks, orientation fixing, detection, OCR, document type, box rules, field extraction and cross checks. At the end it calls `verify` (`verification.py:2108`).
5. The result is one report dictionary (all JSON-safe thanks to `to_native`, `verification.py:331`) plus the image that the boxes refer to.
6. `IDCardVerifier.annotate` (`verification.py:2260`) draws the boxes on that image.

### 1.3 Two ideas that explain most of the design

- **Never trust one signal.** A field is only evidence if its OCR text passes that field's rule (for example a real Verhoeff checksum for Aadhaar). A box label alone proves nothing.
- **Never punish the user for a bad photo.** If the photo is unclear, the answer is "needs review, please retake", not "rejected" (section 7).

---

## 2. Constants at the top of the file

These are plain module-level values you can tune. They live between `verification.py:49` and `verification.py:427`.

| Name | Line | Value | What it controls |
|---|---|---|---|
| `BEST_MODEL_PATH` | 50 | `runs/detect/ID_Card_Detection/multi_class_final_small/weights/best.pt` | The main YOLOv8s field detector (26 classes) |
| `LOCATOR_MODEL_PATH` | 58 | `runs/detect/Card_Locator/locator_v8n-2/weights/best.pt` | The small card locator. If the file is missing, the locator is simply off |
| `LOCATOR_CLASSES` | 61 | aadhaar_front, aadhaar_back, pan_card, dl_card, other_card | Class names of the locator model |
| `LOCATOR_CONF` | 62 | 0.5 | Minimum confidence for a located card to be used |
| `LOCATOR_MAX_BOXES` | 63 | 4 | At most this many cards are cropped and read |
| `LOCATOR_SKIP_AREA` | 64 | 0.80 | If one card covers more than 80 percent of the image, the picture is already a tight card, so the locator is skipped |
| `LOCATOR_PAD` | 65 | 0.05 | Padding around a located card (5 percent of its width and height) |
| `CROP_MIN_WIDTH` | 66 | 800 | Smaller crops are upscaled to this width |
| `CROP_LOW_RES_WIDTH` | 67 | 600 | A crop narrower than this (before upscaling) is marked `low_res` and cannot prove a mismatch |
| `PDF_CROP_WIDTH` | 68 | 1200 | A card on a digital PDF page is re-rendered about this wide |
| `CARD_CLASSES` | 73 | `aadhar_card`, `pan_card`, `dl_card` | YOLO classes that mean "whole card" |
| `GRAPHIC_CLASSES` | 76 | photo, emblem, logo, ... | Boxes that are drawn but never read with OCR |
| `CLASS_TO_FIELD` | 78 | class to field | Which form field each text class feeds. `father` and `relation_with` both feed `father_name` |
| `DOC_FIELDS` | 107 | per type | Fields that may legitimately appear on each card type |
| `FORM_FIELDS` | 114 | per type | Fields shown in the form. `none` has an empty list |
| `ID_FIELD` | 122 | aadhaar_number / pan_number / dl_number | The main ID field per type; it must MATCH for VERIFIED |
| `MIN_DOC_POINTS` | 137 | 4 | Points a type needs to qualify (Part 1) |
| `MIN_FIELD_CONF` | 138 | 0.4 | YOLO confidence needed before a box is read at all |
| `MIN_FIELD_OCR_CONF` | 139 | 0.3 | OCR confidence a non-ID field needs to earn a point |
| `ID_POINTS`, `KEYWORD_POINTS`, `CARD_BOX_POINTS` | 140 | 3, 2, 1 | Points for each kind of evidence (Part 1) |
| `DOC_KEYWORDS`, `OTHER_DOC_KEYWORDS` | 143, 149 | word lists | Words printed on each document, and on other documents (voter ID, passport, ration card) |
| `PAGE_OCR_MAX_SIDE` | 154 | 1600 | Whole-page OCR downscales bigger images to this (speed) |
| `ALLOWLISTS` | 175 | per field | Characters allowed in the extra constrained OCR pass (for example digits only for dates) |
| `TO_DIGIT`, `TO_ALPHA` | 244, 246 | maps | Letter to digit (O to 0) and digit to letter (0 to O) repairs |
| `OCR_CONFUSABLE` | 282 | letter pairs | Pairs treated as equal when matching names (H/K, I/L, O/D, M/N ...) |
| `PDF_RENDER_LONG_SIDE` | 425 | 2000 | Pixels of the longer side for a rendered vector (digital) PDF page |
| `PDF_MAX_LONG_SIDE` | 426 | 4000 | Cap for a scanned page rendered at its picture's own size |
| `MAX_PDF_PAGES` | 427 | 5 | Pages checked; the best page is used |

The defaults of `IDCardVerifier.__init__` (`verification.py:1135`) are `conf=0.35`, `iou=0.45` and `imgsz=800` for YOLO, English-only EasyOCR, and `use_locator=True`. The YOLO models and the EasyOCR reader are created once there, which is why the object should be reused.

---

## 3. Image quality checks and orientation fixing

### 3.1 Quality checks

`quality_checks` (`verification.py:1165`) measures the picture and returns warnings. It never stops the pipeline.

| Check | Rule | Warning |
|---|---|---|
| Resolution | shorter side under 300 px | "Low resolution ... Upload at least 600 px wide." |
| Sharpness | variance of the Laplacian under 60 | "Image looks blurry" |
| Brightness | mean grey level under 50, or over 225 | "too dark" / "over-exposed" |

Sharpness is measured after shrinking big images to 1000 px wide. Without that, large smooth photos would always look blurry.

### 3.2 Why orientation needs its own step

The detector was trained on upright cards. A photo that is tilted, sideways or upside down would give bad boxes and garbage OCR. `normalize_orientation` (`verification.py:1326`) puts the card upright before anything is read. It is only used when `auto_orient` is true (`detect`, `verification.py:1391`).

### 3.3 The building blocks

| Function | Line | Job |
|---|---|---|
| `text_angle` | 1211 | Uses EasyOCR's text-region detector (CRAFT) to find the dominant text-line angle. Builds an angle histogram weighted by line length and smooths it in a circle |
| `_deskew` | 1277 | Two passes: rotate by the residual tilt. Tilts under 3 degrees (first pass) or 1 degree (second pass) are ignored as noise. Angles are folded so that 90/180/270 are left to a separate step |
| `_find_card_quad` | 1244 | Finds the four corners of a card lying on a background (Canny edges, biggest 4-sided convex contour, aspect ratio 1.3 to 1.9 because a real card is about 1.586) |
| `_warp` | 1271 | Perspective warp so the card becomes a flat rectangle |
| `_rot90` | 1207 | Rotates by exactly 0, 90, 180 or 270 degrees |
| `_orientation_score` | 1293 | Scores one candidate orientation (below) |

### 3.4 How an orientation is scored

`_orientation_score` runs YOLO on the candidate image and adds up:

- 1.0 if a whole-card box was found, plus 0.15 times the confidence of every text-field box;
- for up to 3 fields (in `PROBE_ORDER`: ID numbers first, then dob, name, ...) a quick OCR "probe": its OCR confidence, plus a bonus if the value is valid (1.0 for ID numbers, 0.5 for dob, 0.3 for gender, 0.2 for others).

A probe only counts as **valid** if it passes the field rule, needed at most 2 corrections, and had OCR confidence of at least 0.25. This matters because upside-down text can be forced into a valid-looking pattern if you allow many corrections.

A candidate is **strong** (clearly readable) when it has a card box, at least 4 boxes, a valid ID probe with OCR confidence of at least 0.5, and a mean probe confidence of at least 0.55.

### 3.5 The decision procedure

1. Deskew the image. The straightened image gets a small bonus (`UPRIGHT_PRIOR` = 0.4) because most uploads are already upright.
2. If the tilt was small (under 6 degrees) and the result is not strong, also score the original and keep whichever reads better.
3. **Fast path:** if the upright image is strong, stop and return it. This is the usual case and is why most images take well under a second.
4. Otherwise build a second base image with a perspective warp (only if a card outline is found).
5. Try 0, 90, 180 and 270 degrees on each base and score each. Stop early if one is strong.
6. Leave the upright orientation only on clear evidence: the best candidate must lead by at least 0.3 **and** have at least one valid probe. Otherwise the upright image is kept (`kept_upright`).
7. Set `uncertain` to true when nothing strong was found and either no valid probe exists or the switch margin is under 0.3.

The result goes into `report["orientation"]` with every candidate and its probes, so you can see why a rotation was chosen. If the orientation is uncertain, the app shows a hint to use manual rotation, and `verify` will not reject (section 7).

`manual_rotation` (0/90/180/270 clockwise) is applied first, before everything else (`verification.py:1898`).

---

## 4. Detection and OCR

### 4.1 Detection

`_predict` (`verification.py:1184`) runs the main YOLO model with the configured `conf`, `iou` and `imgsz` and returns a list of `{class, confidence, bbox}`. Boxes are `xyxy` in pixels of the (orientation-corrected) image. Text classes are mapped to form fields by `CLASS_TO_FIELD`.

### 4.2 Reading a box: `ocr_field`

`ocr_field` (`verification.py:1554`) reads one box several ways and keeps the best result.

1. `_crop_variants` (`verification.py:1531`) cuts the box out with a little padding (12 percent of the height, at least 3 px) and makes grayscale versions:
   - `original`;
   - `upscaled` (cubic, up to 4x, aiming for about 64 px high) if the crop is shorter than 40 px, otherwise `contrast` (CLAHE, clip limit 2.0);
   - for tall crops (height over 1.6 times the width, such as the vertical issue date) also `rot90cw` and `rot90ccw`.
2. If the field has an entry in `ALLOWLISTS`, one more pass is done on the last variant with EasyOCR restricted to those characters.
3. `_readtext` (`verification.py:1510`) calls EasyOCR and puts the text lines in reading order (rows by y, then by x). Each line keeps `text`, `conf`, `cx`, `cy` and `h`.
4. The field's cleaner (`CLEANERS[field]`) turns the lines into a candidate value and a list of corrections.
5. The field's rule (`RULES[field]`) checks the value.
6. Each pass gets a score:

   `score = (1.0 if valid else 0) + 0.5 * ocr_conf - 0.03 * corrections + (0.05 if value else -1)`

   The best score wins. All passes are kept in `all_passes` for debugging.

So a clean, valid read always beats an invalid one, and among valid reads the more confident one with fewer corrections wins.

### 4.3 Fixing letter and digit confusions by position

OCR often reads a zero as the letter O, or a one as I. `positional_fix` (`verification.py:311`) uses a pattern where `A` means "a letter must be here" and `9` means "a digit must be here". For each character it applies `TO_DIGIT` or `TO_ALPHA` when the character is the wrong kind. If a character cannot be repaired it gives up (returns `None`). Every repair is logged as text like `pos 3: 'O' -> '0'`.

Example for a PAN: the pattern is `AAAAA9999A`. If OCR read `ABCPE1Z34F`, position 7 must be a digit, so `Z` becomes `2`, and the fix is recorded.

The rule is: only repair what the pattern **requires**. Many corrections lower the score and make `verify` less trusting (section 7).

### 4.4 How the final value of a field is chosen

Inside `_process_view` (`verification.py:1894`):

1. For every YOLO class the top 2 boxes (YOLO confidence at least `MIN_FIELD_CONF` and not oversized) are read through `ocr_field`. The reads are cached by class and box, so the same box is never read twice. These reads also feed the document-type decision.
2. After the type is known, `_box_rules` removes boxes that do not belong (section 6).
3. For each field, the top 2 surviving boxes are compared by `ocr score + 0.3 * YOLO confidence`. The winner becomes `extracted_fields[field]`; the other box is marked "duplicate box; a better one was used".
4. If the ID number still is not valid, or differs from what the user typed, a whole-page OCR can supply it (section 4.6).

### 4.5 CLEANERS and RULES

`CLEANERS` (`verification.py:1049`) and `RULES` (`verification.py:682`) are two dictionaries keyed by field name. A cleaner's job is "make a candidate", a rule's job is "is it valid?". The same rules also validate the **user's** form input (`validate_user_form`, `verification.py:714`), so the user and the card are held to the same standard.

A rule returns a list of error strings, and an empty list means valid. A cleaner returns `{"value", "corrections", ...}`.

### 4.6 Whole-page text as a fallback

`page_text` (`verification.py:1398`) runs EasyOCR on the whole image (grayscale, at most 1600 px on the longer side, batch size 32). It returns keywords, other-document keywords and every valid Aadhaar, PAN or DL number found anywhere on the page (`find_page_ids`, `verification.py:530`). An Aadhaar number only counts as a 12-digit group with no extra digit touching it, so a 16-digit VID or a card number is not mistaken for it.

It is used for the document type (Part 1) and for e-Aadhaar letters where the ID is printed several times. If exactly one valid ID of the right kind is on the page and the box read was missing or invalid, that number fills the field with the source "page text". In `verify`, the ID counts as a match if the only valid ID on the page equals the user's.

---

## 5. Field rules, cleaners and comparison for every field

All rules are in `verification.py:564` to `verification.py:688`. Cleaners are at `verification.py:780` to `verification.py:1047`. Comparison is in `compare_field` (`verification.py:1061`).

| Field | Rule (what is valid) | Cleaner (how OCR is turned into a value) | How it is compared with the form |
|---|---|---|---|
| **name** | `rule_name` (564): letters and single spaces only, at least 2 letters, at most 100 characters, no letter repeated 4 or more times | `clean_name` (780): drops printed labels ("Name", "Income Tax Department", "Father"), relation prefixes (S/O, D/O), bilingual header lines containing `|`, low-confidence junk lines, and card headers above the name. Digits are turned to letters. Stop words (`NAME_STOPWORDS`) are removed | Same words in any order is MATCH. Initials ("A K Verma" vs "Asha Kumari Verma") is PARTIAL. Differences only by `OCR_CONFUSABLE` pairs is MATCH. Similarity 0.75 or more is PARTIAL. Otherwise MISMATCH |
| **father_name** | Same as name | Same as name (`father` and `relation_with` classes both feed it) | Same as name |
| **aadhaar_number** | `rule_aadhaar` (580): 12 digits, not starting with 0 or 1, not all the same digit, passes the Verhoeff checksum (`verhoeff_valid`, 264) | `clean_aadhaar` (828): strips labels and anything after "VID", handles masked `XXXX XXXX 1234`, tries every 12-digit window, repairs letters by position, and prefers a window that passes the rule | Exact is MATCH, 1 differing digit is PARTIAL, more is MISMATCH. Masked cards compare only the last 4 digits (best result PARTIAL) |
| **vid** | `rule_vid` (596): exactly 16 digits | `clean_vid` (857): strips the VID label, repairs letters to digits, keeps the last 16 digits | Same as IDs |
| **pan_number** | `rule_pan` (604): `[A-Z]{5}[0-9]{4}[A-Z]` and the 4th letter in `PAN_ENTITY_TYPES` (P, C, H, F, A, T, B, L, J, G) | `clean_pan` (874): ignores lines with label words, slides a 10-character window over each OCR line first (then across joined lines), applies `positional_fix` with `AAAAA9999A`, and prefers the fewest repairs | Same as IDs |
| **dl_number** | `rule_dl` (612): 2 letters and 13 digits, state code in `DL_STATE_CODES`, issue year from 1950 to this year | `clean_dl` (893): strips labels, tries 15-character windows (also 16 for old numbers and 14 when a character was lost), repairs by position, and prefers a window with a valid state code and year | Same as IDs |
| **dob**, **issue_date** | `rule_date` (624): a real date, not in the future, DOB age at most 120, year at least 1900 | `clean_date` (931): strips labels; finds `DD/MM/YYYY` with `/ - . ,` separators; tries letters mapped to digits; reads dates without separators; repairs a wrong first digit of the year (4993 to 1993) only if the result is plausible | Same date is MATCH. Day and month swapped is PARTIAL. Strings 90 percent similar (one digit off) is PARTIAL. Otherwise MISMATCH |
| **yob** | `rule_yob` (638): 4 digits from 1900 to this year | `clean_yob` (964): finds a 4-digit year, same year repair | Compares the last 4 characters. Used when an old Aadhaar has only a year of birth: `verify` then compares the year of the form's date |
| **address** | `rule_address` (650): at least 10 letters or digits, allowed characters only, contains a 6-digit PIN (first digit 1-9) | `clean_address` (983): removes the "Address" label, fixes S/O, D/O, W/O, C/O, removes odd characters, finds the PIN | PIN equal and at least 60 percent of the user's words found is MATCH. PIN equal or at least 50 percent words found is PARTIAL. Otherwise MISMATCH |
| **gender** | `rule_gender` (646): MALE, FEMALE or TRANSGENDER | `clean_gender` (974): closest of those three words (cutoff 0.7) | Exact (case and spaces ignored) |
| **blood_group** | `rule_blood_group` (666): A+, A-, B+, B-, AB+, AB-, O+, O- | `clean_blood_group` (1010): strips "BLD GR", fixes 0 to O and 8 to B | Exact |
| **state** | `rule_state` (662): `canonical_state` (364) recognises it, including aliases such as Orissa to Odisha, substring and close matches | `clean_state` (1002): maps to the canonical state name | Equal canonical state is MATCH, else MISMATCH |
| **vehicle_type** | `rule_vehicle` (670): every item is in `VEHICLE_CLASSES` | `clean_vehicle` (1023): splits into words and maps each to the closest known class (cutoff 0.7) | Same set is MATCH. Overlapping sets are PARTIAL. No overlap is MISMATCH |
| **rto** | `rule_rto` (678): at least 2 characters | `clean_rto` (1039): repairs `AA99` pattern when it starts with a valid state code | Exact. RTO is read but not shown in the form |

Two more notes:

- `normalize_user_value` (`verification.py:691`) tidies what the user typed (removes spaces and dashes in IDs, upper-cases PAN and DL, converts dates to `DD/MM/YYYY`, turns "Male" into "MALE", and so on) before the rules run.
- `validate_user_form` also checks a few things **across** form fields: a driving licence holder must be at least 16; a DL issue year must be at least 16 years after the birth year; a DL state code that does not match the chosen state, or a PAN 5th letter that does not fit the surname, give a warning only.

---

## 6. `_box_rules` and `_cross_checks`

### 6.1 `_box_rules` (`verification.py:1490`)

This function returns a reason string when a field box must be thrown away, or `None` to keep it. The rejected box stays in the report (shown grey in the picture) with `rejected_reason`.

| Rule | Reason shown |
|---|---|
| The field is not allowed on the decided type (`DOC_FIELDS`). For example a `state` box on a PAN card | "'state' is not a field of a PAN card" |
| A card box exists, is reliable, and less than half of the field box lies inside it (`_inside_fraction`, 1482) | "box lies outside the detected card" |
| The box is too large compared with the card (or the image when there is no card box): over 25 percent of the area, over 45 percent for an address. Graphic classes are exempt | "box covers N% of the card (too large ...)" |

The card box is only a geometric frame and is only used when its class agrees with the decided type. If fewer than half of the text boxes are inside it, `_process_view` marks it `unreliable` and ignores it (`verification.py:1959`).

### 6.2 `_cross_checks` (`verification.py:2080`)

Once all fields are extracted, a few sanity checks compare them with each other:

| Check | Effect |
|---|---|
| Driving licence and age under 16 | The DOB is marked invalid ("below the minimum driving age") |
| Year of birth differs from the year in the DOB | Warning |
| DL issue year (digits 5 to 8 of the number) is less than 16 years after the birth year | Warning |
| DL state code does not match the state printed on the card (`DL_CODE_ALIASES` handles old codes such as OR) | Warning |
| PAN of an individual (4th letter P) and the 5th letter is not an initial of the name | Warning |

Most of these are warnings and do not change the decision. They are there to help the human reviewer.

---

## 7. `verify`: statuses and the final decision

`verify` (`verification.py:2108`) is a static method: it needs no models, so you can test it with hand-made `extracted` data.

### 7.1 Per-field statuses

| Status | Meaning |
|---|---|
| `MATCH` | The form value equals what was read, or differs only by a known harmless difference (word order, `OCR_CONFUSABLE` letters) |
| `PARTIAL` | Close but not equal: ID differs by 1 character, similar name, initials, swapped day and month, partly matching address |
| `MISMATCH` | Clearly different |
| `LOW_CONFIDENCE` | A mismatch that cannot be trusted: OCR confidence under 0.3 (under 0.4 for ID numbers), the read value is invalid, it needed 3 or more corrections, or it came from a small located card (`low_res`) |
| `NOT_FOUND` | The field was not detected, or OCR read nothing. On the Aadhaar front, the address is naturally missing, so this is not punished |
| `INVALID_INPUT` | The **user's** value breaks the field rules (for example an 11-digit Aadhaar) |

The "unclear OCR" downgrade is at `verification.py:2149`. The "low-resolution crop" downgrade is at `verification.py:2154`.

### 7.2 How names are compared (`compare_field`, `OCR_CONFUSABLE`)

For names, both sides are normalised (letters only, upper case) and then tried in this order:

1. equal, or equal when the words are sorted: MATCH;
2. initials ("A K Verma" against "Asha Kumari Verma"), same number of words: PARTIAL;
3. `ocr_equivalent` (`verification.py:286`): the words have the same lengths and differ only by pairs in `OCR_CONFUSABLE` (`verification.py:282`), at most one difference per 6 letters: MATCH;
4. similarity 0.75 or more: PARTIAL;
5. otherwise MISMATCH.

Example: the card says "ASHA VERMA" and OCR read "ASHA VERNA". M and N are a known pair, so this is a MATCH rather than a MISMATCH that would block a real user.

### 7.3 The overall decision order

The `if / elif` chain runs from `verification.py:2178`. The first rule that fits wins.

| Order | Condition | Decision |
|---|---|---|
| 1 | Any form value is `INVALID_INPUT` | `INVALID_INPUT` |
| 2 | The user chose **None / other card** | `NOT_ID_CARD` when no type qualified and nothing is suspected; `NEEDS_REVIEW` when something looks like an ID but could not be confirmed, or when it really is an ID card of a known type |
| 3 | No card type found, user chose a real type | `NEEDS_REVIEW` (retake the photo) |
| 4 | Detected type differs from the chosen type | `REJECTED` if the detected type's ID number was verified (`doc_id_verified`, confidence at least 0.6) and the orientation is certain; otherwise `NEEDS_REVIEW` |
| 5 | Some field is `MISMATCH` and the photo is bad | `NEEDS_REVIEW` with a retake message |
| 6 | Some field is `MISMATCH` and the photo is good | `REJECTED` |
| 7 | Bad photo and some readable field is not a MATCH | `NEEDS_REVIEW` |
| 8 | Nothing could be compared | `NEEDS_REVIEW` |
| 9 | The ID field is not a `MATCH` | `NEEDS_REVIEW` |
| 10 | Any field is `PARTIAL` or `LOW_CONFIDENCE` | `NEEDS_REVIEW` |
| 11 | Otherwise | `VERIFIED` |

### 7.4 Three rules worth remembering

- **Never reject because of a bad photo.** A "bad photo" (`bad_photo`, `verification.py:2174`) means the orientation is uncertain, or half or more of the submitted fields could not be read. In that case a mismatch gives `NEEDS_REVIEW`, not `REJECTED` (step 5).
- **Wrong card type needs proof.** Saying "you uploaded a PAN, not an Aadhaar" is only a rejection when the PAN number was actually read and valid. Fields of the claimed type are naturally missing on another card, so missing fields do not block this rule (step 4).
- **Low-resolution guard.** A field read from a located card narrower than `CROP_LOW_RES_WIDTH` can still MATCH, but if it disagrees it becomes `LOW_CONFIDENCE`. Small text on a small crop is too weak to call someone a fraud.

Fields not on the side of the card shown (for example the address on the Aadhaar front) are listed under `issues` as "Not on this side of the card" and are not penalised.

`verify` also returns `match_score` (the mean similarity of the compared fields), `fields` (one row per form field with both values, status, similarity and note), `issues` (messages for the user) and a `summary` count per status.

---

## 8. The card locator (phase 5)

### 8.1 Why it exists

On an e-Aadhaar letter (an A4 page) the actual cards are small cut-outs, and their text may be only about 10 px high. Reading the whole page misses a lot. The locator is a small YOLOv8n model that draws a box around each **card**. Each card is then cut out at full resolution and read on its own.

### 8.2 When it runs and when it is skipped

`_process_image` (`verification.py:1660`):

1. Always reads the whole image first with `_process_view`. This is the old pipeline, so the result can never be worse than before.
2. If `self.locator` is `None` (turned off with `use_locator=False` or `--no-locator`, or the weights file is missing) it returns right away.
3. `locate_cards` (`verification.py:1152`) runs the locator (image size 640, confidence at least `LOCATOR_CONF`) and keeps the best `LOCATOR_MAX_BOXES` boxes.
4. It is **skipped** with a reason when no card is found, or when one card covers more than `LOCATOR_SKIP_AREA` (80 percent) of the image. That second case is a tight card photo, which is most of the test images.

### 8.3 Cropping, padding and upscaling

`_crop_card` (`verification.py:1761`):

1. Adds 5 percent padding on every side (`LOCATOR_PAD`), clipped to the image. Crops under 20 px are ignored.
2. For a **vector** PDF page, calls the `region_renderer`, which is `render_pdf_region` (`verification.py:450`). It renders just that region of the PDF again, about `PDF_CROP_WIDTH` (1200) px wide, so the text is sharp instead of a blown-up bitmap. If this fails it falls back to cutting the image. A manual rotation also disables the re-render, because the coordinates would no longer line up.
3. Otherwise crops straight from the full-resolution upload.
4. Marks the crop `low_res` if it is narrower than `CROP_LOW_RES_WIDTH` (600) before upscaling.
5. Upscales crops narrower than `CROP_MIN_WIDTH` (800) to 800 px.
6. Remembers the offset and scale so that boxes can be mapped back to the upload later.

Each crop then goes through `_process_view` on its own (with `low_res` passed along, and without the PDF text layer).

### 8.4 How readings are merged

`_merge_members` (`verification.py:1788`) combines all readings of the same card into one:

- **Document type:** the member with the most evidence points decides. Members that decided on another type are left out.
- **Per field**, `key(kind, e)` picks the winner by this order: a **valid** read beats an invalid one; between valid reads the **whole image wins** (so today's result is kept); then higher OCR confidence. In practice, crops only fill gaps the whole image missed.
- Fields that are not allowed for the chosen type are dropped.
- Page-level IDs and context flags are combined, then `verify` is run once on the merged data.

Safety rules in `_process_image`:

- **Never mix two people.** `cred_id` (`verification.py:1704`) picks a "credible" ID number from each view (valid, at most 2 corrections, OCR confidence at least 0.4). If the views show two different credible IDs, each ID is read alone as its own candidate instead of merged.
- **A crop may change the document type only with a credible ID number.** A blurry crop can turn heavily corrected text into a pattern that looks valid but is fake.
- **Never pick "the view that verifies".** A crop of the back of an Aadhaar has no DOB, and must not hide a mismatch seen elsewhere.

`_candidate_rank` (`verification.py:1830`) orders candidates by: VERIFIED first, then the claimed type, then any ID type, then evidence points, then matched fields, then whole image (ties), then valid fields.

### 8.5 The report from crops

If a crop reading won, `_report_from_crops` (`verification.py:1840`) builds the report. Field boxes from crops that were not rotated, warped or deskewed are mapped back to the uploaded image, and the located card boxes are added as detections named `card: <class>`. A warning "Card locator: readings combined from ..." is added, and a small-card warning if any crop was low-res.

`report["locator"]` always exists and has: `enabled`, `used`, `boxes` (with `area_share`), `skipped` (a reason, if any), `views` (one row per crop with size, source, low-res flag and result), `candidates` and `chosen`.

---

## 9. The report JSON

`process` returns `(report, image_used)`. The report keys:

| Key | What it holds |
|---|---|
| `image` | Size, sharpness, brightness, rotation applied, manual rotation, processed size, and a note on what the boxes refer to |
| `orientation` | Auto on or off, rotation, deskew angle, perspective flag, `uncertain`, score, margin, and every candidate with its probes |
| `model` | Weights path, thresholds, image size, device (cuda or cpu) |
| `document` | `type`, `label`, `confidence`, card box, `detected_from`, `min_points_required`, `evidence` per type, `page_text`, `card_box_classes` |
| `detections` | Every box: `class`, `field`, `confidence`, `bbox` (xyxy), `kind` (text, graphic, card), `used`, `rejected_reason`, and `ocr` with all passes |
| `extracted_fields` | Per field: `value`, `valid`, `errors`, `corrections`, `raw_text`, `ocr_confidence`, `detection_confidence`, `bbox`, `source` (box or page text) |
| `warnings` | Plain-language messages (quality, orientation fixes, type disagreements, locator notes) |
| `verification` | `decision`, `match_score`, `fields`, `issues`, `summary`. Present only when a form was given (or "none" was chosen) |
| `source` | `{"type": "image"}`, or for a PDF: pages in the file, pages checked, page used, `page_kind` (scanned or vector), text layer, encrypted flag, per-page results |
| `locator` | See section 8.5 |
| `processing_time_sec` | Total time |

Bad files raise `ValueError`. A missing or wrong PDF password raises `PdfPasswordError`, a subclass of `ValueError` (`verification.py:430`).

---

## 10. How `app.py` uses the engine

`app.py` imports the constants it needs from `verification.py` (so rules and thresholds are never duplicated) and does only UI work.

### 10.1 Loading the engine once

`load_verifier(conf, use_locator)` (`app.py:45`) is wrapped in `@st.cache_resource`. It creates one `IDCardVerifier` per combination of confidence and locator setting. The first click on Verify takes 10 to 20 seconds while YOLO and EasyOCR load; later clicks reuse the cached object. This matters because Streamlit re-runs the whole script on every click, and without the cache the models would reload every time.

`pdf_preview` (`app.py:50`) is a `@st.cache_data` wrapper around `load_pdf_pages` so the page thumbnails of an uploaded PDF are not re-rendered on every re-run.

### 10.2 Sidebar toggles

| Control | Line | Meaning |
|---|---|---|
| Detection confidence threshold | 81 | YOLO `conf`, default 0.35 |
| Show rejected boxes | 82 | Whether grey rejected boxes are drawn |
| Auto-fix orientation | 83 | The `auto_orient` argument (default on) |
| **Read located cards separately** | 87 | The `use_locator` argument. On by default, disabled (with a note) if `LOCATOR_MODEL_PATH` does not exist |
| Field rules (expander) | 97 | A short list of the rules from section 5 |

### 10.3 Main page and panels

- A **document type** selector (Aadhaar / PAN / Driving licence / None / other card) chooses which form fields are shown from `FORM_FIELDS`. "None" has an empty form and is always verified with `form={}`.
- Left column: file upload (jpg, jpeg, png, bmp, webp, pdf), "Rotate before checking" (the manual fallback), and for a PDF a password box and a page picker. A wrong password shows a warning and blocks the Verify button.
- Right column: the form, with one widget per field (text inputs, selectboxes for gender, blood group and state, a multi-select for vehicle classes, a text area for the address).
- On Verify, heavy work happens only inside `if submitted:` and the report is stored in `st.session_state["result"]`, so the results survive re-runs.
- Result panels: a decision banner (from `DECISION_UI`, `app.py:22`), warnings, a PDF page summary, metric cards, **Why this document type?** (the Part 1 evidence), **Card locator** (why it was skipped, or a table of located cards), the annotated image with a download button, **Form vs card**, **Extracted fields**, **All detections**, and the full JSON with a download button.

Box colours in the annotated image (`annotate`, `verification.py:2260`): green = match, orange = partial or low confidence, red = mismatch or invalid, grey = rejected box, dark blue = card box, purple = graphic (photo, logo, emblem), light blue = a text field that is not compared with the form.

---

## 11. How to run it

### 11.1 Streamlit app

From `C:\id_card` in PowerShell:

```powershell
.\venv-gpu\Scripts\streamlit.exe run app.py
```

Then open http://localhost:8501. The `venv-gpu` folder has no activate script, so call its programs directly like this.

### 11.2 Command line

```powershell
# full check: JSON on screen
.\venv-gpu\python.exe verification.py --image card.jpg --doc-type pan --form-file form.json

# write the report and an annotated picture
.\venv-gpu\python.exe verification.py --image card.jpg --doc-type aadhaar --form-file form.json --out result.json --annotated boxes.jpg

# detection and OCR only (no form), no automatic orientation, rotate 90 clockwise by hand
.\venv-gpu\python.exe verification.py --image card.jpg --no-auto-orient --rotate 90

# some other card: expect NOT_ID_CARD or NEEDS_REVIEW
.\venv-gpu\python.exe verification.py --image card.jpg --doc-type none

# PDF with a password, page 1, locator off
.\venv-gpu\python.exe verification.py --image letter.pdf --pdf-password ASHA1998 --doc-type aadhaar --form-file form.json --page 1 --no-locator
```

| Option | Meaning |
|---|---|
| `--image` | Image or PDF path (required) |
| `--doc-type` | `aadhaar`, `pan`, `dl` or `none`: the type the user claims |
| `--form` / `--form-file` | Form values as a JSON string or a JSON file |
| `--pdf-password` | Password of an encrypted PDF. For a downloaded e-Aadhaar it is the first 4 letters of the name in capitals plus the birth year |
| `--page` | PDF page to check (default: best of the first 5) |
| `--no-locator` | Do not read located cards separately |
| `--no-auto-orient` | Turn off perspective, deskew and rotation fixes |
| `--rotate` | Rotate clockwise by 0, 90, 180 or 270 before anything else |
| `--annotated` | Write the picture with boxes here |
| `--out` | Write the JSON here (default: print it) |
| `--weights`, `--conf`, `--cpu` | Use other weights, a different YOLO threshold, or CPU only |

A `form.json` example (all made up):

```json
{"name": "Asha Verma", "father_name": "Ravi Verma", "dob": "14/03/1995", "pan_number": "ABCPE1234F"}
```

The keys are the field names from `FORM_FIELDS` (section 2).

### 11.3 From Python

```python
from verification import IDCardVerifier

v = IDCardVerifier()          # loads YOLO + EasyOCR once (about 10 s); keep and reuse it
report, img_used = v.process(
    "card.jpg",
    {"name": "Asha Verma", "pan_number": "ABCPE1234F"},
    expected_doc_type="pan",
    auto_orient=True,
    manual_rotation=0,
)
print(report["verification"]["decision"])
boxes = IDCardVerifier.annotate(img_used, report)   # BGR picture with coloured boxes
```

`process` accepts a path, raw bytes (image or PDF), or a BGR numpy array. Bounding boxes in the report refer to `img_used`, not to the original upload. For a PDF, add `pdf_password=` and `pdf_page=` (1-based).

---

## 12. Requirements

| Item | Notes |
|---|---|
| Python | 3.12 in the `venv-gpu` virtual environment |
| PyTorch | A CUDA build (`cu128`). Install it first with `pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128`, otherwise `ultralytics` and `easyocr` pull in the CPU build |
| `ultralytics` | YOLOv8 for the field detector and the locator |
| `easyocr` | OCR (English only here) |
| `streamlit` | The app |
| `pypdfium2==4.30.0` | PDF rendering. **Not in `requirements.txt` yet: add the line `pypdfium2==4.30.0` yourself.** It was chosen over PyMuPDF because PyMuPDF is AGPL-licensed |
| `opencv-python` 4.13 | See the note below |

**The OpenCV note.** `easyocr` installs `opencv-python-headless`, which overwrites `cv2` and can break the notebooks. If `cv2.__version__` is not 4.13 after installing something, run:

```powershell
.\venv-gpu\python.exe -m pip install --force-reinstall --no-deps opencv-python==4.13.0.92
```

**GPU memory tips.**

- Create only one `IDCardVerifier` and reuse it. Each one holds two YOLO models and an EasyOCR reader in memory.
- In the app, each different (confidence, locator) setting caches a separate verifier. Do not move the slider through many values on a low-memory GPU.
- Whole-page OCR is the heaviest step. It is only run when needed and is already shrunk to 1600 px with batch size 32. Lower `PAGE_OCR_MAX_SIDE` if you run out of memory.
- Close notebooks that hold the GPU before running the app.
- With no GPU, pass `--cpu` (CLI) or `gpu=False`. It works but is slower.

---

## 13. Testing and current results

There is no test suite in the repo. Testing is done with throwaway scripts kept outside the repo that call `process()` and compare results.

### 13.1 The test approach

1. **Batch run.** Run `process()` on all 82 images of the test split (`Data/Unified_Dataset_2_3_v2/test/images`), count how many fields are valid, and compare the extracted values with the previous run to catch regressions.
2. **Scenarios with known cards.** A correct form must give `VERIFIED`; a wrong ID gives `REJECTED`; a value that breaks a rule gives `INVALID_INPUT`; a one-letter name typo or a 1-digit ID difference gives `NEEDS_REVIEW`.
3. **Orientation.** The same card rotated by 90, 180 and 270 degrees, tilted by 10 to 60 degrees, and perspective-warped should still verify.
4. **Junk.** Blank, noise and non-card images must give `NEEDS_REVIEW` (or `NOT_ID_CARD` when "None" is chosen), never `REJECTED`.
5. **e-Aadhaar letters.** They must be read as Aadhaar (not DL), a correct form must verify, and choosing PAN must reject. Real letters contain personal data, so they stay out of git.
6. **Random cards.** Cards drawn with `cv2.putText` (a student ID, a voter-ID look-alike, a credit card with 16 digits) must give `NOT_ID_CARD`.
7. **PDFs.** Scanned, image plus text layer, encrypted, multi-page, a broken file, and a page number out of range. A scanned PDF must give the same result as the JPG.

Run scripts with `PYTHONIOENCODING=utf-8` so card text prints properly on Windows.

### 13.2 Current results

| Test | Result |
|---|---|
| Document type on the 82-image test set | Aadhaar 46 of 46, PAN 28 of 30, Driving licence 4 of 6 |
| Missed images | Two are blurry PANs, one is a tiny driving licence (under 300 px), and one has only a printed keyword and no readable number. All four come out as "None / other card", which is a safe failure |
| Valid fields (batch baseline) | Aadhaar numbers 46 of 46, PAN numbers 28 of 30, names 60 of 61, DOB 53 of 58 |
| Locator on vs off | Identical document types and identical valid fields on all 82 images (56 of them skip the locator because the card fills the picture) |
| Speed | About 0.8 to 1.4 s per image on the GPU (orientation search is most of it); the locator adds about 0.3 s |
| e-Aadhaar letters | Both example letters verify with a correct form |
| Junk and other cards | Give `NEEDS_REVIEW` or `NOT_ID_CARD`, never `REJECTED` |

### 13.3 Known limits

- Images under about 300 px (a tiny driving licence of 241 by 209 px) cannot be read; they get a low-resolution warning.
- The vertical issue date on older Aadhaar cards is usually unreadable.
- EasyOCR is English-only here. Hindi text is ignored or comes out as junk that the cleaners strip.
- Whole-page OCR makes unclear cases slower (a dense A4 letter takes about 2 to 5 s extra).
- On e-Aadhaar letters the model rarely boxes name, DOB or gender, and the cut-out card text is only about 10 px high, so those reads are fragile. A scanned PDF can give `NEEDS_REVIEW` where the original photo gave `VERIFIED`. A real vector e-Aadhaar PDF renders sharp, but its text layer is used only for the type and the ID number so far.
- About 1 in 10 random 12-digit numbers passes the Verhoeff checksum. Such a number boxed as an Aadhaar number earns 3 points, but it still needs a fourth point to qualify.
- The model was trained without rotation augmentation, which is why the orientation step exists.
- The engine checks that the card **text agrees with the form** and that the card looks genuine by its evidence. It cannot detect a forged or photoshopped card.

# Part 3: Other things worth knowing

- **Requirements file.** `pypdfium2==4.30.0` (PDF input) is installed in `venv-gpu` but is not in
  `requirements.txt`; add it there yourself. EasyOCR can overwrite `opencv-python`; if
  `cv2.__version__` is not 4.13 after installing something, reinstall
  `opencv-python==4.13.0.92` with `--force-reinstall --no-deps`.
- **Memory.** YOLO + EasyOCR + the card locator need a few GB of RAM and GPU memory. Run one test
  script at a time and close heavy browser tabs; two runs in parallel ran out of memory during testing.
- **Model files are not in git.** `runs/` and `Data/` are git-ignored. Someone cloning the repo needs
  the field model (`runs/detect/ID_Card_Detection/multi_class_final_small/weights/best.pt`) and the
  card locator (`runs/detect/Card_Locator/locator_v8n-2/weights/best.pt`) copied in separately.
  Without the locator weights the app still works (whole image only).
- **Privacy.** The training data and test images contain real people's ID cards. Keep `Data/`,
  `runs/` and any uploaded card images out of git and out of public places. Never put real
  numbers, names or PDF passwords in code, docs or commit messages.
- **Best input.** The original e-Aadhaar PDF, or a sharp photo where the card is at least ~600 px
  wide, reads far better than a phone photo of a printed letter (the cut-out cards there are only
  ~340 px wide, so names come out with one-letter errors).
- **Where the plan and data live.** The local notes `fix_letter.md` (why and how the card locator was
  built, results per phase) and `locator_dataset.md` (every data source, labelling method, splits and training
  results) are kept on disk only, not in git. The code for the locator data and training is in the
  three notebooks `card_locator_dataset.ipynb`, `card_locator_letters.ipynb`, `card_locator_train.ipynb`.
- **Possible next steps.** Read name / DOB straight from the text layer of a real (vector)
  e-Aadhaar PDF; retrain the locator with more real letters (the two blocked Roboflow sets can be
  retried after 2026-12-17); a classifier vote (Aadhaar / PAN / DL / none) could be added to the
  evidence points later.

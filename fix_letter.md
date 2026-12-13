# Fix for e-Aadhaar letters and cluttered photos: a card-locator model

Status: plan only, nothing implemented yet. Written 2026-12-10.

## 1. The idea

Add a small YOLO model that runs **before** the current pipeline. It finds the card inside whatever
the user uploads (an A4 e-Aadhaar letter, a card on a table, a PDF page) and cuts it out. The
existing field detector and OCR then run on the cut-out, which looks like the images they were
trained on.

```
upload (image / PDF page)
   └─ NEW: card locator  ->  crop(s) at full resolution
          └─ existing pipeline on each crop (orientation, field boxes, OCR, rules)
                 └─ merge crops + whole-page evidence  ->  decision
```

## 2. Is it a good idea? Yes, with two conditions

### Why it is right

Measured on `Data/Unified_Dataset_2_3_v2` (1,464 images): in **100%** of labelled images the card
box covers at least 80% of the image (median 100%). The field detector has never seen a card that
is a small part of a bigger picture. On a letter the card front is about 10% of the page, which is
why it puts DL labels on Aadhaar text.

### What a hand-made crop showed (your two letters, current code, no new model)

| Input | Name | Date of birth | Gender | Aadhaar no. | Decision |
|---|---|---|---|---|---|
| Letter 1, whole page | not found | not found | not found | match | VERIFIED (ID only) |
| Letter 1, card cropped | found, partial (first name + half the surname) | match | match | not found (my crop cut it off) | NEEDS_REVIEW |
| Letter 2, whole page | not found | match | match | match | VERIFIED |
| Letter 2, card cropped | found, **misread** ("RIUBLLP KUAR") | match | match | match | **REJECTED** |

So:

1. **Cropping fixes detection.** Name, date of birth and gender boxes appear as soon as the card
   fills the image.
2. **Cropping does not fix OCR on low-resolution uploads.** Your letters are about 700 px wide, so
   the cut-out card is only about 320×200 px and its text is about 10 px tall. Enlarging the crop
   2x or 3x did not help. Cropping cannot add pixels.
3. **A naive version makes things worse.** Letter 2 went from VERIFIED to REJECTED because the
   misread name counted as a mismatch.

### The two conditions

- **Condition A, resolution.** The crop must be taken from the original full-resolution file, and
  a PDF region must be re-rendered at higher zoom (a real e-Aadhaar PDF is vector, so this gives
  truly sharp text). When the cut-out is still too small (card under about 600 px wide), a field
  mismatch must become NEEDS_REVIEW with "upload a sharper image", never REJECTED.
- **Condition B, merge, don't replace.** Keep the whole-page result. Fields come from the crop,
  the ID number may come from the crop or anywhere on the page, and the final result must never be
  worse than today's whole-image result.

## 3. Design decisions

### Classes for the locator

| id | class | What the box contains |
|---|---|---|
| 0 | `aadhaar_front` | photo side: name, date of birth, gender, number (also the cut-out on a letter) |
| 1 | `aadhaar_back` | address side (also the cut-out on a letter) |
| 2 | `pan_card` | whole PAN card |
| 3 | `dl_card` | whole driving licence |
| 4 | `other_card` | any other card: voter ID, student ID, bank card, visiting card, passport page |

- On a letter both `aadhaar_front` and `aadhaar_back` are boxed, so name/DOB come from one crop
  and the address from the other.
- The locator class is **not** the document type. Type stays with the evidence rule in
  `decide_doc_type`. The locator class only replaces today's `card_box` support point (+1), and
  `other_card` becomes a signal towards None.

### Your idea of adding non-ID images: yes, in two forms

| Kind | How it is labelled | What it teaches |
|---|---|---|
| Other cards (voter, student, bank, visiting) | boxed as `other_card` | "this is a card, but not ours" → helps the None decision |
| No card at all (documents, random photos, empty tables) | image with an **empty** label file | "detect nothing here" → fewer false boxes |

Keep empty-label images to about 10% of the set, and other cards to about 15–20%.

### Where the data comes from: real images, used as they are

Decisions (2026-12-10):

- The dataset is built from **real images**, stored exactly as collected. Nothing is blurred,
  masked or replaced.
- **No existing label is trusted.** The card boxes in `Data/Unified_Dataset_2_3_v2` and in any
  downloaded set are not used. Every box is drawn new and then checked (see "Labelling and
  verification" below).
- **Letters: real first, synthetic only as a second step.** Search for real e-Aadhaar letters
  first. Synthetic letters are built only if the search does not reach the minimum.

| # | Source | What it gives | Labels |
|---|---|---|---|
| 1 | Existing `Data/Unified_Dataset_2_3_v2` (about 1,460 real card images) | the **images only**: tight Aadhaar, PAN and DL cards | existing labels ignored; new boxes and new classes, all verified |
| 2 | Real e-Aadhaar letters: photos, screenshots and PDF pages | the letter layout with the two cut-out cards | new, verified: one `aadhaar_front` and one `aadhaar_back` box per letter |
| 3 | Real photos of cards in a scene: on a table, in a hand, on a photocopy sheet, several cards on one page | small cards in big pictures, the case the current data lacks | new, verified |
| 4 | Public datasets found earlier: the Roboflow Aadhaar / PAN / DL / voter sets, Document Verification (with passport), Driving License (OCRDocs) | more real cards, and more DL, the weakest class | their labels ignored; new, verified |
| 5 | Real other cards: visiting-card, business-card and credit-card sets, MIDV-500, plus your own college ID, ATM card, bus pass | the `other_card` class | new, verified |
| 6 | Real no-card images: COCO / Open Images samples, RVL-CDIP document pages | empty-label images | each one looked at to confirm it has no card |

How many are needed:

| Class or kind | Real images to aim for | Minimum to start training |
|---|---|---|
| Letters (source 2) | 150+ | 40 |
| Cards in a scene (source 3), all three types together | 600+ | 200 |
| `dl_card` in total | 400+ | 200 (only about 150 today) |
| `other_card` | 500+ | 200 |
| No-card images | 300 | 150 |

### Letters: search first, then synthesize

Only 2 real letters exist in the project today, and the model cannot learn the layout from 2.

1. **Search for real letters.** Places to look: the public Roboflow / Kaggle / Hugging Face
   Aadhaar sets (some contain full e-Aadhaar pages), UIDAI's own sample and help pages, your own
   letter and letters from classmates and family. One person's letter can be captured several
   real ways (PDF page, screenshot, phone photo of the print-out, photo at an angle); each capture
   is a separate training image, but all captures of one letter stay in the same split.
2. **Count what was found.** The search result is written into this file: how many letters, from
   where, and how many distinct people.
3. **Synthesize only the shortfall.** If fewer than 40 distinct real letters are found, build the
   missing ones from real parts: a real letter page as the template, with real Aadhaar front and
   back card images placed in the two cut-out positions, with small changes in position and size.
   Synthetic letters go into **train only**. Validation and test use real letters only, so the
   reported score is always measured on real ones.

### Labelling and verification: every label checked

I draw the boxes; no label enters the dataset unchecked.

1. **Draw.** A first box per card is proposed automatically (card edge detection, or the locator
   itself once a first version exists). A proposal is only a starting point.
2. **Check every image, not a sample.** Each image is rendered with its box and class drawn on it,
   in contact sheets of about 20, and I look at every one. A label passes only if:
   - the box holds the whole card and stops at its edge (no cut corners, no wide background);
   - the class is right, including Aadhaar front versus back, decided by looking at the card
     (photo side or address side), not from old field labels;
   - every card in the image has a box, and nothing that is not a card has one;
   - a no-card image really has no card.
3. **Fix or drop.** A wrong box is redrawn and re-checked. An image that cannot be labelled
   reliably (card cut off, unreadable, two overlapping cards) is dropped and listed.
4. **Record.** `labels_verified.csv` keeps one row per image: source, class(es), status
   (`ok` / `fixed` / `dropped`) and the reason for a drop. Only `ok` and `fixed` rows are copied
   into the dataset, so the file is the proof that every label was looked at.
5. **Your check.** The annotated contact sheets are saved in `review/`. Look through the letters
   and a part of each class before training; anything you flag is corrected and re-checked.
6. **After training.** The model's worst predictions on train and validation are reviewed again,
   because a remaining label mistake shows up there as a confident "error".

Consequences:

- **Labelling and checking is the main cost:** about 2,500–3,000 images, each one looked at.
  It is done in batches (existing dataset first, then letters, then the rest).
- An earlier number in section 2 ("the card covers at least 80% of the image in 100% of images")
  was computed from the old labels. It is re-measured from the new verified labels in phase 3.

### Handling of the real data

- Images are kept unmodified: no blurring, no masking, no replacing of digits or photos.
- `Data/` stays git-ignored, as it is now, so no card or letter image is ever pushed to GitHub.
  The two letters in the repo root are untracked and must stay uncommitted.
- Collect letters and cards from people who agree to it, and record each public dataset's
  licence next to its folder.

### Model and training

- YOLOv8n first (the task is easy), YOLOv8s only if nano misses the targets. `imgsz=640`.
- Augmentation: `degrees=15`, `perspective=0.0005`, `mosaic=1.0`, `scale=0.7`, `fliplr=0`
  (mirrored cards do not exist).
- **Split by source card, not by image.** Roboflow files named `xxx.rf.<hash>.jpg` are augmented
  copies of the same card; group by the part before `.rf.` so copies never cross train/val/test.
  The same rule applies to several captures of one person's letter or card.
- Validation and test are real images only and must contain real letters and in-scene photos,
  not only tight cards, because those are the cases this model exists for.
- Train is real images, plus synthetic letters only if the real-letter search falls short.

### Targets

| Measure | Target |
|---|---|
| mAP50 on the real test set | ≥ 0.95 |
| Boxes tight enough to crop (IoU ≥ 0.8 with the label) | ≥ 90% |
| False card boxes on no-card images | ≤ 2% |
| Existing 82-image test set, end to end | no regression (Aadhaar 46/46, PAN 28/30, DL 4/6 type; same decisions) |
| Letters (image ≥ 1500 px wide, or vector PDF) | name, DOB, gender and number all read |

### Integration into `verification.py`

1. `locate_cards(img)` → boxes with class and confidence (keep conf ≥ 0.5, at most 4).
2. Skip the locator when one box covers more than 80% of the image (already a tight card): this
   keeps today's speed and behaviour for normal uploads.
3. For each box: add 5% padding, crop from the **full-resolution** source. For a PDF, re-render
   that region so the card is about 1200 px wide. Upscale small image crops to about 800 px wide.
4. Run the existing `_process_image` on each crop. Run it on the whole image too (today's path).
5. Merge: per field keep the best valid read; between valid reads the whole image wins, so crops only
   fill fields the whole image missed (changed during phase 5: "crop first" swapped 5 PAN numbers on
   the test set); ID number from any crop or the page text; document type from the combined evidence.
6. Low-resolution guard (Condition A): fields read from a crop under 600 px wide can match, but a
   mismatch from them is LOW_CONFIDENCE, not MISMATCH.
7. Map crop boxes back to page coordinates so the annotated image still shows the whole upload.
8. Flag `use_locator` (default on only after Phase 5 passes); if the weights file is missing the
   pipeline runs exactly as today.

## 4. Phases

| Phase | Work | Output | Done when |
|---|---|---|---|
| 0. Baseline (done) | Hand-crop test on the two letters | Table in section 2 | Idea confirmed, two conditions known |
| 1. Data collection | Search for real letters first and record the count; collect real in-scene card photos, other cards and no-card images; download the public datasets (images only) | `Data/Card_Locator/raw/` + search result written in this file | Minimums in section 3 reached, or the letter shortfall is known |
| 1b. Letter shortfall (only if needed) | Build synthetic letters from real letter pages and real card images, for train only | `raw/letters_synthetic/` | Real + synthetic letters ≥ 40 in train; val and test letters all real |
| 2. Labelling and verification | New boxes for every image, including the existing dataset; every image checked on contact sheets; wrong ones fixed or dropped | `labels_verified.csv`, `review/` sheets | Every image has status `ok`, `fixed` or `dropped`; you have looked through the sheets |
| 3. Dataset build | Notebook: copy only verified images and labels, group split, `data.yaml`, re-measure card size statistics | `Data/Card_Locator/dataset/` | No unverified label in the dataset; no card or letter appears in two splits |
| 4. Training | Notebook: train YOLOv8n, evaluate on the real test set, error gallery, retrain with fixes | `runs/detect/Card_Locator/<run>/weights/best.pt` | Targets in section 3 met |
| 5. Integration | `locate_cards`, crop + merge + low-res guard + coordinate mapping in `verification.py`; PDF region re-render | updated `verification.py` | 82-image test unchanged; letters improve; never worse than whole-image result |
| 6. App | Toggle, show the located cards and which crop each field came from | updated `app.py` | Manual browser test with image, letter and PDF |
| 7. Wrap-up | Update both skill files, add `pypdfium2` note, commit on a new branch | docs + branch | Reviewed and pushed |

Rough effort: phases 1–2 are most of the work (finding letters, then drawing and checking every
label); phase 3 is a few hours; phase 4 is under an hour of GPU time; phases 5–6 are about a day
of coding and testing. Labelling the existing dataset's images can start right away, while
letters are being searched for.

### Phase 1 in detail: data collection

State at the start (checked 2026-12-10):

- 63 GB free on C:. Phase 1 is capped at **10 GB** in total.
- Already on disk: `Data/Unified_Dataset_2_3_v2` and three raw Roboflow sets (`AAadhar.v2i`,
  `Detection.v1i`, `Driving License project.v1i`). Images usable now, labels ignored.
- Roboflow key: in `C:\id_card\.env` as `ROBOFLOW_API_KEY`. `.env` is git-ignored. Scripts read
  the key from the file; it is never printed, logged or written into code.
- `roboflow` is not installed in `venv-gpu`; it is installed with `--no-deps` style care so
  `cv2` stays at 4.13 (check after install, fix with the force-reinstall line if it changed).

| Step | Who | What | Output | Stop rule |
|---|---|---|---|---|
| 1.1 Research | 4 agents in parallel, web search only, no downloads | Letters / ID cards in scenes + extra DL / other cards / no-card images | One list per agent: source, link, image count, licence, tight crop or scene, download method | about 10 minutes each |
| 1.2 Review | me, then you | Remove sources with no licence, copies of data already on disk, and sets that are only augmented copies | One approval table in this file | **No download before you approve the table** |
| 1.3 Download | me (agents only if many sources) | Images only, one folder per source under `raw/public_sets/`, licence text saved beside it | image folders + `manifest.csv` | per source: 600 images or 2 GB; total 10 GB |
| 1.4 Clean | me | Keep only readable image files; remove exact duplicates (file hash) and Roboflow augmented copies of the same original (same name before `.rf.`) | cleaned folders, counts per source | - |
| 1.5 Your photos | you | Photos of your own cards in scenes and any letters from people who agree, copied into `raw/scene_photos/` and `raw/letters/` | your images | as many as you can; 200 scene photos is the minimum |
| 1.6 Count | me | Count per class against the minimums; write the result and the letter shortfall here | "Phase 1 result" table below | decides whether phase 1b runs |

Rules for 1.1–1.4:

- Only published datasets (Roboflow Universe, Kaggle, Hugging Face, Mendeley, MIDV) and official
  pages (UIDAI samples). No images taken from image search, social media or personal uploads.
- Downloaded files are untrusted: nothing from them is executed, only images are kept.
- `manifest.csv` columns: `source, url, licence, downloaded_on, images_kept, images_dropped, notes`.
- Nothing is labelled in phase 1. Labelling and checking is phase 2.

Expected gaps (to be confirmed by the search): few real letters, and few in-scene photos, because
public sets are mostly tight crops. Step 1.5 and phase 1b exist for those two gaps.

Phase 1 result: (filled in at step 1.6)

## 4b. Results (2026-12-13)

| Phase | Status | Result |
|---|---|---|
| 0. Baseline | done | Idea confirmed on the two letters |
| 1. Data collection | done | 8,136 images (Roboflow, MIDV, no-card sets, existing data). Two Roboflow sets blocked by the weekly limit; retry after 2026-12-17 |
| 1b. Letter shortfall | done | Only ~5 real e-Aadhaar letters exist; 300 synthetic letters built from real card crops, train only. Real letters kept for val/test |
| 2. Labelling | done | Every image reviewed; 7,473 kept, 663 dropped; final check on every box |
| 3. Dataset build | done | `card_locator_dataset.ipynb`; train 6,266 / val 731 / test 774 after test-label fixes; grouped split, no leaks |
| 4. Training | done | `card_locator_train.ipynb`, `locator_v8n-2`: test mAP50 0.988, tight boxes 93.2%, false boxes on no-card 0.7%, real letters 4/5 (#10792 back box too tall) |
| 5. Integration | done | `verification.py`: whole image + located-card crops, per-field merge, low-res guard, PDF region re-render, `--no-locator`. 82-image test set identical with locator on/off; both letters VERIFIED, letter 2 name now read |
| 6. App | done | `app.py`: sidebar toggle, "Card locator" panel, info banner; headless AppTest passes. Manual browser test still to do by you |
| 7. Wrap-up | done | Skill files, `locator_dataset.md`, `document_classifier.md` written; committed on a new branch |

Still open: add `pypdfium2==4.30.0` to `requirements.txt`; retry the two blocked Roboflow sets; a
sharper letter photo or the original PDF reads names better than a phone photo (cut-out cards ~340 px).

## 5. Other things worth knowing

- **The cheapest win needs no model:** show the user "upload the card itself or the original
  PDF, at least 1500 px wide" and warn on small uploads. A real e-Aadhaar PDF also has its text
  inside the file, so name and date of birth could be read exactly, with no OCR at all.
- **Alternative considered:** retrain the field detector with letter images. It would also work,
  but needs every field labelled on every letter, which is far more labelling than one box per
  card. Do the locator first.
- **Rotated cards:** boxes are axis-aligned, so a tilted card's crop includes some background.
  The existing orientation step handles that after cropping. An oriented-box (YOLO-OBB) model is a
  later upgrade, not needed now.
- **The classifier idea from before** (Aadhaar / PAN / DL / none) is covered by this model's
  classes plus the evidence rule, so a separate classifier is not needed.
- **Speed:** one extra small-model pass (about 10–20 ms) plus one pipeline run per crop. A letter
  with two cut-outs costs roughly 3x a single card.

## 6. File structure

New files are marked `NEW`; `verification.py` and `app.py` are changed in phases 5–6. `Data/` and
`venv-gpu/` are git-ignored.

```
C:\id_card
├── app.py                                  (changed in phase 6)
├── verification.py                         (changed in phase 5)
├── fix_letter.md                           NEW  this plan
├── notebook.ipynb                          existing field-detector training (untouched)
├── data_preprocess.ipynb                   existing (untouched)
├── card_locator_dataset.ipynb              NEW  phase 3: build the dataset
├── card_locator_train.ipynb                NEW  phase 4: train and evaluate
├── requirements.txt                        (you add: pypdfium2==4.30.0)
├── .claude/skills/
│   ├── id-card-verification/SKILL.md       (updated in phase 7)
│   └── id-card-app/SKILL.md                (updated in phase 7)
├── Data/                                   git-ignored
│   ├── Unified_Dataset_2_3_v2/             existing, read-only: images used, labels NOT used
│   └── Card_Locator/                       NEW
│       ├── raw/                            real images, stored unmodified
│       │   ├── letters/                    real e-Aadhaar letters: photos, screenshots, PDFs
│       │   ├── letters_synthetic/          only if real letters fall short; train only
│       │   ├── scene_photos/               real cards on tables, in hands, on photocopies
│       │   ├── public_sets/                downloaded Roboflow / MIDV sets, one folder each + licence
│       │   ├── other_cards/                real voter, student, bank, visiting cards
│       │   └── no_card/                    real photos and documents with no card
│       ├── labels_new/                     newly drawn boxes, one .txt per image
│       ├── labels_verified.csv             one row per image: source, class, ok / fixed / dropped
│       ├── review/                         contact sheets with boxes drawn, for checking
│       └── dataset/
│           ├── data.yaml                   5 classes
│           ├── train/{images,labels}/      verified labels only (+ synthetic letters if needed)
│           ├── valid/{images,labels}/      real only, incl. real letters and scene photos
│           └── test/{images,labels}/       real only, incl. real letters and scene photos
└── runs/detect/
    ├── ID_Card_Detection/                  existing field detector
    │   └── multi_class_final_small/weights/best.pt
    └── Card_Locator/                       NEW
        └── locator_v1_nano/weights/best.pt
```

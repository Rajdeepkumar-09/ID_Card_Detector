# Card-locator dataset

The record of everything about the dataset for the card-locator model: what it is for, where every
image came from, how labels are made and checked, and the current counts. The plan and the reasons
are in `fix_letter.md`; this file is updated as the work happens.

Last updated: 2026-12-10. Status: **phase 2 done: all 8,136 images labelled and every label checked; 7,473 kept (`ok` 7,471 + `fixed` 2), 663 dropped. Next: phase 1b (letter shortfall) and phase 3 (dataset build).**

## 1. Purpose

Train a small YOLO model that finds the card inside an upload (e-Aadhaar letter, card on a table,
PDF page) so it can be cut out before the existing field detector and OCR run.

## 2. Classes

| id | class | Box contains |
|---|---|---|
| 0 | `aadhaar_front` | Aadhaar photo side (also the front cut-out on a letter) |
| 1 | `aadhaar_back` | Aadhaar address side (also the back cut-out on a letter) |
| 2 | `pan_card` | whole PAN card |
| 3 | `dl_card` | whole driving licence |
| 4 | `other_card` | any other card: voter ID, student ID, bank card, visiting card, passport page |

Images with no card have an empty label file.

## 3. Rules

1. Real images, stored exactly as collected. Nothing is blurred, masked or replaced.
2. No existing label is trusted. Every box and class is drawn new.
3. Every label is checked, not a sample. Status per image is recorded in `labels_verified.csv`.
4. Letters: real first. Synthetic letters only for the shortfall, and only in train.
5. Validation and test are real images only.
6. Only published datasets and official pages. Nothing from image search or social media.
7. All captures or copies of one card or letter stay in one split.
8. `Data/` and `.env` are git-ignored. No image and no key is ever committed.

## 4. Location on disk

```
Data/Card_Locator/
├── raw/                        images as collected, one folder per source
│   ├── letters/                real e-Aadhaar letters
│   ├── letters_synthetic/      only if real letters fall short; train only
│   ├── scene_photos/           real cards on tables, in hands, on photocopies
│   ├── public_sets/<source>/   downloaded sets, images only, licence file beside them
│   ├── other_cards/
│   └── no_card/
├── manifest.csv                source, url, licence, downloaded_on, images_kept, images_dropped, notes
├── labels_new/                 newly drawn boxes, one .txt per image (YOLO format)
├── labels_verified.csv         image, source, classes, status (ok / fixed / dropped), reason
├── review/                     contact sheets with boxes drawn
└── dataset/                    final: data.yaml, train/ valid/ test/ (verified labels only)
```

## 5. Sources

### 5.1 Already on disk (images usable, labels ignored)

Checked 2026-12-10. "Originals" = distinct source images: Roboflow files named `xxx.rf.<hash>.jpg`
are augmented copies of the same original, so they are grouped by the name before `.rf.`.

| Source | Folder | Files | Originals | Overlap | Use |
|---|---|---|---|---|---|
| Unified dataset | `Data/Unified_Dataset_2_3_v2` | 1,464 | **595** | built from the two sets below plus others | yes: 595 originals, one copy each |
| Raw Aadhaar set | `Data/AAadhar.v2i.yolov8` | 506 | **148** | **not** in the unified set (no identical file) | yes: 148 new Aadhaar originals |
| Raw KYC set | `Data/Detection.v1i.yolov8` | 1,300 | 433 | all 1,297 distinct files already in the unified set | no (duplicate) |
| Raw DL set | `Data/Driving License project.v1i.yolov8` | 164 | 162 | all 162 already in the unified set | no (duplicate) |
| User's letters | repo root (untracked) | 2 | 2 | - | yes: move to `raw/letters/` |

So the real starting point is about **745 distinct images** (595 + 148 + 2), not 1,464. Only one
copy per original is labelled; augmentation happens at training time.

### 5.2 Candidate sources from research (step 1.1)

Filled in when the four research agents report: letters, ID cards in scenes + extra DL, other
cards, no-card images.

#### Agent 2: Aadhaar / PAN / DL in scenes, extra DL

Roboflow pages returned 403 to the fetcher: counts are from search snippets, nothing seen by eye.
To be checked with the API key before approval. Forks are common; hash-deduplicate everything.

| Priority | Workspace / project | Snippet info | Licence | Why |
|---|---|---|---|---|
| scene 1 | `edu-vlr0d/document-verification-9x7ms` | Aadhaar front, back, combined; PAN; DL; passport | CC BY 4.0 | closest class set; "combined" suggests full sheets |
| scene 2 | `aadhaarcard/docdetectionmatrix` | about 2.58k; ID cards + bank statements, cheques | ? | full-page scans likely |
| scene 3 | `deep-learningcomputer-vision/pan-card-detection-hlxd1` | whole-card Aadhaar, PAN, DL, voter | ? | whole-card boxes (fork `firstpan/...-tsczy` = duplicate) |
| scene 4 | `opencv-ljmuk/id-detection-ffo8j` | 205; Aadhaar, DL, PAN, passport, voter | ? | whole-card classes |
| scene 4 | `new-workspace-pdimc/object_detection-xsm2k` | Aadhaar/DL/voter front+back, PAN | ? | front/back classes |
| scene 5 | `aadharpan-yolo/aadhaar-pan-document-detection` | 250 | MIT | document-level detection |
| scene 5 | `space-1-ycs4y/aadhar-pan-detection` | 371 | ? | Aadhaar, PAN |
| other | `manik-chitralwar/sisa-trained` | 1,059; whole-card + field classes | CC BY 4.0 | sibling "SISA Final" likely duplicate |
| other | `yolomdata/vendor-class` | 680; Aadhaar front/back + certificates | CC BY 4.0 | full-page documents likely |
| DL 1 | `passport-dnphs/driving-license-detection` v6/v7 | 3,016; one class | CC BY 4.0 | biggest, **country unknown** |
| DL 2 | `pranav-pawar-54dp9/driving-license-g6n0x` v1 | 168 | CC BY 4.0 | country unknown |
| DL 3 | `jaspreetsingh/indian-driving-licence-reader-rlxel` v1 | 40 | ? | Indian by title |
| DL ? | `ocrdocs/driving-license-rlikl` | ? | ? | to check |
| Aadhaar | Mendeley `wk6n8fhx3c` | 1,000 synthetic from 200 templates, tight | CC BY 4.0 | tight synthetic cards only; low value |

Excluded: `documentpii/driving-license-project-myeri` (fork of the DL set already on disk),
US/HK/non-Indian DL sets, `yolomdata/indian-license` (number plates), Kaggle `nagendra048/*`
(Roboflow re-uploads, licence unknown), GitHub `Haresh-16/Document-classification` (real DLs, no
licence or consent), classification-only sets (no boxes needed, but count as images only).

Estimate (low confidence): 300–1,000 distinct in-scene images; 200–500 new DL images, more if
`passport-dnphs` turns out to be Indian.

#### Agent 3: other cards (`other_card` class)

| Take | Source | Licence | Size | Notes |
|---|---|---|---|---|
| 120 | MIDV-500, 3 zips (`48_usa_passportcard`, `09_chn_id`, `43_tur_id`), 4 frames x 10 clips each | CC BY-SA 2.5 | 1.91 GB | fake identities, in-scene (hand, table, clutter); sizes verified on FTP. **FTP folder also holds foreign uploaded files (`Photo.scr`, `info.zip`): fetch only `dataset/*.zip` and check `md5.txt`** |
| 60 | MIDV-2020 `templates.tar` | CC BY-SA 2.5 | 0.86 GB | tight foreign ID cards and passports, fake identities |
| 100 | Roboflow `datacluster-labs-agryi/visiting-card` | CC BY 4.0 | small | Indian visiting cards in real scenes; remove any Aadhaar/PAN inside |
| 80 | Roboflow `vaishak/voter_id_card` v1 (287) | ? | small | Indian voter ID; real people's cards likely |
| 60 | Roboflow `new-workspace-vuuff/passport_data` (367) or `itm-university-gwalior/new_passports` (944) | CC BY 4.0 / ? | small | passports; real people likely |
| 60 | Roboflow `objectdetection-mskbl/student-id_card-face-detection` v1 (1,012) | CC BY 4.0 | small | student ID cards |
| 50 | Roboflow `credit-cards-detection/credit-cards-rbkyg` | public domain (snippet) | small | bank cards |

Options if needed: FantasyID (Zenodo 17063366, 2.6 GB, CC BY 4.0, printed fake cards incl. Hindi).
Not used: DLC-2021, IDNet, MIDV-Holo, DocXPand (too big or non-commercial), KID34K (request form),
TrainingDataPro (commercial, real biometrics). No published ration-card set exists.

#### Agent 4: no-card images (verified by HTTP, no account needed, under 100 MB total)

| Count | Kind | Source | Licence | Fetch |
|---|---|---|---|---|
| 100 | everyday photos | COCO val2017 (ids from HF `phiyodr/coco2017`, drop captions with card/wallet/licence/passport/ID/ticket) | CC BY 4.0 annotations, Flickr CC images | `http://images.cocodataset.org/val2017/<id>.jpg` |
| 30 | hard look-alikes: envelope, book, phone, poster, ticket, tablet, billboard, sign, frame, whiteboard | Open Images V7 validation; exclude images labelled Identity document, Business/Credit/Debit/Payment card, Driver's license, Passport, Wallet | CC BY 2.0 images | `https://open-images-dataset.s3.amazonaws.com/validation/<id>.jpg` |
| 40 | modern document pages | `docling-project/DocLayNet-v1.2` test | CDLA-Permissive-1.0 | HF rows API |
| 30 | receipts | `naver-clova-ix/cord-v2` test (20), `jsdnrs/ICDAR2019-SROIE` test (10) | CC BY 4.0 | HF rows API |
| 10 | invoices | `katanaml-org/invoices-donut-data-v1` test | MIT | HF rows API |
| 10 | article pages | `creative-graphic-design/PubLayNet` validation | CDLA-Permissive-1.0 | HF rows API |
| 35 | phone app screenshots | `bevaya/RICO-Screen2Words` val | CC BY 4.0 | HF rows API |
| 15 | desktop / web screenshots | `bevaya/ScreenSpot` test | Apache-2.0 | HF rows API |

Left out: RVL-CDIP, Tobacco3482, FUNSD (1990s tobacco-litigation scans, unclear or non-commercial
licences). Every no-card image is still looked at once, because COCO / Open Images photos can hide
an unlabelled card.

#### Agent 5: photocopy sheets, e-PAN, DigiLocker/mAadhaar screenshots, PVC, KYC forms

Result: **no published dataset confirmed for any of these layouts.** Roboflow pages returned 403
to the web fetcher, so counts below are from search snippets and must be checked with the API key.

| Layout | Lead | Workspace / project | Snippet info | Status |
|---|---|---|---|---|
| e-PAN | Aadhar_Pan_classification | `anil-gupta-ftshj` / `aadhar_pan_classification` | classes aadhaar, e-aadhaar, e-pan, pan; CC BY 4.0 | unconfirmed, best e-PAN lead |
| e-Aadhaar | e-aadhaar_tagging | `likhith-bbgl0` / `e-aadhaar_tagging` v1 | 69 images | unconfirmed, also a letter lead |
| DigiLocker | cards | `v1-b8d1l` / `cards-1u6fx` | class `card_pan_digilocker` | unconfirmed |
| Photocopy / mixed | KYC Classify | `document-masking` / `kyc-classify` | class `aadhar_mix` | unconfirmed |
| Photocopy / mixed | KYC | `iitkgp-yjdfd` / `kyc-cxytn` | about 7,273 images | unconfirmed |
| Photocopy / mixed | AadharPanClassification | `homevilesahil` / `aadharpanclassification-gsrys` v3 | about 19,979 images, classification only | unconfirmed |

Not available from published sources: filled KYC forms with an ID copy, PVC Aadhaar specimens,
PAN allotment letters, real DigiLocker screenshots. Only blank bank form PDFs exist.

#### Agent 6: tooling decisions

- **Download:** plain REST, no `roboflow` package (it would install `opencv-python-headless` beside
  `opencv-python` and overwrite `cv2`). `GET https://api.roboflow.com/{ws}/{proj}/{ver}/yolov8?api_key=...`
  returns 202 while building, then 200 with `export.link` (a zip). Labels in the zip are ignored.
- **Version check first:** `GET https://api.roboflow.com/{ws}/{proj}/{ver}` shows image count,
  preprocessing (resize) and augmentation. Prefer versions with no augmentation and no stretch
  resize; otherwise keep one file per name before `.rf.`.
- **Labelling tool:** X-AnyLabeling in its own venv (native Windows, YOLO txt in and out,
  batch pre-labelling with our own model exported to ONNX). Not Roboflow Annotate: free projects
  are public by default, which is wrong for ID data.
- **Review sheets:** plain OpenCV script, 6x5 tiles per sheet with box, class and file name; no
  new dependency.

#### Agent 1: real e-Aadhaar letters

No published source could be confirmed to contain full letters by eye. Leads, checked with the API:
`anil-gupta-ftshj/e-aadhaar` (29 originals), `likhith-bbgl0/e-aadhaar_tagging` (29, probably the
same images), the `e-aadhaar` / `e-pan` classes of `anil-gupta-ftshj/aadhar_pan_classification`
(176 originals in all), `anil-gupta-ftshj/aadhar_pan_segmentaion` (8). Official: one low-resolution
2013 specimen in a Passport Seva PDF. **Realistic ceiling: about 30–60 real letters, so phase 1b
(synthetic letters for the shortfall, train only) will very likely be needed.**

### 5.3 Proposed download list (step 1.2) — waiting for approval

Checked with the Roboflow API on 2026-12-10 (originals = distinct source images; most versions are
stretched to 640x640 or 416x416, which is fine for the locator because it runs at 640, but these
images cannot be used to test OCR). Version chosen = the one with no augmentation where possible.

| # | Source | Version | Originals | What it adds | Licence |
|---|---|---|---|---|---|
| **Letters** |
| L1 | `anil-gupta-ftshj/e-aadhaar` | 1 | 29 | e-Aadhaar letters | CC BY 4.0 |
| L2 | `likhith-bbgl0/e-aadhaar_tagging` | 1 | 29 | e-Aadhaar (dedupe against L1) | CC BY 4.0 |
| L3 | `anil-gupta-ftshj/aadhar_pan_classification` | 1 | 176 | e-Aadhaar, e-PAN, cards | CC BY 4.0 |
| L4 | `anil-gupta-ftshj/aadhar_pan_segmentaion` | 3 | 8 | Aadhaar + PAN on one sheet | CC BY 4.0 |
| **Aadhaar / PAN / DL, scenes and sheets** |
| C1 | `aadhaarcard/docdetectionmatrix` | 1 | 8,031 | 16 document types: Aadhaar, PAN, DL, voter, passport + bank statements, cheques, bills (also negatives and other_card) | CC BY 4.0 |
| C2 | `new-workspace-pdimc/object_detection-xsm2k` | 11 | 3,503 | Aadhaar / DL / voter front and back, PAN, passbook | CC BY 4.0 |
| C3 | `edu-vlr0d/document-verification-9x7ms` | 2 | 385 | Aadhaar front+back sheets, PAN, DL, passport | CC BY 4.0 |
| C4 | `opencv-ljmuk/id-detection-ffo8j` | 1 | 205 | whole cards, 6 ID types | CC BY 4.0 |
| C5 | `yolomdata/vendor-class` | 1 | 680 | Aadhaar front/back, PAN among certificates | CC BY 4.0 |
| C6 | `space-1-ycs4y/aadhar-pan-detection` | 1 | 371 | Aadhaar, PAN | CC BY 4.0 |
| C7 | `aadharpan-yolo/aadhaar-pan-document-detection` | 1 | 150 | Aadhaar, PAN, Aadhaar+PAN together | MIT |
| **Driving licences** |
| D1 | `passport-dnphs/driving-license-detection` | 1 | 3,016 | one class `id`; **country unknown**, checked by eye after download | CC BY 4.0 |
| D2 | `jaspreetsingh/indian-driving-licence-reader-rlxel` | 1 | 40 | Indian DL, original size | CC BY 4.0 |
| D3 | `ocrdocs/driving-license-rlikl` | 1 | 87 | DL, country to check | CC BY 4.0 |
| **Other cards** |
| O1 | `manik-chitralwar/sisa-trained` | 26 | 555 | bank cards, foreign passports and IDs, Aadhaar, PAN; original size | CC BY 4.0 |
| O2 | `datacluster-labs-agryi/visiting-card` | 1 | 99 | Indian visiting cards in scenes, original size | CC BY 4.0 |
| O3 | `vaishak/voter_id_card` | 2 | 117 | Indian voter ID, original size | CC BY 4.0 |
| O4 | `v1-b8d1l/cards-1u6fx` | 1 | 168 | voter ID, DigiLocker PAN screenshots | CC BY 4.0 |
| O5 | `new-workspace-vuuff/passport_data` | 1 | 131 | passports | CC BY 4.0 |
| O6 | `itm-university-gwalior/new_passports` | 1 | 377 | passports | CC BY 4.0 |
| O7 | `objectdetection-mskbl/student-id_card-face-detection` | 1 | 1,012 | student ID cards | CC BY 4.0 |
| O8 | `credit-cards-detection/credit-cards-rbkyg` | 1 | 205 | bank cards | Public Domain |
| O9 | MIDV-500: `48_usa_passportcard`, `09_chn_id`, `43_tur_id` (FTP, `dataset/*.zip` only, md5 checked) | - | 3 docs x 300 frames | foreign IDs in hand / on table, fake identities | CC BY-SA 2.5 |
| O10 | MIDV-2020 `templates.tar` (FTP) | - | 1,000 | foreign IDs and passports, tight, fake identities | CC BY-SA 2.5 |
| **No card** |
| N1 | COCO, Open Images, DocLayNet, CORD, SROIE, invoices, PubLayNet, RICO, ScreenSpot (recipe under Agent 4) | - | 300 | negatives | various open |

Dropped after the API check: `deep-learningcomputer-vision/pan-card-detection-hlxd1`,
`iitkgp-yjdfd/kyc-cxytn`, `tagging-ffbqg/aadhaar-pan-tagging` (404, removed or private),
`document-masking/kyc-classify` (0 images), `pranav-pawar-54dp9/driving-license-g6n0x`
(US-style licence fields).

Download rules: whole export per source (Roboflow cannot export part of a version), then keep at
most one file per original. Caps as agreed: 2 GB per source, 10 GB total. Estimated total about
4.5 GB (C1 is the largest Roboflow export, MIDV about 2.8 GB). **Privacy:** most Roboflow sets are
real people's documents uploaded by third parties; MIDV and no-card sets are not. Everything stays
under git-ignored `Data/`.

### 5.4 Download result (2026-12-10)

Approved by the user on 2026-12-10. 8,136 distinct images on disk under `Data/Card_Locator/raw/`.
Per-source counts and licences are in each folder's `SOURCE.json`.

| Group | Images |
|---|---|
| Aadhaar / PAN / DL cards and sheets (existing data + C2–C7) | 4,570 |
| Other cards (O1–O8, MIDV-500 120 frames, MIDV-2020 60 templates) | 2,738 |
| Letter candidates (L1–L4 + 2 user letters) | 244 |
| Indian DL sets (D2, D3) | 118 |
| No card (N1) | 266 |

Not downloaded: C1 `aadhaarcard/docdetectionmatrix` and D1 `passport-dnphs/driving-license-detection`.
Roboflow answered `foreign_export_weekly_limit_exceeded`: workspaces under 30 days old may export
20 datasets per week from other workspaces. Retry after 2026-12-17.

Dedupe rule used: exact duplicates (md5) removed everywhere; in augmented versions only, extra
training copies of the same original (same name before `.rf.`) removed. All MIDV archives matched
the official md5 list.

## 6. Counts against the minimums

After phase 2 (verified labels, `ok` + `fixed` only). "Images" counts an image once per class it contains.

| Kind | Minimum to start | Goal | Have now |
|---|---|---|---|
| `aadhaar_front` | - | - | 1,742 images (1,744 boxes) |
| `aadhaar_back` | - | - | 658 images (659 boxes) |
| `pan_card` | - | - | 902 images (1,024 boxes) |
| `dl_card` | 200 | 400+ | 673 images (686 boxes) |
| `other_card` | 200 | 500+ | 2,517 images (2,583 boxes) |
| No-card images (empty label) | 150 | 300 | 1,155 |
| Letters (distinct) | 40 | 150+ | **about 5 real e-Aadhaar letter pages** (#0, #1, #10792, #11714, #21252) plus about 5 photocopy sheets with front + back on A4. The notebook's rule found 45 groups, but by eye most are front + back card photos stacked in one image, not letters. The two "e-Aadhaar" Roboflow sets are EKYC XML printouts (no card, labelled `N`). **Phase 1b is needed.** |
| Cards in a scene | 200 | 600+ | many (hand-held, on tables, lanyards); exact count in phase 3 |

## 7. Labelling and verification

Done on 2026-12-10 for all 8,136 images. Existing labels from every source were ignored; every box and class was made new.

**How it was done**

1. **Box proposals:** FastSAM-x (`tools/propose_sam.py`) proposed card-shaped boxes for every image (`props_0/1/2.jsonl`).
2. **Review (Sonnet agents):** 408 contact sheets of 20 (`review/sheets/`), rules in `tools/REVIEW_INSTRUCTIONS.md`. For each image the reviewer accepted a numbered proposal, gave `W=` (card fills the image), a rough `R=` box, `N` (no card) or `?` (unsure → dropped). Answers in `review/decisions/`.
3. **Consistency override:** DigiLocker "PAN Verification Record" pages and phone screens are documents, not cards → `N` (two reviewers disagreed). Recorded in `review/overrides.txt`.
4. **Labels:** `tools/apply_decisions.py` wrote `labels_new/{idx}.txt` (YOLO format) and snapped `R=` boxes to the card edge with FastSAM box prompts (2,586 snapped; for 320 the snap did not agree, so the rough box was kept and left to the final check).
5. **Final check (Haiku agents):** every image with a box (6,534) drawn with its final boxes and class names (`tools/render_final.py`, `review/final_sheets/`), marked ok/bad against `tools/CHECK_INSTRUCTIONS.md` (`review/final_checks/`). 15 images the checker could not see were checked by the main reviewer.
6. **Applying the check:** 290 flagged bad. 74 flags were wrong and kept: 67 US driving licences (foreign DLs are `other_card` by design) and 7 tilted cards (an axis-aligned box must include some background). 2 class errors fixed (Punjab DL `other_card`→`dl`, Pakistani DL `dl`→`other_card`). The other 216 were dropped.

**Result** (`labels_verified.csv`; backup before the check: `labels_verified.before_check.csv`)

| Batch | Images | ok | fixed | dropped | Checked on |
|---|---|---|---|---|---|
| All sources (review + final check) | 8,136 | 7,471 | 2 | 663 | 2026-12-10 |

Dropped = 447 at review (`?`, unclear type, or no usable box) + 216 at the final check (loose or cut-off box, passbook / bank form boxed as a card, whole letter page boxed, a second card not boxed, two boxes on one card).

**Known weak spots** (worth a look when building splits):
- Student-lanyard photos (803 kept): small cards, boxes were drawn by eye and snapped; the most likely place for loose boxes.
- Faint Aadhaar backs under a front on composite images, and front/back calls on grayscale letter scans.
- Bank passbooks / account pages: treated as not a card (dropped or `N`).

## 8. Splits

Built on 2026-12-10 by `card_locator_dataset.ipynb` into `Data/Card_Locator/dataset/` (`data.yaml`, `splits.csv`; images are hard links to `raw/`).

- 7,473 verified images, 0 label or image problems, grouped into 5,972 groups (same source + original name, or near-identical picture by dHash <= 4). A group is always in one split; 0 near-duplicates across splits.
- Split per kind of image, 80 / 10 / 10 by group.

| Class | train img | val img | test img |
|---|---|---|---|
| aadhaar_front | 1,400 | 170 | 172 |
| aadhaar_back | 527 | 64 | 67 |
| pan_card | 718 | 92 | 92 |
| dl_card | 533 | 70 | 70 |
| other_card | 2,023 | 251 | 243 |
| no card | 912 | 97 | 146 |
| **Total images** | **5,969** | **730** | **774** |

Card size: median box covers 59% of the image; 41% of boxes cover >= 80%, 13.8% cover < 20% (letters, scenes, lanyards).

## 9. Log

| Date | What happened |
|---|---|
| 2026-12-10 | Plan agreed (`fix_letter.md`). `.env` with the Roboflow key added to `.gitignore`. Source research started with four agents. |
| 2026-12-10 | Downloads: 20 of 22 Roboflow sets, MIDV (md5 ok), 266 no-card images, existing data copied (labels not copied). C1 and D1 blocked by Roboflow's weekly export limit. |
| 2026-12-10 | All six research agents reported. 27 Roboflow projects checked with the API (counts, versions, augmentation, licence); 4 dropped. Proposed list in 5.3. |
| 2026-12-10 | On-disk check: 1,464 unified files = 595 originals; `AAadhar.v2i` adds 148 new originals; the KYC and DL raw sets are already inside the unified set. Two more research agents started: photocopy / e-PAN / DigiLocker layouts, and download + labelling tooling. |
| 2026-12-10 | Phase 2: FastSAM proposals for all 8,136 images; 408 review sheets checked by Sonnet agents; labels built and `R=` boxes snapped; every labelled image checked again by Haiku agents. 7,473 kept, 663 dropped. |
| 2026-12-10 | Phase 3: dataset built (5,969 / 730 / 774). Letter check by eye: only about 5 real e-Aadhaar letter pages; phase 1b needed. |
| 2026-12-10 | Phase 1b: 300 synthetic letter pages added to train; real letters #10792, #11714, #21252 moved to val/test. |
| 2026-12-11 | Test labels corrected after training run 2: #10784 and #11714 relabelled (front cut-out only), #12546 and #11166 dropped (cannot label reliably). Test: 774 images. Backups `*.before_testfix.csv`. |
| 2026-12-11 | Phase 4: `locator_v8n-2` (YOLOv8n, 300 synthetic letters, best epoch 63). Test mAP50 0.988, tight boxes 93.2%, false boxes 0.7%, real letters 4/5 (#10792: back box covers the whole information column). |
| 2026-12-11 | Phase 5: locator integrated in verification.py (whole image + located-card crops, per-field merge, whole image wins ties, low-res guard, PDF region re-render, `--no-locator`). 82-image test batch identical to locator off; both letters VERIFIED with more fields (name now read on letter 2). |

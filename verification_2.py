"""
verification_2.py: locator-first ID card verification (design: verification_redesign.md).

Flow: input -> card locator -> crop each card (PDF: re-render sharp) -> upright each crop ->
field detector -> OCR + Aadhaar number repair -> card-type score (locator = support evidence) ->
pick / merge cards -> verify (unchanged) -> same JSON report (+ "cards", "pipeline").

`verification.py` is not changed. This module subclasses its IDCardVerifier and reuses its rules,
cleaners, OCR passes, PDF handling, merging and verify(); only the pipeline steps are replaced.

    from verification_2 import IDCardVerifier          # same API as verification.py
    report, img = IDCardVerifier().process("card.jpg", form, expected_doc_type="aadhaar")

CLI: python verification_2.py --image card.jpg --doc-type aadhaar --form-file form.json [--field-model v3]
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
import threading
from datetime import datetime

import cv2
import numpy as np

import verification as V
from verification import (BASE_DIR, CARD_CLASSES, CLASS_TO_FIELD, CLEANERS, DOC_FIELDS, DOC_KEYWORDS, DOC_LABELS,
                          ID_FIELD, ID_POINTS, KEYWORD_POINTS, MIN_DOC_POINTS, MIN_FIELD_OCR_CONF,
                          OTHER_DOC_KEYWORDS, PAGE_OCR_MAX_SIDE, RULES, TO_DIGIT, find_page_ids, keyword_in,
                          to_native, verhoeff_valid)

# ---- models ----
FIELD_MODEL_OLD = V.BEST_MODEL_PATH
FIELD_MODEL_V3 = os.path.join(BASE_DIR, "runs", "detect", "ID_Card_Detection_v3", "multi_class_v3", "weights",
                              "best.pt")
FIELD_MODELS = {"old": FIELD_MODEL_OLD, "v3": FIELD_MODEL_V3}
DEFAULT_FIELD_MODEL = os.environ.get("ID_FIELD_MODEL", "v3")   # "old" = multi_class_final_small (for comparison)

# ---- locator ----
MAX_CARDS = 4
LOCATOR_CROP_CONF = 0.5        # a located card is cropped and read
LOCATOR_EVIDENCE_CONF = 0.7    # a located card's class counts as card-type evidence
LOCATOR_POINTS = 2             # support only: a type still needs a valid ID number or a printed keyword
TIGHT_CARD_AREA = 0.80         # a card covering more of the image than this: read the whole image
LOCATOR_TYPE = {"aadhaar_front": "aadhaar", "aadhaar_back": "aadhaar", "pan_card": "pan", "dl_card": "dl",
                "other_card": "other"}

# ---- Aadhaar number repair ----
WIDEN_LEFT, WIDEN_RIGHT = 0.6, 0.3   # re-read a box that gave 8-11 digits, widened by these shares of its width
REPAIRED_MAX_CONF = 0.35             # a checksum-repaired number can match (review) but never prove a mismatch


def _digitize(token: str) -> str:
    """O->0, I->1, S->5 ... in a token that is mostly digits (OCR confusions in numbers)."""
    t = token.upper()
    if sum(c.isdigit() for c in t) >= 0.6 * max(1, sum(c.isalnum() for c in t)):
        return "".join(TO_DIGIT.get(c, c) for c in t)
    return token


def find_ids_by_row(rows):
    """Valid ID numbers searched row by row (rows = [(text, conf)]).

    Whole-page text joined into one string lets a number on the line above (e.g. a PIN code) touch the
    Aadhaar groups and hide them; per row that cannot happen. Tokens are digitized first."""
    found = {}
    for text, conf in rows:
        text = " ".join(_digitize(t) for t in text.split())
        for f, vals in find_page_ids([(text, conf)]).items():
            for e in vals:
                cur = found.setdefault(f, {}).setdefault(e["value"], {"value": e["value"], "count": 0,
                                                                       "ocr_confidence": 0.0})
                cur["count"] += e["count"]
                cur["ocr_confidence"] = max(cur["ocr_confidence"], e["ocr_confidence"])
    return {f: sorted(v.values(), key=lambda e: -e["count"]) for f, v in found.items()}


def repair_aadhaar(raw_texts):
    """Checksum repair of ONE unclear digit. raw_texts: OCR texts of the same number (several passes).

    Each text becomes a 12-character string of digits and '?' (unreadable); passes are combined position
    by position (disagreement = '?'). With exactly one '?' the Verhoeff checksum allows exactly one digit.
    Returns the repaired number or None."""
    seqs = []
    for raw in raw_texts:
        # keep only number-like tokens (half or more digits), e.g. "8800 5fn? 8030" -> 8800 5??? 8030
        toks = [t for t in re.split(r"[\s|:]+", (raw or "").upper())
                if t and sum(c.isdigit() for c in t) >= len(t) / 2]
        s = "".join("".join(c if c.isdigit() else ("?" if c == "?" else TO_DIGIT.get(c, "?")) for c in t)
                    for t in toks)
        if len(s) == 12 and s.count("?") <= 4 and s[0] not in "01":   # 16 digits = a VID, not taken
            seqs.append(s)
    if not seqs:
        return None
    merged = []
    for pos in range(12):
        chars = {s[pos] for s in seqs if s[pos] != "?"}
        merged.append(chars.pop() if len(chars) == 1 else "?")
    merged = "".join(merged)
    if merged.count("?") != 1:
        return None
    hits = [merged.replace("?", d) for d in "0123456789" if verhoeff_valid(merged.replace("?", d))]
    hits = [h for h in hits if h[0] not in "01"]
    return hits[0] if len(hits) == 1 else None


class IDCardVerifier(V.IDCardVerifier):
    """Locator-first pipeline. Same constructor and process() API as verification.IDCardVerifier."""

    def __init__(self, model_path: str | None = None, conf: float = 0.35, iou: float = 0.45,
                 imgsz: int | None = None, gpu: bool | None = None, languages=("en",),
                 use_locator: bool = True, locator_path: str = V.LOCATOR_MODEL_PATH,
                 field_model: str = DEFAULT_FIELD_MODEL):
        model_path = model_path or FIELD_MODELS[field_model]
        if not os.path.exists(model_path):
            raise FileNotFoundError(f"field model not found: {model_path}")
        super().__init__(model_path, conf=conf, iou=iou, imgsz=imgsz or 800, gpu=gpu, languages=languages,
                         use_locator=use_locator, locator_path=locator_path)
        if imgsz is None:   # use the image size the field model was trained at (old 800, v3 1024)
            try:
                self.imgsz = int(self.model.ckpt["train_args"]["imgsz"])
            except Exception:  # noqa: BLE001
                pass
        self._tl = threading.local()   # per-call locator hint (safe if one verifier serves several threads)

    # ---------------- detection: card boxes come from the locator, never from the field model ----------
    def _predict(self, img):
        return [d for d in super()._predict(img) if d["class"] not in CARD_CLASSES]

    def _orientation_score(self, img):
        """As in verification.py, but 'a card is present' = at least 3 confident field boxes (the crop is the
        card; the v3 field model has no card classes)."""
        dets = self._predict(img)
        fields = [d for d in dets if d["class"] in CLASS_TO_FIELD]
        has_card = sum(1 for d in fields if d["confidence"] >= 0.5) >= 3
        score = (1.0 if has_card else 0.0) + 0.15 * sum(d["confidence"] for d in fields)
        probes, seen = [], set()
        cand = [d for d in fields if CLASS_TO_FIELD[d["class"]] in self.PROBE_ORDER]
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

    # ---------------- whole-crop OCR (fallback), row aware ----------------
    def page_text(self, img, extra_text="", text_lines=None):
        t0 = datetime.now()
        h, w = img.shape[:2]
        s = min(1.0, PAGE_OCR_MAX_SIDE / max(h, w))
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        if s < 1:
            gray = cv2.resize(gray, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
        items = []
        for box, t, c in self.reader.readtext(gray, detail=1, batch_size=32):
            if c >= 0.2:
                p = np.array(box, dtype=float)
                items.append({"t": t, "c": float(c), "x1": p[:, 0].min(), "x2": p[:, 0].max(),
                              "cy": p[:, 1].mean(), "h": p[:, 1].max() - p[:, 1].min()})
        # rows: same text line, split where a big horizontal gap separates two columns / cards
        items.sort(key=lambda i: i["cy"])
        rows, cur = [], []
        for it in items:
            if cur and abs(it["cy"] - np.mean([c["cy"] for c in cur])) > 0.6 * max(8, np.mean([c["h"] for c in cur])):
                rows.append(cur)
                cur = []
            cur.append(it)
        if cur:
            rows.append(cur)
        row_texts = []
        for r in rows:
            r.sort(key=lambda i: i["x1"])
            group = [r[0]]
            for it in r[1:]:
                if it["x1"] - group[-1]["x2"] > 2.5 * max(8, it["h"]):
                    row_texts.append((" ".join(g["t"] for g in group), float(np.mean([g["c"] for g in group]))))
                    group = []
                group.append(it)
            row_texts.append((" ".join(g["t"] for g in group), float(np.mean([g["c"] for g in group]))))
        row_texts += [(t, 1.0) for t in (text_lines or [])]
        letters = re.sub(r"[^A-Z]", "", (" ".join(t for t, _ in row_texts) + " " + extra_text).upper())
        keywords = {t: [k for k in kws if keyword_in(k, letters)] for t, kws in DOC_KEYWORDS.items()}
        other = {n: [k for k in kws if keyword_in(k, letters)] for n, kws in OTHER_DOC_KEYWORDS.items()}
        return {"ran": True, "seconds": (datetime.now() - t0).total_seconds(), "lines": len(items),
                "rows": len(row_texts), "pdf_text_lines": len(text_lines or []),
                "keywords": {t: k for t, k in keywords.items() if k},
                "other_documents": {n: k for n, k in other.items() if k},
                "ids": find_ids_by_row(row_texts)}

    # ---------------- card type: verification.py's points + the locator as support evidence -----------
    def decide_doc_type(self, dets, class_reads, img, force_page=False, text_lines=None):
        hint = getattr(self._tl, "hint", None) or {}
        loc_type = hint.get("type") if (hint.get("confidence") or 0) >= LOCATOR_EVIDENCE_CONF else None
        evidence = {t: {"points": 0, "id_number": None, "keywords": [], "valid_fields": [], "failed_fields": [],
                        "card_box": False, "locator": loc_type == t, "strong": False, "qualifies": False}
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

        def score():
            for ev in evidence.values():
                ev["strong"] = bool(ev["id_number"] or ev["keywords"])
                ev["points"] = (ID_POINTS if ev["id_number"] else 0) + (KEYWORD_POINTS if ev["keywords"] else 0) \
                    + len(ev["valid_fields"]) + (LOCATOR_POINTS if ev["locator"] else 0)
                ev["qualifies"] = ev["strong"] and ev["points"] >= MIN_DOC_POINTS
                if loc_type == "other" and not ev["id_number"]:
                    ev["qualifies"] = False   # locator says "other card": keywords + fields are not enough
            return [t for t, ev in evidence.items() if ev["qualifies"]]

        ok = score()
        page = {"ran": False}
        if force_page or not (len(ok) == 1 and evidence[ok[0]]["id_number"]):
            page = self.page_text(img, " ".join(r["raw_text"] for r in class_reads.values()), text_lines)
            for t, ev in evidence.items():
                ev["keywords"] = page["keywords"].get(t, [])
                ids = page["ids"].get(ID_FIELD[t], [])
                if not ev["id_number"] and len(ids) == 1:
                    ev["id_number"] = {"value": ids[0]["value"], "source": "card text"}
            ok = score()
        if ok and page.get("other_documents"):
            ok = [t for t in ok if evidence[t]["id_number"]]
        if not ok:
            return None, 0.0, None, evidence, [], page
        ok.sort(key=lambda t: (-evidence[t]["points"], not evidence[t]["id_number"]))
        doc_type = ok[0]
        return doc_type, min(0.99, evidence[doc_type]["points"] / 6), None, evidence, [], page

    # ---------------- OCR: Aadhaar number repair ----------------
    def ocr_field(self, img, det, field):
        best = super().ocr_field(img, det, field)
        if field in ("pan_number", "dl_number", "aadhaar_number", "vid") and best["valid"]:
            # ID numbers: the value most OCR passes agree on wins. The best-scored pass alone can be a
            # misread ('1' read as 'T' -> '7') when junk text on a tight crop lowers the other passes' score.
            votes = {}
            for p in best.get("all_passes", []):
                if p["valid"] and p["value"]:
                    votes.setdefault(p["value"], []).append(p["ocr_confidence"])
            if votes:
                top = max(votes, key=lambda v: (len(votes[v]), sum(votes[v])))
                if top != best["value"] and len(votes[top]) > len(votes.get(best["value"], [])):
                    best = dict(best, value=top, corrections=list(best["corrections"]) +
                                [f"value agreed by {len(votes[top])} of {len(best['all_passes'])} OCR passes"])
        if field == "aadhaar_number" and best["valid"] and not (best.get("extra") or {}).get("masked") \
                and not self._clean_12(best["raw_text"], best["value"]):
            # e.g. "6126 | 51457 | 1092": 13 digits read, a 12-digit window passed the checksum by chance.
            # Keep it, but it can only match or go to review, never prove a mismatch.
            best = dict(best, ocr_confidence=min(best["ocr_confidence"], REPAIRED_MAX_CONF),
                        corrections=list(best["corrections"]) + ["digit groups were not 4+4+4; value uncertain"])
        if field != "aadhaar_number" or best["valid"]:
            return best
        raws = [p["raw_text"] for p in best.get("all_passes", [])]
        # (b) 8-11 digits: the box probably cut a group off; read a wider box
        n = len(re.sub(r"\D", "", best["value"] or ""))
        if 6 <= n < 12:
            x1, y1, x2, y2 = det["bbox"]
            bw = x2 - x1
            wide = [max(0.0, x1 - WIDEN_LEFT * bw), y1, min(float(img.shape[1]), x2 + WIDEN_RIGHT * bw), y2]
            r = super().ocr_field(img, {"bbox": wide}, field)
            if r["valid"]:
                r["corrections"] = list(r["corrections"]) + ["re-read from a wider box"]
                return r
            raws += [p["raw_text"] for p in r.get("all_passes", [])]
        # (c) exactly one unclear digit: the checksum gives it; flagged so it needs review
        fixed = repair_aadhaar(raws)
        if fixed:
            return dict(best, value=fixed, valid=True, errors=[], **{"pass": "checksum repair"},
                        corrections=list(best["corrections"]) + ["1 unclear digit repaired with the Aadhaar checksum"],
                        ocr_confidence=min(best["ocr_confidence"], REPAIRED_MAX_CONF),
                        extra=dict(best.get("extra") or {}, repaired=True), score=best["score"] + 0.5)
        return best

    @staticmethod
    def _clean_12(raw, value):
        """True when the value was read as exactly 12 digits (digit runs in the raw text that make it up)."""
        runs = [re.sub(r"\D", "", _digitize(t)) for t in re.split(r"[\s|:]+", raw or "")]
        runs = [r for r in runs if r]
        for i in range(len(runs)):
            s = ""
            for j in range(i, len(runs)):
                s += runs[j]
                if len(s) >= 12:
                    if s == value:
                        return True
                    break
        return False

    @staticmethod
    def verify(form, extracted, doc_type, expected_doc_type=None, context=None):
        """verification.py's verify(); a checksum-repaired ID number can never give a silent VERIFIED."""
        out = V.IDCardVerifier.verify(form, extracted, doc_type, expected_doc_type, context)
        for f, row in out["fields"].items():
            e = extracted.get(f) or {}
            if (e.get("extra") or {}).get("repaired") and row["status"] == "MATCH":
                row["status"] = "PARTIAL"
                row["note"] = (row["note"] + "; " if row["note"] else "") + \
                    "one unclear digit was repaired with the checksum; needs manual review"
                if out["decision"] == "VERIFIED":
                    out["decision"] = "NEEDS_REVIEW"
                    out["issues"].append(f"{V.FIELD_LABELS[f]}: one digit was unclear on the image and was "
                                         "repaired with the checksum; please confirm manually.")
                out["summary"] = {s: sum(1 for r in out["fields"].values() if r["status"] == s)
                                  for s in {r["status"] for r in out["fields"].values()}}
        return out

    # ---------------- pipeline ----------------
    def _locate(self, src, auto_orient):
        """Cards on the image; when none are found on an upright image, also try 90/180/270 (cheap)."""
        boxes = [b for b in self.locate_cards(src) if b["confidence"] >= LOCATOR_CROP_CONF]
        if boxes or not auto_orient or self.locator is None:
            return src, boxes, 0
        for k in (90, 270, 180):
            im = self._rot90(src, k)
            b = [b for b in self.locate_cards(im) if b["confidence"] >= LOCATOR_CROP_CONF]
            if b:
                return im, b, k
        return src, [], 0

    def _process_image(self, img, form, expected_doc_type, auto_orient, manual_rotation, text_lines=None,
                       region_renderer=None):
        t0 = datetime.now()
        src = self._rot90(img, int(manual_rotation) % 360) if manual_rotation else img
        src, boxes, loc_rot = self._locate(src, auto_orient)
        H, W = src.shape[:2]
        quality = self.quality_checks(src)
        info = {"enabled": self.locator is not None, "pipeline": "locator first",
                "rotation_for_locator": loc_rot, "boxes": [
                    dict(b, area_share=round((b["bbox"][2] - b["bbox"][0]) * (b["bbox"][3] - b["bbox"][1]) / (W * H), 3))
                    for b in boxes[:MAX_CARDS]]}
        if self.locator is not None:
            info["weights"] = os.path.relpath(self.locator_path, BASE_DIR)

        # 1. one view per located card; the whole image when nothing was located or the card fills it
        views = []
        tight = [b for b in info["boxes"] if b["area_share"] > TIGHT_CARD_AREA]
        if not info["boxes"] or tight:
            hint = tight[0] if tight else None
            views.append({"id": 0, "box": hint, "whole": True,
                          "meta": {"offset": [0, 0], "crop_size": [W, H], "source": "whole image", "scale": 1.0,
                                   "low_res": False}, "crop": src})
            info["used"] = "whole image (" + ("card fills the image" if tight else "no card located") + ")"
        else:
            renderer = region_renderer if not manual_rotation and not loc_rot else None
            for i, b in enumerate(info["boxes"]):
                crop, meta = self._crop_card(src, b["bbox"], renderer)
                if crop is not None:
                    views.append({"id": i, "box": b, "whole": False, "meta": meta, "crop": crop})
            info["used"] = f"{len(views)} located card crop(s)"

        # 2-5. read each card: upright -> fields -> OCR -> card type (locator class as support)
        for v in views:
            b = v["box"]
            self._tl.hint = {"type": LOCATOR_TYPE.get(b["class"]), "confidence": b["confidence"]} if b else None
            try:
                rep, cimg, internal = self._process_view(v["crop"], form, expected_doc_type, auto_orient, 0,
                                                         text_lines, low_res=v["meta"]["low_res"])
            finally:
                self._tl.hint = None
            internal["view"] = "whole image" if v["whole"] else f"card {v['id'] + 1} crop"
            v.update(report=rep, img=cimg, int=internal)

        cards = [{"card": v["id"] + 1, "locator_class": (v["box"] or {}).get("class"),
                  "locator_confidence": (v["box"] or {}).get("confidence"), "bbox": (v["box"] or {}).get("bbox"),
                  "view": v["int"]["view"], "type": v["int"]["doc_type"] or "none",
                  "decision": (v["report"].get("verification") or {}).get("decision")} for v in views]

        if len(views) == 1 and views[0]["whole"]:
            report = views[0]["report"]
            report["locator"], report["cards"], report["pipeline"] = info, cards, "verification_2"
            report["processing_time_sec"] = (datetime.now() - t0).total_seconds()
            return to_native(report), views[0]["img"]

        # 6. pick / merge: all cards of one person are merged (Aadhaar front + back); two different
        #    credible ID numbers = two documents, each read alone; the claimed type wins.
        def cred_id(internal):
            t = internal["doc_type"]
            e = (internal["extracted"].get(ID_FIELD[t]) or {}) if t else {}
            if e.get("valid") and len(e.get("corrections", [])) <= 2 and (e.get("ocr_confidence") or 0) >= 0.4:
                return t, e["value"]
            return None

        ids = {cred_id(v["int"]) for v in views} - {None}
        groups = [views] if len(ids) <= 1 else \
            [[v for v in views if cred_id(v["int"]) == idv] for idv in sorted(ids)]
        scored = []
        for vs in groups:
            if not vs:
                continue
            idv = cred_id(vs[0]["int"]) if len(ids) > 1 else None
            name = "located card(s) " + ", ".join(str(v["id"] + 1) for v in vs) + \
                (f" ({DOC_LABELS[idv[0]]} {idv[1]})" if idv else "")
            merged = self._merge_members([("crop", v["report"], v["int"]) for v in vs], form, expected_doc_type)
            if merged is not None:
                scored.append((self._candidate_rank(merged, expected_doc_type, False),
                               {"name": name, "views": vs}, merged))
        rank, best, merged = max(scored, key=lambda s: s[0])
        base = dict(best["views"][0]["report"])
        base["image"] = {k: v for k, v in quality.items() if k != "warnings"} | {
            "rotation_applied": loc_rot, "manual_rotation": int(manual_rotation)}
        base["warnings"] = list(quality["warnings"]) + [
            w for v in best["views"] for w in v["report"]["warnings"] if w not in quality["warnings"]
            and not w.startswith(("Image looks blurry", "Low resolution", "Image is too dark", "Image is over"))]
        report = self._report_from_crops(base, best, merged, src, manual_rotation)
        report["warnings"] = list(dict.fromkeys(report["warnings"]))
        info["chosen"] = best["name"]
        info["candidates"] = [{"name": c["name"], "document": DOC_LABELS[m["doc_type"] or "none"],
                               "decision": (m["verification"] or {}).get("decision")} for _, c, m in scored]
        report["locator"], report["cards"], report["pipeline"] = info, cards, "verification_2"
        report["processing_time_sec"] = (datetime.now() - t0).total_seconds()
        return to_native(report), src


# --------------------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------------------
def main(argv=None):
    p = argparse.ArgumentParser(description="Locator-first ID card verification (verification_2).")
    p.add_argument("--image", required=True, help="card image or PDF")
    p.add_argument("--pdf-password")
    p.add_argument("--page", type=int)
    p.add_argument("--form", help="JSON string with the form values")
    p.add_argument("--form-file", help="JSON file with the form values")
    p.add_argument("--doc-type", choices=["aadhaar", "pan", "dl", "none"])
    p.add_argument("--field-model", choices=list(FIELD_MODELS), default=DEFAULT_FIELD_MODEL)
    p.add_argument("--weights", help="field model path (overrides --field-model)")
    p.add_argument("--conf", type=float, default=0.35)
    p.add_argument("--cpu", action="store_true")
    p.add_argument("--no-auto-orient", action="store_true")
    p.add_argument("--rotate", type=int, default=0, choices=[0, 90, 180, 270])
    p.add_argument("--out")
    p.add_argument("--annotated")
    a = p.parse_args(argv)
    form = None
    if a.form_file:
        with open(a.form_file, encoding="utf-8") as f:
            form = json.load(f)
    elif a.form:
        form = json.loads(a.form)
    v = IDCardVerifier(a.weights, conf=a.conf, gpu=False if a.cpu else None, field_model=a.field_model)
    try:
        report, img_used = v.process(a.image, form, a.doc_type, auto_orient=not a.no_auto_orient,
                                     manual_rotation=a.rotate, pdf_password=a.pdf_password, pdf_page=a.page)
    except ValueError as exc:
        sys.exit(f"error: {exc}")
    text = json.dumps(report, indent=2, ensure_ascii=False)
    if a.out:
        with open(a.out, "w", encoding="utf-8") as f:
            f.write(text)
    else:
        print(text)
    if a.annotated:
        cv2.imwrite(a.annotated, IDCardVerifier.annotate(img_used, report))


if __name__ == "__main__":
    main()

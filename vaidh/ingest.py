"""Task 1: native text / OCR, rule-based entities, and a versioned document registry."""
import json, re, shutil, unicodedata
from pathlib import Path
import pypdfium2 as pdfium
from .config import ROOT, DATA, ART, sha256, write_json, StepError, log_event

LANG = {"en": "eng", "hi": "hin"}

def native_text(path, page):
    return pdfium.PdfDocument(str(path))[page - 1].get_textpage().get_text_range().replace("\r\n", "\n").replace("\r", "\n")

def ocr_text(path, page, lang):
    import pytesseract
    win = Path(r"C:\Program Files\Tesseract-OCR\tesseract.exe")      # default Windows install location
    if win.exists():
        pytesseract.pytesseract.tesseract_cmd = str(win)
    img = pdfium.PdfDocument(str(path))[page - 1].render(scale=300 / 72).to_pil()
    try:
        return pytesseract.image_to_string(img, lang=LANG[lang])
    except pytesseract.TesseractError as e:
        raise StepError("ocr", f"Tesseract failed (is the '{LANG[lang]}' language pack installed?): {e}")
    except pytesseract.TesseractNotFoundError:
        raise StepError("ocr", "Tesseract is not installed; image-only pages cannot be read")

def corruption(text, lang):
    """Share of broken words. Hindi: a vowel sign or virama cannot begin a word (broken PDF font map)."""
    words = text.split()
    if not words:
        return 1.0
    if lang == "hi":
        bad = sum(1 for w in words if "\u093e" <= w[0] <= "\u094d") + sum(1 for w in words if re.search("ि(?![\u0915-\u0939\u0958-\u095f])", w))
    else:
        bad = sum(1 for w in words if "\ufffd" in w or any(unicodedata.category(c) == "Co" for c in w))
    return bad / len(words)

def extract_page(path, page=1, lang="en"):
    try:
        text = native_text(path, page)
    except Exception as e:
        raise StepError("open_pdf", f"Cannot read {Path(path).name} page {page}: unreadable or damaged file ({type(e).__name__})")
    bad = corruption(text, lang)
    if len(text.split()) >= 5 and bad < 0.02:
        return {"text": text, "method": "native", "corruption": round(bad, 3)}
    reason = "no selectable text" if len(text.split()) < 5 else f"native text corrupted ({bad:.0%} broken words)"
    return {"text": ocr_text(path, page, lang), "method": "ocr", "reason": reason, "corruption": round(bad, 3)}

MONTH = "January|February|March|April|May|June|July|August|September|October|November|December"
PATTERNS = [
    ("AMOUNT", r"(?:INR|Rs\.?|₹)\s?\d[\d,]*(?:\.\d+)?(?:/-)?|\d[\d,]*\s?रुपये"),
    ("DATE", rf"\b\d{{1,2}}(?:st|nd|rd|th)?\s+(?:{MONTH}),?\s+\d{{4}}\b|\b\d{{4}}-\d{{2}}-\d{{2}}\b|\b\d{{1,2}}[./-]\d{{1,2}}[./-]\d{{4}}\b"),
    ("LAW_REF", r"(?:[Ss]ections?|धारा)\s+\d+[A-Z]?|(?:[A-Z][a-z]+\s+){0,3}(?:and\s+)?(?:[A-Z][a-z]+\s+)?Act,\s*\d{4}|अधिनियम"),
    ("REFERENCE_ID", r"\b(?:INV|PO|TXN|OCR)-[A-Z0-9]+(?:-\d+)*\b"),
    ("ORGANISATION", r"\b[A-Z][a-z]+ (?:Components|Assemblies|Trading|Devices|Limited|Ltd\.?|Corporation)\b"),
]

def entities(text):
    out = []
    for label, pat in PATTERNS:
        for m in re.finditer(pat, text):
            if not any(m.start() < e["end"] and m.end() > e["start"] for e in out):
                out.append({"label": label, "text": m.group().strip(), "start": m.start(), "end": m.start() + len(m.group().rstrip())})
    return sorted(out, key=lambda e: e["start"])

# ---------- registry: identity, ownership and versions ----------
REG = ART / "registry.json"

def load_registry():
    return json.loads(REG.read_text(encoding="utf-8")) if REG.exists() else {"documents": {}, "current": {}}

def version_key(v):
    return int(v.lstrip("v") or 0) if v.lstrip("v").isdigit() else 0

def import_file(path, matter_id, filename=None, lang="en", pages=None, doc_id=None):
    """matter_id is 'public', 'matter-a' or 'matter-b'. Returns (decision, document_id, version_id)."""
    path = Path(path); name = filename or path.name
    raw = path.read_bytes(); digest = sha256(raw)
    reg = load_registry()
    for did, d in reg["documents"].items():                       # identical bytes in the same scope = alias
        if d["matter_id"] == matter_id:
            for v, info in d["versions"].items():
                if info["sha256"] == digest:
                    if name not in info["aliases"]:
                        info["aliases"].append(name); write_json(REG, reg)
                    return "identical_content", did, v
    if not raw.startswith(b"%PDF"):
        raise StepError("open_pdf", f"{name} is not a readable PDF")
    try:
        n_pages = len(pdfium.PdfDocument(raw))
    except Exception as e:
        raise StepError("open_pdf", f"{name} is damaged and cannot be opened ({type(e).__name__})")
    extracted = {str(p): extract_page(path, p, lang) for p in (pages or range(1, n_pages + 1))}
    stem = re.sub(r"[_ -]?v\d+$", "", Path(name).stem)
    did = doc_id or f"{matter_id}-{stem}"
    doc = reg["documents"].get(did)
    decision = "corrected_copy" if doc else "new_document"
    doc = doc or {"matter_id": matter_id, "name": stem, "versions": {}}
    m = re.search(r"v(\d+)$", Path(name).stem)
    version = f"v{m.group(1)}" if m and f"v{m.group(1)}" not in doc["versions"] else f"v{len(doc['versions']) + 1}"
    store = ART / "files" / matter_id                               # originals are never overwritten
    store.mkdir(parents=True, exist_ok=True)
    stored = store / f"{digest[:16]}.pdf"
    shutil.copyfile(path, stored)
    doc["versions"][version] = {"sha256": digest, "path": str(stored.relative_to(ROOT)), "aliases": [name], "pages": extracted, "lang": lang}
    reg["documents"][did] = doc
    write_json(REG, reg)
    log_event("import", decision, f"{matter_id} {version} sha={digest[:12]}")
    return decision, did, version

def reset_demo():
    """Rebuild the registry from the supplied files; the corrected reply is registered but v1 is current."""
    REG.unlink(missing_ok=True)
    shutil.rmtree(ART / "files", ignore_errors=True)
    shutil.rmtree(ART / "cache", ignore_errors=True)
    for f in ("petition", "response_v1", "response_v2"):
        import_file(DATA / "matters" / "matter-a" / f"{f}.pdf", "matter-a")
    for f in ("private_note", "response"):
        import_file(DATA / "matters" / "matter-b" / f"{f}.pdf", "matter-b")
    req = json.loads((DATA / "required_inputs.json").read_text(encoding="utf-8"))
    dup = None
    try:                                    # OCR samples need Tesseract; client files do not
        for s in req["pdf_processing_samples"]:
            import_file(ROOT / s["path"], "public", lang=s["language"], pages=s["pages"], doc_id=Path(s["path"]).stem)
        dup = import_file(ROOT / req["duplicate_check"]["alias"], "public", lang="hi")
    except StepError as e:
        log_event("demo_samples", "skipped", e.message)
    reg = load_registry()
    reg["current"] = {"matter-a": {"matter-a-response": "v1"}, "matter-b": {}}
    write_json(REG, reg)
    return dup

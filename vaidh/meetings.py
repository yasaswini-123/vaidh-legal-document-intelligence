"""Task 4 part 2: contextual 12-role classifier (fine-tuned MiniLM) and source-linked minutes."""
import functools, hashlib, json, re
import numpy as np, torch
from safetensors.torch import load_file
from .config import DATA, MODELS, ART, StepError, read_jsonl, write_json
from .encoder import load_bert, load_tokenizer, embed

LABELS = [l["name"] for l in sorted(json.loads((DATA / "meetings" / "label_schema.json").read_text(encoding="utf-8"))["labels"], key=lambda x: x["id"])]
MAX_LEN = 128

class RoleModel(torch.nn.Module):
    def __init__(self, seed=13):
        super().__init__()
        self.bert = load_bert()
        torch.manual_seed(seed)                       # the initial baseline is exactly this random head
        self.head = torch.nn.Linear(self.bert.config.hidden_size, len(LABELS))
    def forward(self, ids, mask, types):
        h = self.bert(input_ids=ids, attention_mask=mask, token_type_ids=types).last_hidden_state
        return self.head(h[:, 0])

def model_inputs(spans):
    """Target = speaker + span. Context = previous two spans, then the next one. No labels or metadata."""
    out = []
    for i, s in enumerate(spans):
        ctx = [f'{p["speaker"]}: {p["text"]}' for p in spans[max(0, i - 2):i]]
        nxt = f' | next {spans[i+1]["speaker"]}: {spans[i+1]["text"]}' if i + 1 < len(spans) else ""
        same = "same speaker" if i and spans[i - 1]["speaker"] == s["speaker"] else "new speaker"
        out.append((f'{s["speaker"]}: {s["text"]}', f'{same} | before {" / ".join(ctx)}{nxt}'))
    return out

def batch(tok, pairs):
    enc = tok.encode_batch(pairs)
    return (torch.tensor([e.ids for e in enc]), torch.tensor([e.attention_mask for e in enc]),
            torch.tensor([e.type_ids for e in enc]))

def predict(model, spans, batch_size=32):
    tok = load_tokenizer(MAX_LEN); pairs = model_inputs(spans); probs = []
    model.eval()
    with torch.inference_mode():
        for s in range(0, len(pairs), batch_size):
            probs.append(model(*batch(tok, pairs[s:s + batch_size])).softmax(-1))
    p = torch.cat(probs)
    return [LABELS[i] for i in p.argmax(1)], p.max(1).values.tolist()

@functools.lru_cache(maxsize=1)
def load_finetuned():
    path = MODELS / "meeting" / "finetuned.fp16.safetensors"
    if not path.exists():
        raise StepError("load_meeting_model", "Meeting model missing. Run: python scripts/train_meeting.py")
    m = RoleModel()
    m.load_state_dict({k: v.float() for k, v in load_file(str(path)).items()})
    return m.eval()

def spans_for(source_file):
    """Supplied boundaries only; labels are deliberately dropped."""
    for split in ("train", "dev", "public_eval"):
        for r in read_jsonl(DATA / "meetings" / f"{split}.jsonl"):
            if r["source_file"] == source_file:
                return r, [{k: s[k] for k in ("span_id", "turn_id", "speaker", "text", "offset_start", "offset_end")} for s in r["spans"]]
    raise StepError("load_meeting", "Meeting not found")

def meetings_for(matter_id):
    return [m for m in read_jsonl(DATA / "meetings" / "meeting_manifest.jsonl") if m.get("matter_id") == matter_id]

# ---------- minutes ----------
DATE = r"\d{1,2} (?:January|February|March|April|May|June|July|August|September|October|November|December) \d{4}"
CHANGE = re.compile(r"\b(cancel|instead|no longer|revis|withdraw|replac|rather than|not agreed|supersed|postpone|move[ds]? )", re.I)
UNASSIGNED = re.compile(r"not assigned|no one|someone|unassigned|not agreed (?:a |on a )?(?:person|owner)", re.I)
NO_DEADLINE = re.compile(r"(?:not|no) (?:set|agreed|assigned)[^.]{0,40}deadline|deadline[^.]{0,20}not", re.I)
# A later decision can reject an earlier suggestion ("we have not agreed to send ...").
REJECT = re.compile(r"\bnot agreed to\b|\bno one is authori[sz]ed\b|\bnot (?:authori[sz]ed|approved) to\b", re.I)
FILLER = {"the", "and", "that", "this", "with", "have", "not", "one", "for", "from", "will", "could", "agreed"}
RULES_VERSION = "2"                     # part of the cache key, so old saved minutes are rebuilt

def content_words(text):
    return {w for w in re.findall(r"[a-z]{3,}", text.lower()) if w not in FILLER}

SECTIONS = [("Decisions", "DECISION"), ("Actions", "ACTION_ITEM"), ("Proposals (not agreed, not active tasks)", "RECOMMENDATION"),
            ("Relevant statements", "FACT"), ("Documents and evidence status", "DOCUMENT_STATUS"), ("Risks", "RISK"),
            ("Open questions", "OPEN_QUESTION"), ("Dates: deadlines", "DEADLINE"), ("Dates: scheduled events", "SCHEDULED_EVENT"),
            ("Legal references", "LEGAL_REFERENCE"), ("Legal interpretations", "LEGAL_INTERPRETATION")]

def build_minutes(spans, roles, conf, names):
    items = [{**s, "role": r, "confidence": round(c, 2)} for s, r, c in zip(spans, roles, conf)]
    turns = {}
    for it in items:
        turns.setdefault(it["turn_id"], []).append(it)
    for it in items:
        if it["role"] != "ACTION_ITEM":
            continue
        turn = turns[it["turn_id"]]; after = turn[turn.index(it) + 1:turn.index(it) + 3]
        text = it["text"]; owner = "not stated"
        called = next((n for n in names if re.match(rf"\s*{n},", text) or re.search(rf"\b{n} (?:will|to) ", text)), None)
        if called:
            owner = called
        elif re.search(r"\bI(?:'ll|’ll| will| accept| shall| can take)\b", text):
            owner = it["speaker"]
        elif re.search(r"\bplease\b", text, re.I):
            owner = next((n for n in names if re.search(rf"\b{n}\b", text)), "not stated")
        context = " ".join(x["text"] for x in [it] + after)
        if UNASSIGNED.search(context):
            owner = "not stated"
        d = re.search(rf"\b(?:by|before|until|on or before) ({DATE}|(?:next )?(?:Monday|Tuesday|Wednesday|Thursday|Friday))", text)
        if not d:
            for x in after:
                if x["role"] == "DEADLINE":
                    d = re.search(rf"({DATE}|(?:Monday|Tuesday|Wednesday|Thursday|Friday))", x["text"])
                    break
        it["owner"], it["deadline"] = owner, "not stated" if not d or NO_DEADLINE.search(context) else d.group(1)
    live = [i for i in items if i["role"] in ("DECISION", "ACTION_ITEM")]
    if live:
        V = embed([i["text"] for i in items]); pos = {i["span_id"]: n for n, i in enumerate(items)}
        for later in items:                     # later context may revise or cancel earlier work
            if later["role"] in ("DECISION", "ACTION_ITEM") and CHANGE.search(later["text"]):
                earlier = [e for e in items[:pos[later["span_id"]]] if e["role"] in ("DECISION", "ACTION_ITEM", "RECOMMENDATION")]
                if earlier:
                    sims = [float(V[pos[e["span_id"]]] @ V[pos[later["span_id"]]]) for e in earlier]
                    j = int(np.argmax(sims))
                    if sims[j] >= 0.55:
                        earlier[j]["revised_by"] = {"span_id": later["span_id"], "text": later["text"]}
    for n, later in enumerate(items):
        if later["role"] == "DECISION" and REJECT.search(later["text"]):
            proposals = [e for e in items[:n] if e["role"] == "RECOMMENDATION"]
            if proposals:
                best = max(proposals, key=lambda e: len(content_words(e["text"]) & content_words(later["text"])))
                if len(content_words(best["text"]) & content_words(later["text"])) >= 2:
                    best["revised_by"] = {"span_id": later["span_id"], "text": later["text"]}
    return {"sections": {title: [i for i in items if i["role"] == role] for title, role in SECTIONS}, "all": items}

def minutes(matter_id, meeting_id, use_cache=True):
    """Client-scoped: the meeting must belong to the matter, and the cache lives in that matter's folder."""
    rec = next((m for m in meetings_for(matter_id) if m["document_id"] == meeting_id), None)
    if rec is None:
        raise StepError("access_control", "This meeting does not belong to the selected client folder")
    weights = MODELS / "meeting" / "finetuned.fp16.safetensors"
    row, spans = spans_for(rec["path"])
    key = hashlib.sha256(f"{row['source_sha256']}:{weights.stat().st_mtime_ns if weights.exists() else 0}:{RULES_VERSION}".encode()).hexdigest()[:16]
    cache = ART / "cache" / matter_id / f"minutes-{key}.json"
    if use_cache and cache.exists():
        return json.loads(cache.read_text(encoding="utf-8"))
    roles, conf = predict(load_finetuned(), spans)
    names = sorted({s["speaker"] for s in spans})
    out = {"meeting_id": meeting_id, "source_file": row["source_file"], "meeting_date": row["meeting_date"], **build_minutes(spans, roles, conf, names)}
    write_json(cache, out)
    return out
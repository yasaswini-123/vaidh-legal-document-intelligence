"""Client isolation: every private read goes through these functions with the selected matter."""
from .config import ROOT, StepError, write_json
from .ingest import load_registry, version_key, REG

MATTERS = ("matter-a", "matter-b")

def visible_documents(matter_id):
    return {k: d for k, d in load_registry()["documents"].items() if d["matter_id"] in (matter_id, "public")}

def get_version(matter_id, document_id, version_id):
    doc = visible_documents(matter_id).get(document_id)
    if not doc or version_id not in doc["versions"]:
        raise StepError("access_control", "Source not available in the selected client folder")
    return doc["versions"][version_id]

def current_version(matter_id, document_id):
    cur = load_registry()["current"].get(matter_id, {}).get(document_id)
    return cur or max(visible_documents(matter_id)[document_id]["versions"], key=version_key)

def set_current(matter_id, document_id, version_id):
    get_version(matter_id, document_id, version_id)
    reg = load_registry()
    reg["current"].setdefault(matter_id, {})[document_id] = version_id
    write_json(REG, reg)

def open_citation(matter_id, c):
    """A citation is pinned to document + version + page + offsets, so old links keep working."""
    info = get_version(matter_id, c["document_id"], c["version_id"])
    text = info["pages"][str(c.get("page", 1))]["text"]
    versions = visible_documents(matter_id)[c["document_id"]]["versions"]
    newer = [v for v in versions if version_key(v) > version_key(c["version_id"])]
    return {"text": text, "start": c["offset_start"], "end": c["offset_end"], "quote": text[c["offset_start"]:c["offset_end"]],
            "path": ROOT / info["path"], "newer_versions": newer}

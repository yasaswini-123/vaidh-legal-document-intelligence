"""Paths and shared helpers. Every path is relative to the project root."""
import json, hashlib, time, traceback
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
MODELS = ROOT / "models"
ART = ROOT / "artifacts"      # indexes and registry (rebuildable)
RESULTS = ROOT / "results"
LOGS = ROOT / "logs"
TRAINING = ROOT / "training"

def read_jsonl(p):
    with open(p, encoding="utf-8") as f:
        return [json.loads(l) for l in f if l.strip()]

def write_json(p, obj):
    Path(p).parent.mkdir(parents=True, exist_ok=True)
    Path(p).write_text(json.dumps(obj, ensure_ascii=False, indent=1), encoding="utf-8")

def sha256(b):
    return hashlib.sha256(b).hexdigest()

def log_event(step, status, detail=""):
    """Diagnostic log (Task 5): which step ran or failed. Never log private document text."""
    LOGS.mkdir(exist_ok=True)
    rec = {"time": time.strftime("%Y-%m-%dT%H:%M:%S"), "step": step, "status": status, "detail": str(detail)[:500]}
    with open(LOGS / "diagnostics.jsonl", "a", encoding="utf-8") as f:
        f.write(json.dumps(rec) + "\n")
    return rec

class StepError(Exception):
    """A failure that names the step, so the UI can explain it."""
    def __init__(self, step, message):
        super().__init__(message)
        self.step, self.message = step, message
        log_event(step, "error", message)

BASE_URL = "https://registry.npmjs.org/@lat.md/embed-minilm-fp16/-/embed-minilm-fp16-0.1.1.tgz"
BASE_SHA = "6638f625a0a60bdaa1e34c5fee0a17c705f13b98b43a7973e9d366106a55273d"

def prepare_models():
    """First run only: download the pretrained encoder, then rebuild the fine-tuned meeting model from it."""
    base = MODELS / "minilm" / "model.fp16.safetensors"
    if not base.exists():
        import io, tarfile, urllib.request
        print("Downloading the pretrained model once (about 40 MB)...", flush=True)
        try:
            with urllib.request.urlopen(BASE_URL, timeout=300) as r:
                tgz = r.read()
            blob = tarfile.open(fileobj=io.BytesIO(tgz)).extractfile("package/model/model.fp16.safetensors").read()
        except Exception as e:
            raise StepError("download_model", f"Could not download the model. Check your internet connection. ({e})")
        if sha256(blob) != BASE_SHA:
            raise StepError("download_model", "Downloaded model does not match the expected file")
        base.write_bytes(blob)
    tuned = MODELS / "meeting" / "finetuned.fp16.safetensors"
    delta = MODELS / "meeting" / "finetuned_delta.npz"
    if not tuned.exists() and delta.exists():
        import numpy as np, torch
        from safetensors.torch import load_file, save_file
        weights = {k.removeprefix("bert."): v.float().numpy() for k, v in load_file(str(base)).items()}
        z, out = np.load(delta), {}
        for key in z.files:
            kind, name = key.split("|", 1)
            if kind == "raw":
                out[name] = torch.from_numpy(z[key].copy())
            elif kind == "q":
                q, s = z[key], z["s|" + name]
                d = (q.reshape(s.shape[0], -1) * s).reshape(q.shape)
                out[name] = torch.from_numpy(np.ascontiguousarray((weights[name.removeprefix("bert.")] + d).astype(np.float16)))
        save_file(out, str(tuned))

prepare_models()

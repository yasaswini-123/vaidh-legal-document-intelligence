"""Fine-tune MiniLM on 80 train meetings; pick the epoch on 10 dev meetings; evaluate both on public_eval."""
import sys, json, time, random; sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parents[1]))
import numpy as np, torch
from safetensors.torch import save_file
from sklearn.metrics import precision_recall_fscore_support
from vaidh.config import DATA, MODELS, RESULTS, read_jsonl, write_json
from vaidh.encoder import load_tokenizer
from vaidh.meetings import RoleModel, LABELS, MAX_LEN, model_inputs, batch, predict

SEED, EPOCHS, BS, LR = 13, 4, 32, 6e-5
random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED)
load = lambda s: read_jsonl(DATA / "meetings" / f"{s}.jsonl")
ex = {s: load(s) for s in ("train", "dev", "public_eval")}
assert all(r["source_file"] != "data/meetings/client_a_meeting.txt" for r in ex["train"] + ex["dev"])

def evaluate(model, rows):
    gold, pred, records = [], [], []
    for r in rows:
        roles, conf = predict(model, r["spans"])          # predict() reads only speaker and text
        for s, p, c in zip(r["spans"], roles, conf):
            gold.append(s["label"]); pred.append(p)
            records.append({"meeting_id": r["meeting_id"], "span_id": s["span_id"], "text": s["text"], "gold": s["label"], "pred": p, "confidence": round(c, 3)})
    P, R, F, N = precision_recall_fscore_support(gold, pred, labels=LABELS, zero_division=0)
    table = {l: {"precision": round(float(a), 3), "recall": round(float(b), 3), "f1": round(float(c), 3), "count": int(n)}
             for l, a, b, c, n in zip(LABELS, P, R, F, N)}
    return {"macro_f1": round(float(F.mean()), 4), "per_class": table, "spans": len(gold)}, records

model = RoleModel(SEED)
initial, initial_pred = evaluate(model, ex["public_eval"])
tok = load_tokenizer(MAX_LEN)
data = [(p, LABELS.index(s["label"])) for r in ex["train"] for p, s in zip(model_inputs(r["spans"]), r["spans"])]
steps = EPOCHS * ((len(data) + BS - 1) // BS)
opt = torch.optim.AdamW([{"params": model.bert.parameters(), "lr": LR}, {"params": model.head.parameters(), "lr": 1e-3}], weight_decay=0.01)
sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda t: min((t + 1) / (steps * 0.1), max(0.0, (steps - t) / (steps * 0.9))))
log, best, t0 = [], -1, time.time()
out = MODELS / "meeting"; out.mkdir(parents=True, exist_ok=True)
for ep in range(1, EPOCHS + 1):
    model.train(); random.shuffle(data); total = 0; n = 0
    for s in range(0, len(data), BS):
        chunk = data[s:s + BS]
        ids, mask, types = batch(tok, [p for p, _ in chunk])
        loss = torch.nn.functional.cross_entropy(model(ids, mask, types), torch.tensor([y for _, y in chunk]))
        opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step(); sched.step()
        total += float(loss.detach()); n += 1
    dev, _ = evaluate(model, ex["dev"])
    log.append({"epoch": ep, "train_loss": round(total / n, 4), "dev_macro_f1": dev["macro_f1"], "seconds": round(time.time() - t0)})
    print(log[-1], flush=True)
    if dev["macro_f1"] > best:
        best = dev["macro_f1"]
        save_file({k: v.detach().half().contiguous() for k, v in model.state_dict().items()}, str(out / "finetuned.fp16.safetensors"))

from vaidh.meetings import load_finetuned
tuned = load_finetuned()                                   # score the saved checkpoint, not the in-memory model
final, final_pred = evaluate(tuned, ex["public_eval"])
dev_final, dev_pred = evaluate(tuned, ex["dev"])
write_json(RESULTS / "meeting_results.json", {"settings": {"seed": SEED, "epochs": EPOCHS, "batch": BS, "lr": LR, "max_len": MAX_LEN},
           "log": log, "initial_public_eval": initial, "finetuned_public_eval": final, "finetuned_dev": dev_final})
write_json(RESULTS / "meeting_predictions.json", {"initial_public_eval": initial_pred, "finetuned_public_eval": final_pred, "dev": dev_pred})
print("initial", initial["macro_f1"], "finetuned", final["macro_f1"])

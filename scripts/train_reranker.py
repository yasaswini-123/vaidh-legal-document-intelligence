"""Train pointwise (A) and pairwise (B) scorers. One change only: the training objective.
Settings (L2 strength, epochs) are chosen by validation MRR@5; public questions are never read here."""
import sys, json; sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parents[1]))
import numpy as np, torch
from vaidh.config import TRAINING, MODELS, RESULTS, read_jsonl, write_json
from vaidh.search import Index
from vaidh.rerank import features, NAMES

ix = Index()
rows = read_jsonl(TRAINING / "relevance_pairs.jsonl")
groups = {}
for r in rows:
    groups.setdefault((r["split"], r["question_id"]), []).append(r)
data = {k: (features(ix, g[0]["question"], [ix.by_id[r["passage_id"]] for r in g]), np.array([r["label"] for r in g]), g)
        for k, g in groups.items()}
train = [v for k, v in data.items() if k[0] == "train"]; val = [(k[1], v) for k, v in data.items() if k[0] == "validation"]
Xall = np.vstack([x for x, _, _ in train]); mean, std = Xall.mean(0), Xall.std(0) + 1e-6

def fit(objective, l2, epochs, seed=0):
    torch.manual_seed(seed)
    w = torch.zeros(len(NAMES), requires_grad=True); b = torch.zeros(1, requires_grad=True)
    opt = torch.optim.Adam([w, b], lr=0.05)
    Z = [(torch.tensor((x - mean) / std), torch.tensor(y, dtype=torch.float32)) for x, y, _ in train]
    log = []
    for ep in range(epochs):
        if objective == "pointwise":
            s = torch.cat([z @ w + b for z, _ in Z]); y = torch.cat([y for _, y in Z])
            loss = torch.nn.functional.binary_cross_entropy_with_logits(s, y)
        else:                                  # relevant must outscore irrelevant of the SAME question
            loss = torch.stack([torch.nn.functional.softplus(-((z[y == 1] @ w)[:, None] - (z[y == 0] @ w)[None, :])).mean()
                                for z, y in Z]).mean()
        total = loss + l2 * (w ** 2).sum()
        opt.zero_grad(); total.backward(); opt.step()
        if (ep + 1) % 25 == 0:
            log.append({"epoch": ep + 1, "train_loss": round(float(loss.detach()), 4)})
    return {"weights": w.detach(), "bias": b.detach().squeeze(), "mean": torch.tensor(mean), "std": torch.tensor(std)}, log

def validate(model):
    per, preds = {}, []
    for qid, (x, y, g) in val:
        s = (x - mean) / std @ model["weights"].numpy() + float(model["bias"])
        order = np.argsort(-s, kind="stable")
        first = next((1 / (r + 1) for r, j in enumerate(order[:5]) if y[j]), 0.0)
        ap = np.mean([(y[order[:r + 1]].sum() / (r + 1)) for r, j in enumerate(order) if y[j]])
        per[qid] = {"mrr@5": first, "average_precision": float(ap)}
        preds += [{"question_id": qid, "rank": r + 1, "passage_id": g[j]["passage_id"], "label": int(y[j]), "score": float(s[j])}
                  for r, j in enumerate(order)]
    return (float(np.mean([v["mrr@5"] for v in per.values()])), float(np.mean([v["average_precision"] for v in per.values()]))), per, preds

out = MODELS / "reranker"; out.mkdir(parents=True, exist_ok=True)
report, logs, predictions = {}, {}, {}
for objective, name in (("pointwise", "A_pointwise"), ("pairwise", "B_pairwise")):
    grid = []
    for l2 in (0.001, 0.01, 0.1):
        for epochs in (50, 150, 300):
            m, _ = fit(objective, l2, epochs)
            (mrr, ap), _, _ = validate(m)
            grid.append({"l2": l2, "epochs": epochs, "val_mrr@5": mrr, "val_ap": ap})
    best = max(grid, key=lambda g: (g["val_mrr@5"], g["val_ap"], g["l2"]))   # AP only breaks MRR ties
    model, log = fit(objective, best["l2"], best["epochs"])                    # retrain on all training pairs, then freeze
    torch.save(model, out / f"{name}.pt")
    (mrr, ap), per, preds = validate(model)
    report[name] = {"objective": objective, "chosen": best, "val_mrr@5": mrr, "val_ap": ap, "per_question": per,
                    "weights": dict(zip(NAMES, [round(float(v), 3) for v in model["weights"]])), "grid": grid}
    logs[name], predictions[name] = log, preds
preferred = max(report, key=lambda n: (report[n]["val_mrr@5"], report[n]["val_ap"]))
write_json(out / "selection.json", {"preferred": preferred, "chosen_by": "validation MRR@5 (AP breaks ties)"})
write_json(RESULTS / "reranker_training.json", {"train_questions": len(train), "validation_questions": len(val),
           "train_rows": sum(len(y) for _, y, _ in train), "validation_rows": sum(len(v[1]) for _, v in val),
           "preferred": preferred, "configs": report, "training_log": logs, "validation_predictions": predictions})
print(preferred, {n: (r["val_mrr@5"], round(r["val_ap"], 3), r["chosen"]["l2"], r["chosen"]["epochs"]) for n, r in report.items()})
for n, r in report.items(): print(n, r["weights"])

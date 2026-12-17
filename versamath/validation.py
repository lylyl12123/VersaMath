"""Same-strategy rewrites, five representation checks and temperature calibration."""

import hashlib
from difflib import SequenceMatcher
from statistics import mean

import numpy as np

from .metrics import assignments, similarities, step_similarity, strategy_metrics


def rewrite_pair(rep, item, seed):
    solutions = item["solutions"]
    encoded = f"{seed}::{item['id']}".encode("utf-8")
    anchor = int(hashlib.sha256(encoded).hexdigest(), 16) % len(solutions)
    prompt = rep.prompts["rewrite"].format(question=item["question"],
                                           text=solutions[anchor]["text"].strip())
    rewrite = rep.api.chat(rep.extractor, prompt, ["rewrite", item["id"], seed, anchor],
                           temperature=0.3)
    index = rep.build_index(item)
    key = rep.reference_key(item, rewrite, f"rewrite-{seed}-{anchor}")
    return anchor, rewrite, index, key


def comparison(scores, anchor):
    other = [float(x) for i, x in enumerate(scores[:-1]) if i != anchor]
    baseline = mean(other)
    rewrite = float(scores[-1])
    return {"alternative_mean": baseline, "rewrite": rewrite,
            "win": rewrite > baseline, "alternatives": other}


def validate(rep, item, seed):
    anchor, rewrite, index, rewrite_key = rewrite_pair(rep, item, seed)
    texts = [s["text"].strip() for s in item["solutions"]] + [rewrite]
    normalized = [" ".join(t.split()) for t in texts]
    steps = [rep.summarize(item, t) for t in texts]
    step_vectors = [rep.embed(parts) for parts in steps]

    # For asymmetric comparisons retain pair enumeration order from the source.
    def ordered(compare, values):
        return [compare(values[min(anchor, i)], values[max(anchor, i)])
                for i in range(len(values))]

    def cosine(vectors):
        return similarities(vectors[[anchor]], vectors)[0]

    scores = {
        "difflib": ordered(lambda a, b: SequenceMatcher(None, a, b).ratio(), normalized),
        "full_text": cosine(rep.embed(texts)),
        "summary": cosine(rep.embed(["\n".join(s) for s in steps])),
        "step": ordered(step_similarity, step_vectors),
        "key": cosine(np.vstack((index.vectors, rep.embed([rewrite_key])))),
    }
    return {"id": item["id"], "anchor_index": anchor, "rewrite": rewrite,
            "rewrite_key": rewrite_key, "reference_keys": index.keys,
            "methods": {m: comparison(v, anchor) for m, v in scores.items()}}


def validation_summary(rows):
    results = {}
    for method in rows[0]["methods"]:
        scores = [r["methods"][method] for r in rows]
        wins = sum(s["win"] for s in scores)
        results[method] = {"n": len(scores), "wins": wins, "win_rate": wins / len(scores),
                           "alternative_mean": mean(s["alternative_mean"] for s in scores),
                           "rewrite_mean": mean(s["rewrite"] for s in scores)}
    return results


def calibrate(rep, item, seed, taus):
    anchor, rewrite, index, key = rewrite_pair(rep, item, seed)
    refs = index.vectors
    self_scores = similarities(refs, refs)
    rewrite_scores = similarities(rep.embed([key]), refs)[0]
    sweep = {}
    for tau in taus:
        p = assignments(self_scores, tau)
        q = assignments([rewrite_scores], tau)[0]
        main = strategy_metrics(p)
        pair = strategy_metrics(np.stack((p[anchor], q)))
        sweep[str(tau)] = {
            "anchor_probability": float(q[anchor]),
            "anchor_top1": int(np.argmax(q) == anchor),
            "top3_mass": float(np.sort(q)[-3:].sum()),
            "l1": float(np.abs(p[anchor] - q).sum()),
            "pair_coverage_ratio": pair["coverage_ratio"],
            "pair_dispersion": pair["dispersion"],
            "reference_coverage_ratio": main["coverage_ratio"],
            "reference_dispersion": main["dispersion"],
            "rewrite_distribution": q.tolist(),
        }
    return {"id": item["id"], "anchor_index": anchor, "rewrite": rewrite,
            "rewrite_key": key, "sweep": sweep}


def calibration_summary(rows):
    results = {}
    for tau in rows[0]["sweep"]:
        scores = [r["sweep"][tau] for r in rows]
        summary = {k: mean(s[k] for s in scores) for k in scores[0]
                   if k != "rewrite_distribution"}
        summary["n"] = len(scores)
        for top1, label in [(1, "rank1"), (0, "other")]:
            group = [s for s in scores if s["anchor_top1"] == top1]
            summary[label] = {"n": len(group), "anchor_probability": (
                mean(s["anchor_probability"] for s in group) if group else None)}
        results[tau] = summary
    return results

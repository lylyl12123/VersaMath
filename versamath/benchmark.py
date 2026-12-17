"""Evaluate solver outputs at a fixed sampling budget, then repeat strategy scoring."""

from statistics import mean, stdev

from .answer_verify import compare_answer
from .metrics import assignments, pass_at_k, similarities, strategy_metrics
from .parsing import extract_final_answer


# Display names and the solver IDs recorded in the original response files.
MODELS = {
    "Qwen3-4B": "Qwen3-4B",
    "Llama-3.1-8B": "aihubmix-Llama-3-1-8B-Instruct",
    "Llama-3.1-70B": "llama-3.1-70b",
    "Qwen3-32B": "Qwen/Qwen3-32B",
    "DeepSeek-V3": "DeepSeek-V3",
    "GPT-5-mini": "gpt-5-mini",
    "Grok-4-1-Fast-Reasoning": "grok-4-1-fast-reasoning",
    "Mistral-Large-3": "mistral-large-3",
    "Doubao-Seed-1.8": "doubao-seed-1-8",
    "GLM-5": "glm-5",
}


def evaluate(rep, item, model, args):
    index = rep.build_index(item)
    prompt = rep.prompts[item["question_type"]].format(question=item["question"])
    options = {}
    if args.max_tokens:
        options["max_tokens"] = args.max_tokens
    if model.split("/")[-1].lower() == "qwen3-4b" and not args.provider_thinking:
        options["enable_thinking"] = False
    draws = []
    for sample in range(args.samples):
        response = rep.api.chat(model, prompt, ["solver", item["id"], sample],
                                system=rep.prompts["solver_system"].strip(),
                                temperature=args.temperature, solver=True, **options)
        extraction = extract_final_answer(response)
        pred = extraction["pred"]
        try:
            correct = bool(pred and compare_answer(pred, item["answer"])["correct"])
        except (ValueError, TypeError, ArithmeticError, RecursionError):
            correct = False
        draws.append({"sample": sample, "response": response, "pred": pred,
                      "method": extraction["method"], "correct": correct})

    solved = [draw for draw in draws if draw["correct"]]
    repeats = []
    if solved:
        for repeat in range(args.repeats):
            keys, fallbacks = [], []
            for draw in solved:
                slot = [rep.api.solver_scope, model, item["id"], draw["sample"], repeat]
                key, fallback = rep.response_key(item, draw["response"], slot)
                keys.append(key)
                fallbacks.append(fallback)
            scores = similarities(rep.embed(keys), index.vectors)
            p = assignments(scores, args.tau)
            repeats.append({"repeat": repeat, "keys": keys, "fallbacks": fallbacks,
                            "similarities": scores.tolist(), "assignments": p.tolist(),
                            **strategy_metrics(p)})
    return {"id": item["id"], "model": model, "reference_keys": index.keys, "draws": draws,
            "correct_samples": [d["sample"] for d in solved], "repeats": repeats}


def summarize(rows, args):
    solved = [r for r in rows if r["correct_samples"]]
    passes = {f"pass@{k}": mean(pass_at_k(args.samples, len(r["correct_samples"]), k)
                               for r in rows) for k in range(1, args.samples + 1)}
    runs = []
    for i in range(args.repeats):
        metrics = {k: mean(r["repeats"][i][k] for r in solved) if solved else None
                   for k in ("C", "D", "extra", "EG")}
        runs.append({"repeat": i, **metrics})
    eg = [r["EG"] for r in runs if r["EG"] is not None]
    return {"model": rows[0]["model"], "problems": len(rows), "solved": len(solved),
            **passes, "runs": runs, "EG_mean": mean(eg) if eg else None,
            "EG_sample_sd": stdev(eg) if len(eg) > 1 else None,
            "extra_mean": mean(r["extra"] for r in runs) if solved else None,
            "fallbacks": sum(sum(s["fallbacks"]) for r in solved for s in r["repeats"])}

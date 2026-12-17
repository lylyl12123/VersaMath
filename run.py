"""Run the VersaMath experiments from data/data300.json."""

import argparse
import hashlib
import json
import math
import re
import sys
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from pathlib import Path
from statistics import mean

from dotenv import load_dotenv

from versamath import benchmark, validation
from versamath.api import API, digest, save_json
from versamath.representation import Representations

ROOT = Path(__file__).resolve().parent
OUTPUT = ROOT / "outputs"


def positive_int(value):
    value = int(value)
    if value < 1:
        raise argparse.ArgumentTypeError("Expected a positive integer.")
    return value


def positive_float(value):
    value = float(value)
    if not math.isfinite(value) or value <= 0:
        raise argparse.ArgumentTypeError("Expected a positive, finite value.")
    return value


def arguments():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--limit", type=positive_int, help="Use only the first N problems.")
    common.add_argument("--workers", type=positive_int, default=4, help="Concurrent problems.")
    common.add_argument("--extractor", default="DeepSeek-V3", help="Annotation chat model ID.")
    common.add_argument("--encoder", default="qwen3-embedding-8b", help="Embedding model ID.")
    common.add_argument("--run-id", default="default", help="Use a new value for fresh API draws.")
    for name, description in [("validate", "Compare five matching methods."),
                              ("calibrate", "Sweep strategy matching temperatures.")]:
        command = commands.add_parser(name, parents=[common], help=description)
        command.add_argument("--seed", type=int, default=42, help="Anchor selection seed.")
        if name == "calibrate":
            command.add_argument("--taus", type=positive_float, nargs="+",
                                 default=[0.01, 0.02, 0.025, 0.03, 0.05, 0.1, 0.2])
    bench = commands.add_parser("benchmark", parents=[common], help="Evaluate solver models.")
    group = bench.add_mutually_exclusive_group(required=True)
    group.add_argument("--model", help="Solver API model ID.")
    group.add_argument("--all-models", action="store_true", help="Use ten model IDs in benchmark.py.")
    bench.add_argument("--samples", type=positive_int, default=8)
    bench.add_argument("--repeats", type=positive_int, default=3,
                       help="Rescore the same responses with independent key extraction.")
    bench.add_argument("--tau", type=positive_float, default=0.025)
    bench.add_argument("--temperature", type=float, default=0.7)
    bench.add_argument("--max-tokens", type=int, default=1024,
                       help="Solver generation cap. Use 0 to omit max_tokens.")
    bench.add_argument("--provider-thinking", action="store_true",
                       help="Omit the Qwen3-4B enable_thinking override.")
    args = parser.parse_args()
    if args.command == "benchmark":
        if args.max_tokens < 0 or not math.isfinite(args.temperature) or args.temperature < 0:
            parser.error("max-tokens and temperature must be nonnegative and finite.")
    return args


def load_resources(limit):
    data = (ROOT / "data" / "data300.json").read_bytes()
    items = json.loads(data)
    if not items or len({item["id"] for item in items}) != len(items):
        raise ValueError("Expected a nonempty dataset with unique problem IDs.")
    for x in items:
        if (not re.fullmatch(r"[A-Za-z0-9_-]+", x["id"])
                or x["question_type"] not in {"choice", "judgement", "objective"}
                or not x["question"].strip() or not x["answer"].strip()
                or len(x["solutions"]) < 2 or any(not s["text"].strip() for s in x["solutions"])):
            raise ValueError(f"Invalid problem {x['id']}.")
    prompts = {p.stem: p.read_text(encoding="utf-8") for p in (ROOT / "prompts").glob("*.txt")}
    files = [ROOT / "run.py", ROOT / "requirements.txt", *sorted((ROOT / "versamath").glob("*.py"))]
    version = {"data_sha256": hashlib.sha256(data).hexdigest(), "prompts": digest(prompts),
               "code": digest({p.name: p.read_text(encoding="utf-8") for p in files})}
    return items[:limit], prompts, version


def process(items, operation, directory, workers):
    def one(item):
        try:
            row = operation(item)
            save_json(directory / "problems" / (item["id"] + ".json"), row)
            return row
        except Exception as exc:
            raise RuntimeError(f"{item['id']}: {exc}") from exc

    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = [pool.submit(one, item) for item in items]
        rows = []
        try:
            for i, future in enumerate(futures, 1):
                rows.append(future.result())
                if i == 1 or i % 10 == 0 or i == len(items):
                    print(f"  {i}/{len(items)} problems", flush=True)
        finally:
            for future in futures:
                future.cancel()
    return rows


def run_models(rep, items, directory, args):
    models = benchmark.MODELS if args.all_models else {args.model: args.model}
    reports = {}
    for name, model in models.items():
        print(f"Evaluating {name} ({model})", flush=True)
        target = directory / digest(model)[:12]
        rows = process(items, partial(benchmark.evaluate, rep, model=model, args=args),
                       target, args.workers)
        report = benchmark.summarize(rows, args)
        save_json(target / "summary.json", report)
        reports[name] = report
        print(json.dumps({k: v for k, v in report.items() if k != "runs"}), flush=True)
    result = {"models": reports}
    eligible = [k for k, r in reports.items() if r["EG_mean"] is not None]
    if len(eligible) >= 5:
        top = sorted(eligible, key=lambda k: reports[k]["EG_mean"], reverse=True)[:5]
        result.update(top_five=top, top_five_extra_mean=mean(reports[k]["extra_mean"] for k in top))
    return result


def main():
    args = arguments()
    load_dotenv(ROOT / ".env", override=False)
    items, prompts, version = load_resources(args.limit)
    namespace = {**version, "run_id": args.run_id}
    with API(OUTPUT, namespace, benchmark=args.command == "benchmark") as api:
        rep = Representations(api, prompts, args.extractor, args.encoder)
        config = {"version": version, "options": vars(args), "problems": len(items),
                  "provider_scope": api.scope, "solver_scope": api.solver_scope}
        directory = OUTPUT / args.command / digest(config)[:16]
        print(f"Output: {directory.relative_to(ROOT)}", flush=True)
        save_json(directory / "manifest.json", {**config, "status": "running"})
        if args.command == "benchmark":
            summary = run_models(rep, items, directory, args)
        elif args.command == "validate":
            op = partial(validation.validate, rep, seed=args.seed)
            summary = validation.validation_summary(process(items, op, directory, args.workers))
        else:
            op = partial(validation.calibrate, rep, seed=args.seed, taus=args.taus)
            summary = validation.calibration_summary(process(items, op, directory, args.workers))
        save_json(directory / "summary.json", summary)
        save_json(directory / "manifest.json", {**config, "status": "complete"})
        if args.command != "benchmark":
            print(json.dumps(summary, indent=2))
        print(f"Saved {directory.relative_to(ROOT) / 'summary.json'}")


if __name__ == "__main__":
    try:
        main()
    except (ValueError, RuntimeError, OSError, KeyError) as error:
        sys.exit(f"Experiment stopped: {error}")

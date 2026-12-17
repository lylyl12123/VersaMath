# VersaMath

[中文说明](README.zh-CN.md) · [Dataset](data/data300.json) · [Prompt templates](prompts/)

VersaMath measures how many distinct mathematical strategies a model explores across correct answers to the same problem. The benchmark contains **300 Chinese-language problems and 1,125 worked solutions** across eight topics. Each problem has a standard answer and two to eight references, with a mean of 3.75.

## Quick start

Use Python 3.9–3.12 in a fresh virtual environment. Run the commands from the repository root.

```bash
python -m pip install -r requirements.txt
python -c "from pathlib import Path; p=Path('.env'); p.exists() or p.write_bytes(Path('.env.example').read_bytes())"
```

Create `.env` only once. Set `OPENAI_BASE_URL` to your provider's OpenAI-compatible API root, including the version segment such as `/v1`. Set `OPENAI_API_KEY` to your own API key. You can also set these variables in the shell, which takes precedence over `.env`. Keep `.env` private.

The endpoint must support `/chat/completions` and batched `/embeddings`. The default annotation and embedding models are `DeepSeek-V3` and `qwen3-embedding-8b`. Change them with `--extractor` and `--encoder`. To use a separate chat endpoint for evaluated models, set both `SOLVER_BASE_URL` and `SOLVER_API_KEY`.

**API usage.** These commands send text to the configured services and may incur charges. A full run draws 2,400 solver responses per model, plus annotation and embedding calls. Start with a single problem.

```bash
python run.py benchmark --model DeepSeek-V3 --limit 1 --samples 2 --repeats 1
```

Each command builds the reference representations it needs directly from the JSON file. The console prints the output directory and the path to the final `summary.json`.

## Experiments

### 1. Validate strategy matching

```bash
python run.py validate
```

For each problem, the script deterministically selects one anchor using the problem ID and `--seed` (default 42). It asks the annotation model to rewrite the solution while preserving its approach at temperature 0.3. A method wins if the anchor's similarity to the rewrite **strictly exceeds** its mean similarity to the other references. Each problem contributes one comparison.

| Method | Comparison |
| --- | --- |
| `difflib` | Character sequence matching after whitespace normalization |
| `full_text` | Cosine similarity between full-solution embeddings |
| `summary` | Cosine similarity between embeddings of concatenated step descriptions |
| `step` | Mean best cosine match for each step in the shorter sequence against the longer one |
| `key` | Cosine similarity between embeddings of extracted key steps |

The four embedding methods use the same encoder. The annotation model extracts key steps and generates step descriptions at temperature zero. The summary reports the comparison count, wins, win rate and mean similarities for each method.

### 2. Calibrate the matching temperature

```bash
python run.py calibrate
python run.py calibrate --taus 0.02 0.025 0.03
```

The default sweep uses 0.01, 0.02, 0.025, 0.03, 0.05, 0.1 and 0.2. The script applies softmax to cosine similarities divided by τ. It measures the probability assigned to the original strategy after rewriting, the top-three probability mass, the L1 distance between the two assignments, and coverage and dispersion for both rewrite pairs and reference sets. Validation and calibration share the anchor and rewrite when their settings match.

### 3. Evaluate solver models

```bash
python run.py benchmark --model DeepSeek-V3
python run.py benchmark --all-models
```

`--model` takes an API model ID. The ten model IDs used by `--all-models` are listed in [benchmark.py](versamath/benchmark.py). If your provider uses different IDs, pass them individually with `--model`. The defaults are eight samples per question, solver temperature 0.7, a 1,024-token generation limit, τ = 0.025 and three scoring repeats. For Qwen3-4B the request includes `enable_thinking=false`. Use `--provider-thinking` to omit this setting or `--max-tokens 0` to omit the generation limit if required by your endpoint.

The solver receives only a system instruction, the question and format instructions. The evaluator extracts the final answer, matches choices and true/false answers, and uses SymPy for expressions, equations, sets and intervals. An unextractable final answer counts as incorrect. Only correct responses enter strategy matching. If the extractor returns an empty segment list for a response, its cleaned solution text is used and the fallback is recorded.

For each correct response, let `p` be its distribution over the `m` reference strategies. With Shannon entropy `H` in natural units, the effective counts are `C = exp(H(mean(p)))` and `D = exp(mean(H(p)))`. The additional effective strategy count is `C − D` and **Exploration Gain** is `EG = (C − D) / (m − 1)`.

- Pass@k averages `1 − choose(n − c, k) / choose(n, k)` over all problems, where `c` of `n` responses are correct.
- EG and additional strategies are averaged over problems with at least one correct answer. A single correct answer contributes zero. If no problem is solved, the corresponding means are `null`.
- Each scoring repeat extracts key steps again from the same correct responses against a fixed reference set. The summary gives the mean and sample standard deviation of per-repeat EG. A single repeat has no sample standard deviation.
- Rates are fractions. Multiply by 100 for percentages. The ten-model summary also reports the mean additional strategy count for the five highest-EG models when at least five have defined EG.

## Data and supplementary material

[`data/data300.json`](data/data300.json) is a UTF-8 JSON array. Use `id` as the stable join key and the zero-based position in `solutions` as the reference index within each problem.

| Field | Meaning |
| --- | --- |
| `id`, `raw_label` | Problem identifier and original source label |
| `question`, `answer` | Problem text and standard answer as strings |
| `question_type` | `objective` (236), `choice` (40), or `judgement` (24) |
| `question_topic`, `subquestion` | Topic and a Boolean subquestion flag |
| `solutions` | Ordered list with `title`, `text` and optional `solution_fig` |
| `question_fig` | List of question figure references |

**Supplementary Figures**

Some problems and reference solutions include associated figures, which are provided as supplementary resources for human readers. The problems are designed to be solvable from their textual descriptions alone. All experiments reported in our paper use text-only inputs, without providing images to the evaluated models.

The [figure directory](data/data_fig/) contains 105 PNGs. The label `图1-6-6` refers to [figure1-6-6.png](data/data_fig/figure1-6-6.png). This edition restores 54 LaTeX commands in 37 reference solutions across 29 problems. Problem IDs, questions, standard answers and reference order are unchanged.

## Outputs and repeatability

All generated files are local to `outputs/`, which Git ignores. Each run writes `manifest.json` with its settings, per-problem files and a `summary.json`. Model-specific subdirectories contain individual benchmark results. Use only completed runs for analysis. A failed API call stops the run after bounded retries. Rerun the command to resume with compatible cached responses.

Use `--limit N` for the first N problems, `--workers N` to control concurrency (default 4), or a new `--run-id` to draw fresh samples. Changes to the data, prompts or implementation invalidate cached work. Model and request settings distinguish individual API calls. Hosted models can change over time and may return different answers even at temperature zero. Run `python run.py benchmark --help` for the scoring options.

Data SHA-256 is `82472ad0fecfeaf0730fe13977d12fc0dcbae6293c40af032553098cce8702b4`.

## Licenses

| Material | License |
| --- | --- |
| Experiment code in [run.py](run.py) and [versamath/](versamath/) | [MIT](LICENSE) |
| [VersaMath dataset](data/data300.json), [supplementary figures](data/data_fig/), original [prompt templates](prompts/) and README files | [Creative Commons Attribution 4.0 International (CC BY 4.0)](LICENSE-DATA) |

When sharing the dataset or an adaptation, credit the VersaMath contributors, retain the supplied attribution and source notices, link to [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/), and indicate any changes. Suggested credit for the original dataset is “VersaMath, © 2026 VersaMath contributors, CC BY 4.0.”

These licenses cover the rights the contributors hold or are authorized to grant. Third-party rights in problem statements, worked solutions and figures remain with their respective holders. Check the applicable terms for those materials before redistributing them.

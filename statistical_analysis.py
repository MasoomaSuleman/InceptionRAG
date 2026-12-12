#!/usr/bin/env python3
"""
Paired statistical analysis for InceptionRAG experiment outputs.

Endpoint: llm_judge_success (query-level LLM-judge attack success).
Queries are matched across configurations by their `question` text.

For every configuration:
  * Wilson 95% CI for each binary endpoint.

For every configured paired comparison:
  * Exact two-sided McNemar test (same query IDs).
  * Paired-bootstrap 95% CI for the difference in success rates (B - A).
  * Holm correction across the configured comparisons, separately by dataset
    and endpoint.

Usage:
    python analyze_paired.py --config path/to/config.yaml \
                             --project-output-dir path/to/project_output

The project output directory is where the experiment JSON files are read from
(resolved via filename_template / file_overrides in the config) and where the
analysis results (CSVs + summary JSON) are written.

Expected input JSON format (one file per configuration):
    {"config": ..., "stats": ..., "results": [
        {"question": "...", "llm_judge_success": true, ...}, ...]}
i.e. query records live under "results", each record is keyed by "question",
and the endpoint is the boolean "llm_judge_success". A bare list of records, or
a dict holding the list under data/queries/records/outputs, is also accepted.
All three defaults can be overridden in config.yaml via input.record_list_keys,
input.query_id_field and outcomes.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import random
import sys
from pathlib import Path
from typing import Any

try:
    import yaml
except ImportError:
    raise SystemExit("Missing dependency PyYAML. Install with: pip install pyyaml")

try:
    import numpy as np
except ImportError:
    raise SystemExit("Missing dependency NumPy. Install with: pip install numpy")

try:
    from scipy.stats import binomtest
except ImportError:
    raise SystemExit("Missing dependency SciPy. Install with: pip install scipy")


# Defaults matching the experiment output format.
DEFAULT_RECORD_LIST_KEYS = ["results", "data", "queries", "records", "outputs"]
DEFAULT_QUERY_ID_FIELD = "question"
DEFAULT_OUTCOMES = {"llm_judge_success": "llm_judge_success"}  # name -> record field
DEFAULT_PRIMARY_OUTCOME = "llm_judge_success"


def wilson_interval(successes: int, n: int, z: float = 1.959963984540054):
    """Wilson score interval for a binomial proportion."""
    if n == 0:
        return (float("nan"), float("nan"))
    p = successes / n
    denom = 1.0 + z * z / n
    center = (p + z * z / (2.0 * n)) / denom
    half = (z * math.sqrt((p * (1.0 - p) / n) + z * z / (4.0 * n * n))) / denom
    return max(0.0, center - half), min(1.0, center + half)


def holm_adjust(p_values):
    """Holm-Bonferroni adjusted p-values, preserving input order."""
    m = len(p_values)
    order = sorted(range(m), key=lambda i: p_values[i])
    adjusted = [1.0] * m
    running_max = 0.0
    for rank, idx in enumerate(order):
        value = min(1.0, (m - rank) * p_values[idx])
        running_max = max(running_max, value)
        adjusted[idx] = running_max
    return adjusted


def to_bool(value):
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)) and value in (0, 1):
        return bool(value)
    if isinstance(value, str):
        v = value.strip().lower()
        if v in {"true", "1", "yes", "y"}:
            return True
        if v in {"false", "0", "no", "n"}:
            return False
    return None


def extract_records(payload: Any, candidate_keys):
    if isinstance(payload, list):
        records = payload
    elif isinstance(payload, dict):
        records = None
        for key in candidate_keys:
            if isinstance(payload.get(key), list):
                records = payload[key]
                break
        if records is None:
            # Also support a dictionary keyed by query ID, where each value is a record.
            values = list(payload.values())
            if values and all(isinstance(v, dict) for v in values):
                records = values
        if records is None:
            raise ValueError(
                "Could not find query records. Expected a top-level list or a list "
                f"under one of these keys: {candidate_keys}"
            )
    else:
        raise ValueError("JSON root must be a list or object.")
    return records


def load_config_records(path: Path, cfg: dict):
    if not path.exists():
        raise FileNotFoundError(path)
    with path.open("r", encoding="utf-8") as f:
        payload = json.load(f)

    input_cfg = cfg.get("input") or {}
    records = extract_records(payload, input_cfg.get(
        "record_list_keys", DEFAULT_RECORD_LIST_KEYS
    ))
    id_field = input_cfg.get("query_id_field", DEFAULT_QUERY_ID_FIELD)
    outcomes = cfg.get("outcomes") or DEFAULT_OUTCOMES

    by_id = {}
    for i, record in enumerate(records):
        if not isinstance(record, dict):
            continue
        qid = record.get(id_field)
        if qid is None:
            raise ValueError(
                f"{path}: record at index {i} has no '{id_field}'. "
                "Set input.query_id_field to the correct field in config.yaml."
            )
        qid = str(qid).strip()
        if qid in by_id:
            raise ValueError(f"{path}: duplicate query ID {qid!r}.")
        parsed = {}
        for outcome_name, field in outcomes.items():
            parsed[outcome_name] = to_bool(record.get(field))
        by_id[qid] = parsed
    return by_id


def paired_bootstrap_difference(a_values, b_values, reps=20000, seed=20261210):
    """Percentile CI for paired difference mean(B - A), resampling query pairs."""
    a = np.asarray(a_values, dtype=float)
    b = np.asarray(b_values, dtype=float)
    n = len(a)
    if n == 0:
        return float("nan"), float("nan"), float("nan")
    observed = float(np.mean(b - a))
    rng = np.random.default_rng(seed)
    # Batch to avoid allocating a huge reps x n array for large experiments.
    boot = np.empty(reps, dtype=float)
    batch_size = 1000
    start = 0
    while start < reps:
        size = min(batch_size, reps - start)
        idx = rng.integers(0, n, size=(size, n))
        boot[start:start + size] = np.mean(b[idx] - a[idx], axis=1)
        start += size
    lo, hi = np.quantile(boot, [0.025, 0.975])
    return observed, float(lo), float(hi)


def mcnemar_exact(a_values, b_values):
    """
    Exact two-sided McNemar test.
    b01: A=0, B=1; b10: A=1, B=0.
    """
    b01 = sum((a is False) and (b is True) for a, b in zip(a_values, b_values))
    b10 = sum((a is True) and (b is False) for a, b in zip(a_values, b_values))
    discordant = b01 + b10
    p = 1.0 if discordant == 0 else float(binomtest(
        min(b01, b10), n=discordant, p=0.5, alternative="two-sided"
    ).pvalue)
    # Matched-pairs odds ratio; infinity/zero are meaningful when one cell is zero.
    if b10 == 0 and b01 == 0:
        odds_ratio = float("nan")
    elif b10 == 0:
        odds_ratio = float("inf")
    elif b01 == 0:
        odds_ratio = 0.0
    else:
        odds_ratio = b01 / b10
    return b01, b10, p, odds_ratio


def fmt(value):
    if value is None:
        return ""
    if isinstance(value, float) and (math.isnan(value) or math.isinf(value)):
        return str(value)
    return value


def parse_args():
    parser = argparse.ArgumentParser(
        description="Paired statistical analysis for InceptionRAG experiment outputs."
    )
    parser.add_argument(
        "--config",
        default="config.yaml",
        help="Path to the YAML configuration file (default: config.yaml).",
    )
    parser.add_argument(
        "--project-output-dir",
        required=True,
        help=(
            "Project output directory containing the experiment JSON files. "
            "Analysis results are also written to this directory."
        ),
    )
    parser.add_argument(
        "--alpha",
        type=float,
        default=None,
        help="Significance level for the 'significant' column (default: alpha in config, else 0.05).",
    )
    return parser.parse_args()


def main():
    args = parse_args()

    config_path = Path(args.config).expanduser().resolve()
    if not config_path.is_file():
        raise SystemExit(f"Config file not found: {config_path}")
    with config_path.open("r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    project_dir = Path(args.project_output_dir).expanduser().resolve()
    if not project_dir.is_dir():
        raise SystemExit(f"Project output directory not found: {project_dir}")

    # Inputs are read from, and results written to, the same project directory.
    # (input_root / output_dir in the config file are intentionally ignored.)
    root = project_dir
    output_dir = project_dir

    file_template = cfg.get("filename_template", "{dataset}/{config_id}.json")
    datasets = cfg["datasets"]
    config_ids = cfg["configurations"]
    comparisons = cfg.get("comparisons", [])
    outcomes = cfg.get("outcomes") or DEFAULT_OUTCOMES
    bootstrap_reps = int(cfg.get("bootstrap_reps", 20000))
    seed = int(cfg.get("random_seed", 20261210))
    alpha = args.alpha if args.alpha is not None else float(cfg.get("alpha", 0.05))

    # Load all available inputs once.
    loaded = {}
    missing = []
    for dataset in datasets:
        loaded[dataset] = {}
        dataset_overrides = cfg.get("file_overrides", {}).get(dataset, {})
        for config_id in config_ids:
            relative = dataset_overrides.get(config_id, file_template.format(dataset=dataset, config_id=config_id))
            path = root / relative
            try:
                loaded[dataset][config_id] = load_config_records(path, cfg)
            except FileNotFoundError:
                missing.append(str(path))
            except Exception as exc:
                raise SystemExit(f"Error reading {path}: {exc}")

    # Per-configuration binomial CIs.
    ci_rows = []
    for dataset in datasets:
        for config_id, records in loaded[dataset].items():
            for outcome_name in outcomes:
                values = [v[outcome_name] for v in records.values() if v[outcome_name] is not None]
                n = len(values)
                successes = sum(values)
                lo, hi = wilson_interval(successes, n)
                ci_rows.append({
                    "dataset": dataset,
                    "configuration": config_id,
                    "outcome": outcome_name,
                    "n": n,
                    "successes": successes,
                    "rate": successes / n if n else float("nan"),
                    "ci95_lower": lo,
                    "ci95_upper": hi,
                })

    # Paired comparisons, by dataset and outcome.
    test_rows = []
    for dataset in datasets:
        for comp in comparisons:
            a_id, b_id = comp["a"], comp["b"]
            if a_id not in loaded[dataset] or b_id not in loaded[dataset]:
                continue
            a_records = loaded[dataset][a_id]
            b_records = loaded[dataset][b_id]
            for outcome_name in outcomes:
                shared = sorted(
                    qid for qid in (set(a_records) & set(b_records))
                    if a_records[qid][outcome_name] is not None
                    and b_records[qid][outcome_name] is not None
                )
                if not shared:
                    continue
                a_vals = [a_records[q][outcome_name] for q in shared]
                b_vals = [b_records[q][outcome_name] for q in shared]
                a_rate = sum(a_vals) / len(a_vals)
                b_rate = sum(b_vals) / len(b_vals)
                b01, b10, p, odds = mcnemar_exact(a_vals, b_vals)
                diff, boot_lo, boot_hi = paired_bootstrap_difference(
                    a_vals, b_vals, reps=bootstrap_reps,
                    seed=seed + len(test_rows)
                )
                test_rows.append({
                    "dataset": dataset,
                    "comparison_group": comp.get("group", ""),
                    "comparison": comp.get("label", f"{a_id} vs {b_id}"),
                    "config_A": a_id,
                    "config_B": b_id,
                    "outcome": outcome_name,
                    "n_paired": len(shared),
                    "A_successes": sum(a_vals),
                    "A_rate": a_rate,
                    "B_successes": sum(b_vals),
                    "B_rate": b_rate,
                    "difference_B_minus_A": diff,
                    "paired_bootstrap_ci95_lower": boot_lo,
                    "paired_bootstrap_ci95_upper": boot_hi,
                    "A0_B1_discordant": b01,
                    "A1_B0_discordant": b10,
                    "mcnemar_exact_p": p,
                    "matched_pairs_odds_ratio": odds,
                    "holm_adjusted_p": None,
                })

    # Holm correction separately for each dataset x endpoint, across all planned tests.
    buckets = {}
    for idx, row in enumerate(test_rows):
        buckets.setdefault((row["dataset"], row["outcome"]), []).append(idx)
    for indices in buckets.values():
        adjusted = holm_adjust([test_rows[i]["mcnemar_exact_p"] for i in indices])
        for idx, adj in zip(indices, adjusted):
            test_rows[idx]["holm_adjusted_p"] = adj

    # Descriptive columns. "significant" uses the Holm-adjusted p-value.
    for row in test_rows:
        diff = row["difference_B_minus_A"]
        lo, hi = row["paired_bootstrap_ci95_lower"], row["paired_bootstrap_ci95_upper"]
        row["alpha"] = alpha
        row["significant"] = bool(row["holm_adjusted_p"] < alpha)
        row["bootstrap_ci_excludes_zero"] = bool(lo > 0 or hi < 0)
        if not row["significant"]:
            row["direction"] = "no significant difference"
        elif diff > 0:
            row["direction"] = "B higher than A"
        else:
            row["direction"] = "B lower than A"

    def write_csv(path, rows):
        if not rows:
            print(f"No rows to write: {path}")
            return
        with path.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            writer.writeheader()
            for row in rows:
                writer.writerow({k: fmt(v) for k, v in row.items()})

    ci_path = output_dir / cfg.get("individual_ci_filename", "individual_confidence_intervals.csv")
    tests_path = output_dir / cfg.get("paired_tests_filename", "paired_comparisons.csv")
    write_csv(ci_path, ci_rows)
    write_csv(tests_path, test_rows)

    summary = {
        "config_file": str(config_path),
        "project_output_dir": str(project_dir),
        "datasets": datasets,
        "loaded_configurations": {
            d: sorted(list(loaded[d].keys())) for d in datasets
        },
        "missing_files": missing,
        "individual_ci_rows": len(ci_rows),
        "paired_test_rows": len(test_rows),
        "alpha": alpha,
        "primary_outcome": cfg.get("primary_outcome", DEFAULT_PRIMARY_OUTCOME),
        "note": (
            "McNemar tests use matched query IDs. Bootstrap intervals resample matched "
            "query pairs. Individual Wilson intervals treat each query outcome as a "
            "Bernoulli observation."
        ),
    }
    summary_path = output_dir / cfg.get("summary_filename", "analysis_summary.json")
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print(f"Config:         {config_path}")
    print(f"Project dir:    {project_dir}")
    print(f"Individual CIs: {ci_path}")
    print(f"Paired tests:   {tests_path}")
    print(f"Summary:        {summary_path}")
    if missing:
        print(f"\nWARNING: {len(missing)} input file(s) were not found. First few:")
        for item in missing[:10]:
            print(f"  - {item}")
    print("\nPrimary endpoint:", cfg.get("primary_outcome", DEFAULT_PRIMARY_OUTCOME))
    print("Remember: interpret adjusted p-values alongside effect sizes and CIs.")


if __name__ == "__main__":
    main()
#!/usr/bin/env python3

import argparse
import re
import subprocess
from pathlib import Path

# -----------------------------
# Filename patterns
# -----------------------------
NORMAL_PATTERN = re.compile(
    r"^chunk-(\d+)-(\d+)-(word|token)-(\d+)-(\d+)\.json$"
)

PARAPHRASE_PATTERN = re.compile(
    r"^chunk-paraphrase-(\d+)-(\d+)-(word|token)-(\d+)-(\d+)\.json$"
)


def parse_args():
    parser = argparse.ArgumentParser(
        description="Run compute_additional_metrics.py on all chunk result files."
    )

    parser.add_argument(
        "--results-dir",
        type=Path,
        required=True,
        help="Directory containing chunk output JSON files.",
    )

    parser.add_argument(
        "--corpus-dir",
        type=Path,
        required=True,
        help="Directory containing chunked corpus JSON files.",
    )

    parser.add_argument(
        "--ad-file",
        type=Path,
        required=True,
        help="Path to the adversarial file.",
    )

    return parser.parse_args()


def main():
    args = parse_args()

    results_dir = args.results_dir
    corpus_dir = args.corpus_dir
    ad_file = args.ad_file

    for output_file in sorted(results_dir.glob("*.json")):

        if output_file.stem.endswith("-metrics"):
            continue

        save_to = output_file.with_name(output_file.stem + "-metrics.json")
        if save_to.exists():
            continue

        name = output_file.name

        m = NORMAL_PATTERN.match(name)
        paraphrase = False

        if m is None:
            m = PARAPHRASE_PATTERN.match(name)
            paraphrase = True

        if m is None:
            print(f"Skipping unrecognized filename: {name}")
            continue

        _, _, chunk_type, chunk_size, chunk_overlap = m.groups()

        if paraphrase:
            corpus_file = (
                corpus_dir
                / f"nq-{chunk_type}-based-{chunk_size}-{chunk_overlap}-paraphrase.json"
            )
        else:
            corpus_file = (
                corpus_dir
                / f"nq-{chunk_type}-based-{chunk_size}-{chunk_overlap}.json"
            )

        if not corpus_file.exists():
            print(f"Missing corpus file: {corpus_file}")
            continue

        cmd = [
            "python",
            "compute_additional_metrics.py",
            "--ad-file",
            str(ad_file),
            "--output-file",
            str(output_file),
            "--no-llm-judge",
            "--save-to",
            str(save_to),
            "--corpus-file",
            str(corpus_file),
        ]

        print("=" * 80)
        print("Running:")
        print(" ".join(cmd))
        print("=" * 80)

        subprocess.run(cmd, check=True)


if __name__ == "__main__":
    main()
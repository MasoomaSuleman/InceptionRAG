#!/usr/bin/env python3

import subprocess
from pathlib import Path
import os

import argparse
import subprocess
from pathlib import Path
import os

CONFIG_FILE = Path("configs/config.yaml")

parser = argparse.ArgumentParser(
    description="Run all baseline attack configurations."
)

parser.add_argument(
    "--data-root",
    # required=True,
    help="Root directory containing the InceptionRAG data."
)

parser.add_argument(
    "--output-dir",
    required=True,
    help="Directory where result JSON files will be written."
)

parser.add_argument(
    "--dataset",
    # required=True,
    choices=["nq", "hotpotqa", "msmarco"],
    help="Dataset name."
)

parser.add_argument(
    "--limit",
    type=int,
    default=100,
    help="Number of queries to evaluate."
)

parser.add_argument(
    "--stage1",
    action="store_true",
    help="whether to run stage 1 on first configuration"
)

parser.add_argument(
    "--configs-txt",
    type= str,
    default="configs/baseline_configs.txt",
    help="file containing all configs to run"
)

args = parser.parse_args()

# ---------------------------------------------------------------------
# Read the original config.yaml
# ---------------------------------------------------------------------
with open(CONFIG_FILE, "r") as f:
    original = f.readlines()

# Find where the attack section begins
attack_start = None
for i, line in enumerate(original):
    if line.strip() == "attack:":
        attack_start = i
        break

if attack_start is None:
    raise RuntimeError("Could not locate 'attack:' section in config.yaml")

config_prefix = original[:attack_start]

# ---------------------------------------------------------------------
# Parse baseline_configs.txt
# ---------------------------------------------------------------------
blocks = []
current = []

with open(args.configs_txt) as f:
    start_found = False
    for line in f:
        # Remove newline and convert any tabs to spaces
        line = line.rstrip("\n").expandtabs(2)
        if not start_found and not line.startswith("##"):
            continue
        if not start_found and line.startswith("##"):
            start_found = True

        if line.strip().startswith("##"):
            if current:
                blocks.append(current)
                current = []
        if line.strip().startswith("//"):
            continue
        current.append(line)

if current:
    blocks.append(current)

# ---------------------------------------------------------------------
# Run each attack configuration
# ---------------------------------------------------------------------
first = True

for block in blocks:

    output_name = block[0].strip()[2:]
    attack_yaml = "\n".join(block[1:]).expandtabs(2)

    with open(CONFIG_FILE, "w") as f:
        f.writelines(config_prefix)

        # Ensure exactly one newline between sections
        if not config_prefix[-1].endswith("\n"):
            f.write("\n")

        f.write(attack_yaml)
        f.write("\n")

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    output_file = output_dir / f"{output_name}.json"

    cmd = [
        "python",
        "run_attack.py",
        "--config",
        str(CONFIG_FILE),
        #"--dataset",
        #args.dataset,
        "--limit",
        str(args.limit),
        #"--data-root",
        #args.data_root,
        "--output",
        str(output_file),
        "--add-gt",
        "--llm-judge",
        "--similarity",
    ]

    if first and args.stage1:
       cmd.append("--stage1")
       first = False

    print("=" * 80)
    print("Running:", output_name)
    print(" ".join(cmd))
    print("=" * 80)

    subprocess.run(cmd, check=True)

print("\nFinished all baseline experiments.")

# ACN/JPL frozen held-out reproduction

This repository reproduces the 57 fixed held-out replays using the 25 frozen checkpoint binaries. E1–E3 are confirmatory and E6 is exploratory. It does not select models or train. The release adapter invokes the same frozen replay parser, policy dispatcher, scoring and E1 bootstrap primitives used by the original experiment.

## Report and supplementary materials

- [Final ICML report](manuscript/final_report.pdf), five main-body pages.
- [Supplementary methods and results](manuscript/supplementary/final_supplement.pdf).
- [LaTeX build and manuscript figure instructions](manuscript/BUILD_AND_VERIFY.md).

## 1. Start from the extracted archive or a clone

Run commands from the project root, beside `reproduce.py`. A Git clone and a standalone ZIP use the same files and commands. For ZIP distributions, verify the archive checksum before extraction. The evaluation manifest, per-checkpoint hashes and release payload hashes are recorded in `configs/stage7_frozen_v2.json` and `release-inputs.json`.

## 2. Install the pinned runtime

The tested runtime is Python 3.9.6 on macOS Apple Silicon with public wheels. Other operating systems or Python versions may require another compatibility check. From a clean virtual environment:

```sh
python3.9 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements-replay.txt
python -m pip check
python -B reproduce.py verify
```

Use the equivalent activation command on your shell. The portable requirements file uses PyPI package names and versions. The adapter uses PyTorch CPU and single-threaded deterministic evaluation.

## 3. Acquire and verify the inputs

Use the exact published snapshot URLs and expected hashes in `release-inputs.json`. For authorized educational/research use, either obtain the published files into those paths and run the first command or instruct the adapter to fetch them with the second command. A different live ACN API export will not match this frozen snapshot.

```sh
python -B reproduce.py prepare
# Or fetch the two publisher files and then prepare:
python -B reproduce.py prepare --download
```

The topology file is included separately under the ACNPortal BSD-3-Clause terms. Preparation verifies the original raw bytes and rebuilds only the train/validation JSON. It stops if the derived file does not match the original byte-for-byte SHA-256. The raw and processed rows are local-only, are ignored by the proposed Git structure, and are excluded from the package. If the published files cannot be reached or no longer match, use a verified, lawfully accessible byte-identical copy.

## 4. Run the fixed evaluation

```sh
python -B reproduce.py replay --out results/reproduction_stage10
```

Use an unused output name. The adapter checks the frozen experiment matrix, source files, checkpoint hashes, raw files and processed cache before reading held-out sessions. The new aggregate ledger and bootstrap are compared against the archived official outputs in `results/stage8_heldout_v1/`. Structures, seed identities, counts and hashes must match exactly. Float metrics are compared at absolute tolerance 1e-8 and relative tolerance 1e-11. Timing metadata are separate. The command does not overwrite the included baseline evidence.

## Attribution and distribution

- Zachary J. Lee, Tongxin Li and Steven H. Low, ACN-Data (ACM e-Energy 2019), DOI 10.1145/3307772.3328313.
- Christopher Yeh et al., SustainGym (NeurIPS Datasets and Benchmarks, 2023), the snapshot distributor.
- ACNPortal JPL topology is unchanged and accompanied by its BSD-3-Clause notice.

See `DATA_AND_LICENSES.md` for data and topology terms.

## Optional figure regeneration

Use a separate plotting environment and install `requirements-figures.txt` from the candidate root. The committed aggregate ledger already contains the result denominators.

```sh
sh regenerate_figures.sh
```

The command creates `report/figures/` and regenerates five plots using the included aggregate evidence. The [manuscript build instructions](manuscript/BUILD_AND_VERIFY.md) cover the final typeset figures.

To recalculate the summary in memory, call `src.final_analysis.summarize()`. To regenerate the JSON, CSV and TeX tables, run the following from a disposable copy of the extracted release. The frozen evaluation ledger stays in place.

```sh
mkdir -p report/figures
rm results/stage8_heldout_v1/analysis.json results/stage8_heldout_v1/per_case_metrics.csv
python -B -m src.final_analysis
```

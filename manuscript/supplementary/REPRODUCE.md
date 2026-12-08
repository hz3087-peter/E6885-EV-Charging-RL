# Reproduce the workplace charging study

From the release root, follow the pinned environment and data acquisition steps in `README.md`. An extracted archive and a clone use the same commands. The portable entry point requires neither Git metadata nor historical review archives. It uses the 25 selected checkpoints and the frozen evaluator. The two byte-pinned JPL snapshot files are acquired separately for authorized educational or research use. See `DATA_AND_LICENSES.md` for the topology notice and data terms.

```sh
python -B reproduce.py verify
python -B reproduce.py prepare --download
python -B reproduce.py replay --out results/reproduction_stage10
```

If the publisher files are already in the manifest paths, use `prepare` without `--download`. The command validates the original bytes and recreates the hash-pinned train/validation cache. The replay must use a fresh output directory. It checks all 57 case results and the E1 bootstrap, with exact identities, counts and input hashes. Absolute and relative tolerances for derived floats are `1e-8` and `1e-11`. Check `verification.json` for `PASS`. E1–E3 are confirmatory and E6 is exploratory.

To regenerate plots from the included aggregate results, see `README.md` and `manuscript/BUILD_AND_VERIFY.md`. To build both PDFs with a local TeX Live installation, run `sh manuscript/build_pdfs.sh` from the release root.

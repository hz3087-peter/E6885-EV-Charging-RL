# Build the report and supplementary materials

The manuscript uses the unmodified ICML 2026 preprint style (v2.0, 2025-10-29) and U.S. Letter paper. The project’s course limit is five main-body pages excluding references and individual contributions. The reviewed build used pdfTeX 1.40.29 under TeX Live 2026, from a checksum-verified TinyTeX archive. With an equivalent local TeX Live install, run from this directory:

```sh
sh build_pdfs.sh
```

The command produces `build/final_report.pdf` and `build/final_supplement.pdf`. Standard packages include graphicx, microtype, AMS mathematics, booktabs, psnfss/Times, fancyhdr, xcolor, algorithms, natbib, eso-pic, forloop, url, caption, grfext, and geometry. The official template can be obtained from the [ICML 2026 Author Instructions](https://icml.cc/Conferences/2026/AuthorInstructions). The supplied style file matches the official author kit byte for byte. The reviewed paper has five main-body pages and one references/contribution page. The supplement has four pages and uses the ICML style in a one-column appendix layout.

The E2 cost/service and supporting nominal/ablation figures under `figures_v2/` can be rebuilt from the archived aggregate `results/stage8_heldout_v1/analysis.json` using the separate plotting lock in the release candidate. The script needs Matplotlib 3.9.4 and NumPy 2.0.2.

```sh
python -B make_figures_v2.py /path/to/frozen/analysis.json figures_v2
```

This rendering uses the approved aggregate data. It does not decode session records, rerun evaluation, or modify the frozen ledger. The remaining definitions and evaluation instructions are in `supplementary/REPRODUCE.md`.


The architecture diagram is regenerated separately and does not require a replay or aggregate inputs.

```sh
python -B make_architecture.py figures_v2/architecture.pdf
```

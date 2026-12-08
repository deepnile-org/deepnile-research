# DeepNile research: towers

The code and the measurements behind the paper *One Token Late: Splitting a Language Model Across Home Computers with
One Network Exchange per Token* (Mohamed Taha Mohamed Ahmed Elrazky, MT THEMES LTD (DeepNile), December 2026).

The paper is published on Zenodo: [doi:10.5281/zenodo.24913809](https://doi.org/10.5281/zenodo.24913809) (version 1,
7 December 2026). [doi:10.5281/zenodo.24913808](https://doi.org/10.5281/zenodo.24913808) always points to its latest
version.

A language model writes one token at a time, and every token needs the whole model. Split by layers across computers
in different homes, a token walks from machine to machine and pays the internet's delay at every step. The paper
studies a model built to be split instead: narrow *towers* of full depth, one per machine, that exchange small *links*
which the receivers use one token later. Every machine then works on the same token at the same time, and a token pays
the network's delay once. The paper measures what this costs in quality, what it gains in speed, and how it survives
machines that fail, at 38 and 81 million parameters on enwik8.

## What is here

| Folder | What |
|---|---|
| `paper/towers/` | The paper in English (`paper.md`, `paper.pdf`) and Arabic (`paper-ar.md`, `paper-ar.pdf`), its figures, and `build.py`, which draws the figures from `results/` and builds the HTML and PDF of each copy. |
| `experiments/` | Every script behind the paper, named after the lab round it served (M258 to M317). |
| `results/` | The measurements the tables and figures are built from: each training run's `result.json` and log, the two-machine timings, the simulator's tables. |

Each experiment was registered with its rule and its prediction before it ran, and each script has a self-test that
runs before any measurement.

| Paper | Rounds | Scripts |
|---|---|---|
| 5.1 Quality at equal size | M304, M307 | `M304-enwik8.py` |
| 5.2 Speed between two homes | M308; M265 (four processes); M305, M306 (Appendix B) | `M308-enwik8-two-machines.py`, `M265-towers-demo.py`, `M305-towers-two-machines.py` (its model trained by `M259-towers-train.py`) |
| 5.3 Faults | M309, M312, M311, M313, M314 | `M309-lost-tower.py`, `M312-takeover.py`, `M311-recipe.py`, `M313-recipe2.py`, `M314-recipe-long.py` |
| 5.4 Number and width of towers | M315, M316, M317 | `M315-towers-count.py`, `M304-enwik8.py dense` with `M304_W=768` and `M304_H=2821`, `M317-edges.py` |
| 6 What did not work | M264, M266, M290, M291 | `M264-qwen-towers-stale.py`, `M266-predictability.py`, `M272-tp-heal.py` (with `M277-own-text.py` and `M278-affinity.py`) |
| 7 Simulation | M258 | `M258-towers-sim.py` |

## Running it

Run every script from this folder, the repository's root, for example `python experiments/M304-enwik8.py selftest`.
The scripts find their data and write their results relative to it.

- Python 3.11 with PyTorch 2.x (CUDA; one 8 GB card trained every model in the paper), NumPy, matplotlib,
  python-markdown and PyMuPDF.
- enwik8 from the Large Text Compression Benchmark (mattmahoney.net/dc/enwik8.zip), unpacked to
  `downloads/text/enwik8/enwik8`.
- For Section 6, Qwen3.5-0.8B from Hugging Face in `models/Qwen3.5-0.8B-hf`.
- The two-machine scripts need two computers that can reach each other; each script's opening comment says how it is
  started on each side.

`python paper/towers/build.py` rebuilds the figures, the HTML and the PDFs (the PDFs are printed by Microsoft Edge in
headless mode).

## The trained models

Every model in the paper's tables, and the small model of its four-process test, is on Zenodo:
[doi:10.5281/zenodo.24914569](https://doi.org/10.5281/zenodo.24914569), and the same files are on Hugging Face:
[deepnile/one-token-late](https://huggingface.co/deepnile/one-token-late). There are 30 models, 5.2 GB, as
safetensors in float32, with exactly the numbers the experiments measured. To fetch them:

    python weights.py                  # download every model, check its SHA-256, restore it
    python weights.py M304-late-s0     # only the models named
    python weights.py --from FOLDER    # use files already downloaded

Each model is written where the experiments read it (for example `results/M304/late-s0/final.pt`), so their
measuring steps find it without training anything. `weights.json` lists every file with its SHA-256 and the rows of
the paper it belongs to.

## Citing

```bibtex
@misc{elrazky2026onetokenlate,
  author    = {Elrazky, Mohamed Taha Mohamed Ahmed},
  title     = {One Token Late: Splitting a Language Model Across Home Computers with One Network Exchange per Token},
  year      = {2026},
  month     = dec,
  publisher = {Zenodo},
  version   = {1},
  doi       = {10.5281/zenodo.24913809},
  url       = {https://doi.org/10.5281/zenodo.24913809}
}
```

`CITATION.cff` holds the same, for GitHub's "Cite this repository".

## Licence

The code is under the Apache License 2.0 (`LICENSE`). The paper's text and figures are under Creative Commons
Attribution 4.0 International (CC BY 4.0).

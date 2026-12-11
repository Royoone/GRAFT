# GRAFT

GRAFT (Genetic Response-guided Adaptive Forecasting of drug-induced Transcriptomes) predicts drug-induced expression changes from measured genetic perturbation responses. This repository provides D0 prediction without target drug measurements and retraining from prepared source data. The [companion repository](https://github.com/Royoone/GRAFT-manuscript-reproduction) reproduces the selected manuscript panels, including the GRAFT-Adapt benchmarks.

## Install

Prediction runs on a CPU with Python 3.10+ and NumPy. Retraining or rebuilding the shared template also requires PyTorch. The [model assets](https://github.com/Royoone/GRAFT/releases/tag/v2.0.0) are distributed as a 363 MiB archive with the checkpoints, template and prepared source inputs.

```bash
git clone https://github.com/Royoone/GRAFT.git
cd GRAFT
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e .
curl -fLO https://github.com/Royoone/GRAFT/releases/download/v2.0.0/graft-assets.tar.gz
tar -xzf graft-assets.tar.gz
python -m graft verify-assets
```

## Predict with the supplied model

The bundled template covers 7,856 drug records and 976 readout genes. This example uses synthetic target responses and real catalogue identifiers.

```bash
python examples/make_inputs.py frozen --output outputs/demo
python -m graft compile --target outputs/demo/target.npz \
  --queries outputs/demo/queries.csv --output outputs/demo/panel.npz
python -m graft predict --model outputs/demo/panel.npz \
  --target outputs/demo/target.npz --output outputs/demo/prediction.npz
```

Choose the target context when you run `compile`. Use `--target-context lincs` for the LINCS benchmark and `--target-context external` for a new context outside that benchmark. The default is `external`. For a LINCS holdout, pass the source set and template for that fold.

| Target context | Correction gain | Mean-slope denominator | PLS components | PLS weight |
| --- | ---: | ---: | ---: | ---: |
| `lincs` | 1.0 | 1.25 | 2 | 0.25 |
| `external` | 0.5 | 1.5 | 2 | 0.25 |

Both settings combine a drug-specific PLS term and a mean-slope term fitted on source assays. The gain scales the combined genetic correction, and the denominator scales the mean-slope term. The selected values are stored in the compiled panel and carried through to the prediction output.

For your own target, supply context-level signed responses relative to the corresponding control, with one row per measured genetic perturbation. The query CSV starts with `drug`, followed by one unique BRD record ID per row, for example `BRD-A00077618`. Valid IDs for the bundled template are listed in the [drug catalog](assets/drug_records.csv).

| Target NPZ field | Shape | Contents |
| --- | --- | --- |
| `genetic_names` | `K` | Unique perturbation IDs matching the source assays |
| `genes` | `G` | Readout IDs in the order of the template's `genes` array |
| `genetic_native` | `K × G` | Finite signed responses, with zeros in unmeasured columns |
| `measured_gene_mask` | `G` | Boolean array identifying measured genes |

To pack data that are already aligned to the template's gene order, use this example.

```python
import numpy as np

with np.load("assets/catalogue_template.npz", allow_pickle=False) as template:
    genes = template["genes"]
np.savez_compressed(
    "my_target.npz",
    genes=genes,
    genetic_names=np.load("perturbation_ids.npy").astype(str),
    genetic_native=np.load("aligned_responses.npy").astype(np.float32),
    measured_gene_mask=np.load("measured_gene_mask.npy").astype(bool),
)
```

Supply the mask explicitly for all-zero controls or measured genes with all-zero responses. If omitted, GRAFT infers it from columns containing at least one nonzero value. `compile` fits a panel using the target IDs and mask. `predict` applies it to the target responses and writes `names`, `genes` and a drug-by-gene `prediction` matrix in query order. Reuse a panel for the same queries, gene order and mask when the target contains all required perturbations. The precompiled HepG2 panel requires a matching target assay, with the 410 required perturbations and the same 839-gene mask.

Unmeasured genes retain their template values. If fewer than two target perturbations are shared with all source contexts, or if fewer than two source contexts measured a query drug, that drug receives the shared template. `compile` prints the number of shared perturbations. Use new output paths when repeating a command.

## Train on new source data

```bash
python -m pip install -e '.[training]'
python -m graft train --sources my_sources --checkpoints outputs/checkpoints
python -m graft template --sources my_sources --checkpoints outputs/checkpoints \
  --output outputs/catalogue.npz
python -m graft compile --sources my_sources --template outputs/catalogue.npz \
  --target my_target.npz --queries my_queries.csv --output outputs/panel.npz
python -m graft predict --model outputs/panel.npz --target my_target.npz \
  --output outputs/prediction.npz
```

Prepare one `<context>.npz` per source context from within-assay expression changes and frozen identity embeddings. Training requires at least three contexts, two genetic and two drug signatures per context, and at least two genetic perturbations and one drug shared across all contexts. Use the same ordered panel of at least 50 readout genes and the same frozen embedding for each identity across sources.

| Source NPZ field | Shape | Contents |
| --- | --- | --- |
| `genes` | `G` | Ordered readout IDs |
| `genetic_names`, `chemical_names` | `K`, `D` | Unique genetic perturbation and drug IDs |
| `genetic_native`, `chemical_native` | `K × G`, `D × G` | Signed measured responses |
| `genetic_embeddings`, `chemical_embeddings` | `K × 256`, `D × 256` | Frozen identity embeddings |
| `weights_rest` | `D × G` | Nonnegative training weights summing to one per drug |

Store IDs as NumPy Unicode arrays and numeric source matrices as finite float32 arrays. Use `--uniform-weights` to train with equal gene weights when `weights_rest` is unavailable. Use the bundled template with its bundled sources. For custom data, pass both the source directory and its newly built template to `compile`. Keep the same source files and order throughout. Use `--source-cells` to set the order explicitly.

Training defaults to 200 population steps and 480 paired steps for each of three seeds (52, 229 and 564). To use other seeds, pass the same `--seeds` to `train` and `template`. On NVIDIA GPUs, use a [CUDA-compatible PyTorch build](https://pytorch.org/get-started/locally/) and `--device cuda`. Otherwise use `--device cpu`. To rebuild the supplied template, run `python -m graft template --output outputs/rebuilt_catalogue.npz`. Run `python tests/smoke.py` with the training extra installed to test both workflows.

## Installation and runtime

Measured on an Apple M3 Max with 36 GB RAM, Python 3.12.7 and NumPy 2.5.5. Template rebuilding used PyTorch 2.15.0. The prediction example used the HepG2 genetic assay with 410 shared perturbations and 839 measured genes. CPU command timings include reading and writing files. Compilation and prediction times are medians of three single-thread runs.

| Operation | Wall time |
| --- | --- |
| Create the environment and install GRAFT with NumPy | 5.9 s |
| Download the 363 MiB GitHub release archive | 41.2 s |
| Add the PyTorch training extra | 33.5 s |
| Extract and verify the release assets from local disk | 0.7 s |
| Compile a panel for 650 drugs / all 7,856 records | 1.09 s / 2.39 s |
| Predict with a compiled panel for 650 drugs / all 7,856 records | 0.15 s / 1.06 s |
| Rebuild the 7,856 × 976 template from the three supplied checkpoints on CPU | 4.35 s |

Allow about 0.75 GiB for the archive and extracted assets together, plus the Python environment. Full-catalogue CPU compilation in this example peaked at 484 MiB of process memory. Setup times were measured in a fresh environment and depend on the network. The prediction installation time includes its PyPI dependency downloads. Compilation time and memory depend on the target panel and query set.

For the manuscript benchmark on an NVIDIA RTX 4080 SUPER with PyTorch 2.5.1+cu124, the 200 + 480 training steps took 43.03 s, 42.53 s and 41.57 s for seeds 52, 229 and 564. These are training-loop times with prepared source data. Source preparation, model initialization, checkpoint writing and template construction are outside this timing.

## Source data

The release includes processed [LINCS L1000 Level 5](https://clue.io/data/CMap2020#LINCS2020) assays from A375, A549, HT29, MCF7 and PC3 and frozen [UniPert](https://doi.org/10.1016/j.cell.2026.06.005) identity embeddings. Use the [UniPert toolkit](https://github.com/TencentAILabHealthcare/UniPert) to embed new identities. See `assets/provenance/` for the release configuration and validation records.

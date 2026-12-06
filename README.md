# GRAFT

GRAFT (Genetic Response-guided Adaptive Forecasting of drug-induced Transcriptomes) predicts drug-induced gene expression from measured genetic perturbation responses. D0 uses source drug responses and requires no target drug measurements.

## Install

Python 3.10+ and NumPy are required for prediction. The `training` extra installs PyTorch. Download `graft-assets.tar.gz` from the [v2.0.0 release](https://github.com/Royoone/GRAFT/releases/tag/v2.0.0) and extract it in the repository root.

```bash
gh release download v2.0.0 --pattern graft-assets.tar.gz
tar -xzf graft-assets.tar.gz
python -m pip install -e .
python -m graft verify-assets
```

## Predict with the supplied model

The bundled template covers 7,856 drug identifiers and 976 genes. This example uses synthetic target responses with release identifiers. For your own target, supply a prepared NPZ and a query CSV with one unique `drug` ID per row. See [the drug catalog](assets/drug_records.csv) for valid IDs.

```bash
python examples/make_inputs.py frozen --output outputs/demo
python -m graft compile --target outputs/demo/target.npz \
  --queries outputs/demo/queries.csv --output outputs/demo/panel.npz
python -m graft predict --model outputs/demo/panel.npz \
  --target outputs/demo/target.npz --output outputs/demo/prediction.npz
```

| Target NPZ field | Shape | Contents |
| --- | --- | --- |
| `genetic_names` | `K` | Unique perturbation IDs matching the source assays |
| `genes` | `G` | Readout IDs in the order of the template's `genes` array |
| `genetic_native` | `K × G` | Finite signed responses, with zeros in unmeasured columns |
| `measured_gene_mask` | `G` | Boolean array identifying measured genes |

Supply the mask explicitly for all-zero controls. If omitted, GRAFT treats columns with a nonzero value as measured. The output contains `names`, `genes` and a `prediction` matrix in query order. Unmeasured genes retain their template values. A compiled panel can be reused with the same gene order and mask and all of its required genetic perturbations. The precompiled HepG2 panel in `assets/panels/` requires a matching prepared target file.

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

Prepare one `<context>.npz` per source context. Training requires at least three contexts, two genetic and two drug signatures per context, and at least two genetic perturbations and one drug shared across all contexts. Use the same ordered panel of at least 50 readout genes and the same frozen embedding for each identity across sources.

| Source NPZ field | Shape | Contents |
| --- | --- | --- |
| `genes` | `G` | Ordered readout IDs |
| `genetic_names`, `chemical_names` | `K`, `D` | Unique genetic perturbation and drug IDs |
| `genetic_native`, `chemical_native` | `K × G`, `D × G` | Signed measured responses |
| `genetic_embeddings`, `chemical_embeddings` | `K × 256`, `D × 256` | Frozen identity embeddings |
| `weights_rest` | `D × G` | Nonnegative training weights summing to one per drug |

Store IDs as NumPy Unicode arrays and numeric source matrices as finite float32 arrays. Use `--uniform-weights` to train with equal gene weights when `weights_rest` is unavailable. Keep the same source files and order for training, template generation and panel compilation. Use `--source-cells` to set the order explicitly.

Training defaults to 200 population steps and 480 paired steps for each of three seeds (52, 229 and 564). To use other seeds, pass the same `--seeds` to `train` and `template`. Select CPU or CUDA with `--device`. To rebuild the supplied template, run `python -m graft template --sources assets/sources --checkpoints assets/checkpoints --output outputs/rebuilt_catalogue.npz`. Run `python tests/smoke.py` with the training extra installed to test both workflows.

## Source data

The release includes processed [LINCS L1000 Level 5](https://clue.io/data/CMap2020#LINCS2020) assays from A375, A549, HT29, MCF7 and PC3 and frozen [UniPert](https://doi.org/10.1016/j.cell.2026.06.005) identity embeddings. Use the [UniPert toolkit](https://github.com/TencentAILabHealthcare/UniPert) to embed new identities. See `assets/provenance/` for the release configuration and validation records.

"""Generate synthetic target assays and, optionally, a small new training set."""
import argparse
import csv
from pathlib import Path

import numpy as np


ASSETS = Path(__file__).resolve().parents[1] / "assets"


def write_target(output, genes, targets, drugs, rng):
    observed = np.ones(len(genes), dtype=bool)
    observed[-5:] = False
    responses = rng.standard_normal((len(targets), len(genes))).astype(np.float32)
    responses[:, ~observed] = 0
    np.savez_compressed(output / "target.npz", genes=genes, genetic_names=targets,
                        genetic_native=responses, measured_gene_mask=observed)
    with (output / "queries.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(("drug",))
        writer.writerows((name,) for name in drugs)


def frozen(output, rng):
    with np.load(ASSETS / "catalogue_template.npz", allow_pickle=False) as template:
        genes = template["genes"]
        targets = template["donors"][:12]
    with np.load(ASSETS / "panels" / "hepg2_panel_650_selected.npz", allow_pickle=False) as panel:
        drugs = panel["names"][:5]
    write_target(output, genes, targets, drugs, rng)


def fresh(output, rng):
    path = output / "sources"
    path.mkdir()
    genes = np.array([f"gene_{i:02}" for i in range(64)])
    targets = np.array([f"perturbation_{i:02}" for i in range(24)])
    names = np.array([f"drug_{i:02}" for i in range(16)])
    gx = rng.standard_normal((len(targets), 256)).astype(np.float32)
    dx = rng.standard_normal((len(names), 256)).astype(np.float32)
    for cell in ("source_A", "source_B", "source_C"):
        response = rng.standard_normal((len(targets), len(genes))).astype(np.float32)
        drug_ids = np.concatenate((names, [f"unique_{cell}"]))
        chemical = rng.standard_normal((len(drug_ids), len(genes))).astype(np.float32)
        weights = np.full(chemical.shape, 1 / len(genes), dtype=np.float32)
        embedding = np.vstack((dx, rng.standard_normal((1, 256)).astype(np.float32)))
        np.savez_compressed(path / f"{cell}.npz", genes=genes, genetic_names=targets,
                            genetic_native=response, genetic_embeddings=gx, chemical_names=drug_ids,
                            chemical_native=chemical, chemical_embeddings=embedding, weights_rest=weights)
    write_target(output, genes, targets[:12], [*names[:4], "unique_source_A"], rng)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("example", choices=("frozen", "fresh"))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True)
    {"frozen": frozen, "fresh": fresh}[args.example](args.output, np.random.default_rng(2026))
    print(f"Wrote synthetic inputs: {args.output}")


if __name__ == "__main__":
    main()

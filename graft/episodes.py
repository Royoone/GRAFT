from itertools import combinations

import numpy as np
import torch

from .readout import positions
from .sources import shared


def _means(target, sources, names, index, response):
    total = torch.zeros_like(target[response])
    count = total.new_zeros(len(target[response]))
    lookup = target[index]
    for source in sources:
        matches = [(lookup[name], i) for i, name in enumerate(source[names]) if name in lookup]
        if matches:
            dst, src = map(list, zip(*matches))
            total[dst] += source[response][src]
            count[dst] += 1
    fallback = torch.stack([source[response].mean(0) for source in sources]).mean(0)
    return torch.where(count[:, None] > 0, total / count.clamp_min(1)[:, None], fallback[None, :])


def population_data(sources):
    data = {
        cell: {key: torch.as_tensor(x) if key in {"gx", "dx", "gen", "chem", "weights_rest"} else x
               for key, x in source.items()}
        for cell, source in sources.items()
    }
    scale = np.float32(float(torch.stack([row["chem"].square().mean() for row in data.values()]).mean().sqrt()))
    if not np.isfinite(scale) or scale <= 0:
        raise ValueError("Training source drug responses must have a positive finite RMS.")
    for cell, target in data.items():
        other = [source for name, source in data.items() if name != cell]
        mean = _means(target, other, "ids", "gi", "gen") / scale
        target["genetic_query"] = {"x": target["gx"], "mean": mean, "delta": target["gen"] / scale - mean}
        target["chemical_mean"] = _means(target, other, "drugs", "di", "chem") / scale
    return data, scale


def population_episode(data, scale, rng, step, device):
    cell = tuple(data)[int(rng.integers(len(data)))]
    row = data[cell]
    order = rng.permutation(len(row["drugs"]))
    ix = order[:min(128, len(order) // 2)]
    support = {}
    if step % 10 != 8:
        support["genetic"] = {key: value.to(device) for key, value in row["genetic_query"].items()}
    query = {"x": row["dx"][ix].to(device), "mean": row["chemical_mean"][ix].to(device)}
    return cell, ix, support, query, row["chem"][ix].to(device) / scale, row["weights_rest"][ix].to(device)


def paired_episodes(sources, scale, seed, steps, device):
    target_ids = shared(sources, "gi")
    drug_ids = shared(sources, "di")
    genetic_rows = [positions(source["gi"], target_ids) for source in sources.values()]
    chemical_rows = [positions(source["di"], drug_ids) for source in sources.values()]
    entries = list(sources.values())
    gene_count = len(entries[0]["genes"])
    pairs = list(combinations(range(len(entries)), 2))
    rng = np.random.default_rng(seed + 70531)

    def tensor(values):
        return torch.as_tensor(values, dtype=torch.float32, device=device)

    for step in range(steps):
        if step % len(pairs) == 0:
            order = rng.permutation(len(pairs))
        a, b = pairs[order[step % len(pairs)]]
        count = min(int(rng.choice((18, 64, 128, 256, 400))), len(target_ids))
        selected_ids = rng.choice(len(target_ids), count, replace=False)
        drugs = rng.choice(len(drug_ids), min(48, len(drug_ids)), replace=False)
        mask = np.zeros(gene_count, dtype=bool)
        gene_choices = (715, 839, 939, 976) if gene_count == 976 else (715, 839, 939, gene_count)
        retained = min(gene_count, int(rng.choice(gene_choices)))
        mask[rng.choice(gene_count, retained, replace=False)] = True
        genetic = [row["gen"][ix[selected_ids]] for row, ix in zip(entries, genetic_rows)]
        chemical = [row["chem"][ix[drugs]] for row, ix in zip(entries, chemical_rows)]
        other = [i for i in range(len(entries)) if i not in (a, b)]
        genetic_mean = np.mean([genetic[i] for i in other], axis=0) / scale
        drug_mean = np.mean([chemical[i] for i in other], axis=0) / scale
        query = {"x": tensor(entries[0]["dx"][chemical_rows[0][drugs]]), "mean": tensor(drug_mean)}
        embeddings = tensor(entries[0]["gx"][genetic_rows[0][selected_ids]])
        supports = [
            {"genetic": {"x": embeddings, "mean": tensor(genetic_mean),
                         "delta": tensor((genetic[i] / scale - genetic_mean) * mask)}}
            for i in (a, b)
        ]
        yield supports, query, tensor(np.stack([chemical[a], chemical[b]]))

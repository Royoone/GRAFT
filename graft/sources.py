from __future__ import annotations

import numpy as np

from .readout import indexed, positions, same_genes


EMBEDDING_DIM = 256
MIN_GENES = 50


def load_sources(files, *, training=False, uniform_weights=False):
    sources = {}
    panel = None
    for cell, path in files.items():
        with np.load(path, allow_pickle=False) as archive:
            genes = archive["genes"]
            indexed(genes, f"{cell} genes")
            genes = genes.astype(str)
            if len(genes) < MIN_GENES:
                raise ValueError(f"{cell}: at least {MIN_GENES} aligned readout genes are required.")
            if panel is None:
                panel = genes
            same_genes(panel, genes, str(path))
            row = {"genes": panel}
            for prefix, id_key, index_key, response_key, embedding_key in (
                ("genetic", "ids", "gi", "gen", "gx"),
                ("chemical", "drugs", "di", "chem", "dx"),
            ):
                names = archive[f"{prefix}_names"]
                lookup = indexed(names, f"{cell} {prefix} IDs")
                if len(names) < 2:
                    raise ValueError(f"{cell}: at least two {prefix} rows are required.")
                row[id_key], row[index_key] = names.astype(str), lookup
                for key, field, width in (
                    (response_key, "native", len(panel)), (embedding_key, "embeddings", EMBEDDING_DIM)
                ):
                    matrix = archive[f"{prefix}_{field}"]
                    if matrix.shape != (len(names), width) or matrix.dtype != np.float32 or not np.isfinite(matrix).all():
                        raise ValueError(f"{cell} {prefix}_{field}: expected finite float32 with shape {(len(names), width)}.")
                    row[key] = matrix
            if training:
                if uniform_weights:
                    weights = np.full(row["chem"].shape, 1 / len(panel), dtype=np.float32)
                else:
                    if "weights_rest" not in archive:
                        raise ValueError(f"{cell} has no weights_rest. Supply gene weights or use --uniform-weights.")
                    weights = archive["weights_rest"]
                    if (weights.shape != row["chem"].shape or weights.dtype != np.float32
                            or not np.isfinite(weights).all() or (weights < 0).any()
                            or not np.allclose(weights.sum(1), 1, atol=1e-5, rtol=1e-5)):
                        raise ValueError(f"{cell} weights_rest must be finite, nonnegative float32 with one unit-sum row per drug.")
                row["weights_rest"] = weights
        sources[cell] = row
    return sources


def shared(sources, key):
    return np.array(sorted(set.intersection(*(set(source[key]) for source in sources.values()))), dtype=str)


def reference(sources, key, response, embedding):
    ids = np.array(sorted(set.union(*(set(source[key]) for source in sources.values()))), dtype=str)
    means, embeddings = [], []
    for name in ids:
        available = [(source, source[key][name]) for source in sources.values() if name in source[key]]
        means.append(np.mean([source[response][i] for source, i in available], axis=0))
        embeddings.append(available[0][0][embedding][available[0][1]])
    return indexed(ids, "Source reference IDs"), np.stack(means), np.stack(embeddings)


def validate_identity_embeddings(sources):
    for ids, embed in (("ids", "gx"), ("drugs", "dx")):
        seen = {}
        for cell, source in sources.items():
            for name, vector in zip(source[ids], source[embed]):
                exact = seen.setdefault(name, vector)
                if not np.allclose(exact, vector, atol=1e-5, rtol=1e-5):
                    raise ValueError(f"{cell}: conflicting frozen embedding for {name!r}.")

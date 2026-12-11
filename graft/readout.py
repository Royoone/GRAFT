import csv
import hashlib
import os
import tempfile
from collections import defaultdict
from pathlib import Path
from typing import NamedTuple

import numpy as np


SOURCE_CELLS = ("A375", "A549", "HT29", "MCF7", "PC3")
ALPHA = 0.25
PLS_COMPONENTS = 2
CORRECTION_SETTINGS = {"external": (0.5, 1.5), "lincs": (1.0, 1.25)}
GAIN, RIDGE_FACTOR = CORRECTION_SETTINGS["external"]
ASSETS = Path(__file__).resolve().parent.parent / "assets"
DEFAULT_SOURCES = ASSETS / "sources"
DEFAULT_TEMPLATE = ASSETS / "catalogue_template.npz"


class Source(NamedTuple):
    perturbations: dict
    drugs: dict
    genetics: np.ndarray
    chemicals: np.ndarray


def sha256(path):
    checksum = hashlib.sha256()
    with path.open("rb") as file:
        for block in iter(lambda: file.read(1024 * 1024), b""):
            checksum.update(block)
    return checksum.hexdigest()


def indexed(axis, label):
    if axis.ndim != 1 or axis.dtype.kind not in "US":
        raise ValueError(f"{label} must be a one-dimensional string array.")
    result = {name: i for i, name in enumerate(axis.astype(str))}
    if any(not name or name != name.strip() for name in result):
        raise ValueError(f"{label} contains empty or padded identifiers.")
    if len(result) != len(axis):
        raise ValueError(f"{label} contains duplicate identifiers.")
    return result


def positions(index, ids):
    return np.fromiter((index[name] for name in ids), dtype=np.intp, count=len(ids))


def same_genes(target, other, label):
    if not np.array_equal(target, other):
        raise ValueError(f"The readout gene identifiers or their order differ in {label}.")


def read_mask(values, genes, label):
    if values.shape != genes.shape or not np.isin(values, [0, 1]).all() or not values.any():
        raise ValueError(f"Invalid {label}: expected one boolean per readout gene and at least one measured gene.")
    return values.astype(bool)


def target_panel(path):
    with np.load(path, allow_pickle=False) as data:
        ids, genes, raw = data["genetic_names"], data["genes"], data["genetic_native"]
        indexed(ids, "Target perturbations")
        indexed(genes, "Target readout genes")
        if raw.shape != (len(ids), len(genes)) or not np.isfinite(raw).all():
            raise ValueError("Invalid target genetic_native matrix.")
        if "measured_gene_mask" in data:
            mask = read_mask(data["measured_gene_mask"], genes, "measured_gene_mask")
        else:
            mask = (raw != 0).any(axis=0)
    if mask.shape != genes.shape or not mask.any():
        raise ValueError("Supply a nonempty measured_gene_mask, also for an all-zero target.")
    return ids.astype(str), genes.astype(str), raw, mask


def read_source(path, target_genes):
    with np.load(path, allow_pickle=False) as data:
        same_genes(target_genes, data["genes"].astype(str), path.name)
        gi = indexed(data["genetic_names"], "Source perturbations")
        di = indexed(data["chemical_names"], "Source drugs")
        gen, chem = data["genetic_native"], data["chemical_native"]
    if gen.shape != (len(gi), len(target_genes)) or chem.shape != (len(di), len(target_genes)):
        raise ValueError(f"Invalid source assay dimensions in {path.name}.")
    return Source(gi, di, gen, chem)


def read_template(path, names, genes):
    with np.load(path, allow_pickle=False) as data:
        same_genes(genes, data["genes"].astype(str), path.name)
        index = indexed(data["names"], "Template drugs")
        if any(name not in index for name in names):
            raise ValueError(f"Unknown template record: {next(n for n in names if n not in index)}")
        matrix = data["template"]
        if matrix.shape != (len(index), len(genes)):
            raise ValueError("Invalid template dimensions.")
        selected = np.asarray(matrix[positions(index, names)], dtype=np.float32)
    if not np.isfinite(selected).all():
        raise ValueError("Nonfinite values in requested template records.")
    return selected


def pls_weights(gram, rhs):
    # Two conjugate-gradient steps recover the PLS1 coefficients.
    weight = np.zeros_like(rhs)
    residual = rhs.copy()
    direction = rhs.copy()
    rr = (residual**2).sum(axis=0)
    for _ in range(PLS_COMPONENTS):
        product = gram @ direction
        denom = (direction * product).sum(axis=0)
        step = np.divide(rr, denom, out=np.zeros_like(rr), where=denom > 1e-20)
        weight += direction * step
        residual -= product * step
        next_rr = (residual**2).sum(axis=0)
        ratio = np.divide(next_rr, rr, out=np.zeros_like(rr), where=rr > 1e-20)
        direction = residual + direction * ratio
        rr = next_rr
    return weight.astype(np.float32)


def normalize(raw):
    raw = np.asarray(raw, dtype=np.float32)
    rms = np.sqrt(np.mean(np.square(raw, dtype=np.float64), axis=(-2, -1), keepdims=True))
    return (raw / np.maximum(rms, 1e-12)).astype(np.float32)


def fit_weights(genetics, chemicals, *, gain=GAIN, ridge_factor=RIDGE_FACTOR):
    if not np.isfinite(genetics).all() or not np.isfinite(chemicals).all():
        raise ValueError("Nonfinite source values on the selected panel.")
    xs = normalize(genetics)
    chemical = np.asarray(chemicals, dtype=np.float32)
    s, k, g = xs.shape
    reference = xs.mean(axis=0)
    yc = chemical - chemical.mean(axis=0)
    z = xs - reference
    flat = np.ascontiguousarray(z.transpose(1, 0, 2)).reshape(k, s * g)
    labels = np.ascontiguousarray(yc.transpose(1, 0, 2)).reshape(yc.shape[1], s * g)
    gram = (flat @ flat.T).astype(np.float64) / (s * g)
    rhs = (flat @ labels.T).astype(np.float64) / (s * g)
    pls = pls_weights(gram, rhs).T
    mean_shift = xs.mean(axis=1) - reference.mean(axis=0)
    energy = np.sum(mean_shift.astype(np.float64)**2)
    slope = (np.einsum("sg,sdg->d", mean_shift, yc) / max(ridge_factor * energy, 1e-10)).astype(np.float32)
    weights = gain * (ALPHA * pls + (1 - ALPHA) * slope[:, None] / k)
    return weights, reference


def save(path, **arrays):
    if path.suffix.lower() != ".npz":
        raise ValueError("Output files must have an .npz extension.")
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, suffix=".npz", delete=False) as tmp:
        tmp_path = Path(tmp.name)
    try:
        np.savez_compressed(tmp_path, **arrays)
        os.link(tmp_path, path)
    finally:
        if tmp_path.exists():
            tmp_path.unlink()


def source_files(directory, cells=None):
    if not directory.is_dir():
        raise FileNotFoundError(f"Source directory not found: {directory}")
    if cells is None:
        found = sorted(p.stem for p in directory.glob("*.npz") if p.is_file())
        cells = SOURCE_CELLS if set(found) == set(SOURCE_CELLS) else found
    if not cells or len(set(cells)) != len(cells):
        raise ValueError("Specify a nonempty list of distinct source contexts.")
    if any(not cell or cell in (".", "..") or "/" in cell or "\\" in cell for cell in cells):
        raise ValueError("Source context IDs must be file stems without path separators.")
    files = {cell: directory / f"{cell}.npz" for cell in cells}
    for file in files.values():
        if not file.is_file():
            raise FileNotFoundError(f"Missing source file: {file}")
    return files


def compile_panel(args):
    gain, ridge_factor = CORRECTION_SETTINGS[args.target_context]
    ids, genes, _, mask = target_panel(args.target)
    with args.queries.open(newline="", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        if "drug" not in (reader.fieldnames or []):
            raise ValueError("Query CSV requires a drug column.")
        names = np.array([row["drug"] for row in reader], dtype=str)
    if not len(names):
        raise ValueError("Specify at least one query drug.")
    indexed(names, "Query drugs")
    intercept = read_template(args.template, names, genes)
    files = source_files(args.sources, args.source_cells)
    with np.load(args.template, allow_pickle=False) as template:
        if "source_cells" in template and tuple(template["source_cells"].astype(str)) != tuple(files):
            raise ValueError("The template was built for a different ordered source set.")
        if "source_sha256" in template and tuple(template["source_sha256"]) != tuple(sha256(path) for path in files.values()):
            raise ValueError("One or more source files differ from those used to build the template.")
    sources = [read_source(path, genes) for path in files.values()]
    donors = np.array(sorted(set(ids).intersection(*(source.perturbations for source in sources))), dtype=str)
    weights = np.zeros((len(names), len(donors)), dtype=np.float32)
    if len(donors) >= 2:
        panels = [source.genetics[positions(source.perturbations, donors)][:, mask] for source in sources]
        groups = defaultdict(list)
        for row, drug in enumerate(names):
            members = tuple(i for i, source in enumerate(sources) if drug in source.drugs)
            groups[members].append(row)
        for members, rows in groups.items():
            if len(members) < 2:
                continue
            genetics = np.stack([panels[i] for i in members])
            for start in range(0, len(rows), 512):
                ix = np.array(rows[start:start + 512])
                chemicals = np.stack([
                    sources[i].chemicals[positions(sources[i].drugs, names[ix])][:, mask] for i in members
                ])
                weights[ix], reference = fit_weights(genetics, chemicals, gain=gain, ridge_factor=ridge_factor)
                intercept[np.ix_(ix, mask)] -= weights[ix] @ reference
    save(args.output, names=names, genes=genes, donors=donors, mask=mask,
         intercept=intercept, weights=weights, gain=gain, alpha=ALPHA,
         pls_components=PLS_COMPONENTS, ridge_factor=ridge_factor)
    print(f"Compiled {len(names)} drugs and {len(donors)} shared genetic perturbations: {args.output}")


def validate_settings(model):
    alpha = model["alpha"]
    components = model.get("pls_components", np.asarray(PLS_COMPONENTS))
    for key, value, expected in (("alpha", alpha, ALPHA), ("pls_components", components, PLS_COMPONENTS)):
        if value.shape != () or value.item() != expected:
            raise ValueError(f"GRAFT requires {key}={expected}.")
    gain = model["gain"]
    ridge_factor = model.get("ridge_factor", np.asarray(RIDGE_FACTOR))
    if gain.shape != () or ridge_factor.shape != ():
        raise ValueError("The calibration values must be scalars.")
    settings = (gain.item(), ridge_factor.item())
    if settings not in CORRECTION_SETTINGS.values():
        raise ValueError("The compiled panel does not match a supported target context.")
    return settings


def predict(args):
    ids, genes, raw, mask = target_panel(args.target)
    with np.load(args.model, allow_pickle=False) as model:
        gain, ridge_factor = validate_settings(model)
        same_genes(genes, model["genes"].astype(str), args.model.name)
        if not np.array_equal(mask, read_mask(model["mask"], genes, "compiled mask")):
            raise ValueError("Readout mask differs from the compiled model.")
        donors, names = model["donors"].astype(str), model["names"].astype(str)
        indexed(donors, "Compiled perturbations")
        lookup = indexed(ids, "Target perturbations")
        if any(name not in lookup for name in donors):
            raise ValueError("A compiled genetic perturbation is missing from the target.")
        values, weights = model["intercept"], model["weights"]
        if names.ndim != 1 or values.shape != (len(names), len(genes)) or weights.shape != (len(names), len(donors)):
            raise ValueError("Invalid compiled model dimensions.")
        if values.dtype.kind != "f" or weights.dtype.kind != "f":
            raise ValueError("Compiled model coefficients must be floating-point arrays.")
        if not np.isfinite(values).all() or not np.isfinite(weights).all():
            raise ValueError("Nonfinite compiled model coefficients.")
        if len(donors):
            panel = np.asarray(raw[positions(lookup, donors)][:, mask], dtype=np.float32)
            # Match the release's scalar RMS rounding.
            rms = np.sqrt(np.mean(np.square(panel, dtype=np.float64)))
            normalized = (panel / max(rms, 1e-12)).astype(np.float32)
            values[:, mask] += weights @ normalized
    save(args.output, names=names, genes=genes, prediction=values, gain=gain, alpha=ALPHA,
         ridge_factor=ridge_factor, pls_components=PLS_COMPONENTS)
    print(f"Predicted {len(names)} drugs × {len(genes)} genes: {args.output}")

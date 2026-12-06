from __future__ import annotations

import hashlib
import json
import os
import tempfile
from copy import deepcopy
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from .episodes import paired_episodes, population_data, population_episode
from .model import GRAFT
from .readout import positions, save, sha256, source_files
from .sources import load_sources, reference, shared, validate_identity_embeddings


SEEDS = (52, 229, 564)
POPULATION_STEPS = 200
PAIRED_STEPS = 480


def configure_device(requested, threads):
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    device = "cuda" if requested == "auto" and torch.cuda.is_available() else requested
    if device == "auto":
        device = "cpu"
    if device == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA was requested, but it is not available to PyTorch.")
    torch.set_num_threads(threads)
    torch.set_float32_matmul_precision("highest")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    return torch.device(device)


def centered_cosine_loss(pred, truth):
    pred = pred - pred.mean(-1, keepdim=True)
    truth = truth - truth.mean(-1, keepdim=True)
    return (1 - F.cosine_similarity(pred, truth, dim=-1, eps=1e-8)).mean()


def top_loss(pred, truth, count):
    genes = truth.abs().topk(count, dim=-1).indices
    return centered_cosine_loss(pred.gather(-1, genes), truth.gather(-1, genes))


def update(model, optimizer, loss):
    if not torch.isfinite(loss):
        raise ValueError("Training produced a nonfinite loss.")
    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
    optimizer.step()


def _fit(sources, data, scale, seed, args, device, directory, source_hashes):
    model = GRAFT(genes=len(next(iter(sources.values()))["genes"]), seed=seed).to(device).train()
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.001, weight_decay=1e-5)
    rng = np.random.default_rng(seed + 1849)
    episode_hash = hashlib.sha256()
    trace = []
    for step in range(args.population_steps):
        cell, indices, supports, query, truth, weights = population_episode(data, scale, rng, step, device)
        episode_hash.update(cell.encode())
        episode_hash.update(indices.tobytes())
        predicted = model(query, model.encode(supports))
        mse = ((predicted - truth).square() * weights).sum(-1).mean()
        loss = 0.5 * mse + 0.25 * centered_cosine_loss(predicted, truth)
        update(model, optimizer, loss)
        if (step + 1) % 50 == 0 or step + 1 == args.population_steps:
            trace.append([step + 1, loss.item()])
            print(f"Seed {seed}, population step {step + 1}/{args.population_steps}, loss {loss.item():.5f}", flush=True)

    teacher = deepcopy(model).eval().requires_grad_(False)
    optimizer = torch.optim.AdamW(model.parameters(), lr=2e-5, weight_decay=1e-4)
    for step, (supports, query, truth) in enumerate(paired_episodes(sources, scale, seed, args.paired_steps, device), 1):
        with torch.no_grad():
            fixed = torch.stack([teacher(query, teacher.encode(s)) * scale for s in supports])
        predicted = torch.stack([model(query, model.encode(s)) * scale for s in supports])
        pair_error = (((predicted[0] - predicted[1]) - (truth[0] - truth[1])) / scale).square().mean()
        teacher_error = ((predicted - fixed) / scale).square().mean()
        loss = pair_error + 0.5 * teacher_error + 0.2 * top_loss(predicted, truth, 20) + 0.05 * top_loss(predicted, truth, 50)
        update(model, optimizer, loss)
        if step % 40 == 0 or step == args.paired_steps:
            trace.append([args.population_steps + step, loss.item()])
            print(f"Seed {seed}, paired step {step}/{args.paired_steps}, loss {loss.item():.5f}", flush=True)

    path = directory / f"seed{seed}.pt"
    torch.save({name: weight.detach().cpu() for name, weight in model.state_dict().items()}, path)
    record = {
        "architecture": "GRAFT-Transformer-FiLM",
        "seed": seed,
        "scale": float(scale),
        "source_cells": list(sources),
        "source_sha256": source_hashes,
        "source_episode_sha256": episode_hash.hexdigest(),
        "population_steps": args.population_steps,
        "paired_steps": args.paired_steps,
        "population_centered_cosine_weight": 0.25,
        "uniform_weights": args.uniform_weights,
        "parameters": sum(p.numel() for p in model.parameters()),
        "checkpoint_sha256": sha256(path),
        "device": str(device),
        "torch": str(torch.__version__),
        "traces": trace,
    }
    path.with_suffix(".json").write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")


def train(args):
    paths = source_files(args.sources, args.source_cells)
    if len(paths) < 3:
        raise ValueError("Paired training requires at least three distinct source contexts.")
    if args.checkpoints.exists():
        raise FileExistsError(f"Checkpoint directory already exists: {args.checkpoints}")
    device = configure_device(args.device, args.threads)
    sources = load_sources(paths, training=True, uniform_weights=args.uniform_weights)
    validate_identity_embeddings(sources)
    if len(shared(sources, "gi")) < 2 or not len(shared(sources, "di")):
        raise ValueError("Training requires at least two genetic perturbations and one drug shared across all sources.")
    data, scale = population_data(sources)
    source_hashes = {cell: sha256(path) for cell, path in paths.items()}
    args.checkpoints.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=args.checkpoints.parent) as staging:
        directory = Path(staging) / "checkpoints"
        directory.mkdir()
        for seed in args.seeds:
            _fit(sources, data, scale, seed, args, device, directory, source_hashes)
        if args.checkpoints.exists():
            raise FileExistsError(f"Checkpoint directory already exists: {args.checkpoints}")
        os.rename(directory, args.checkpoints)
    print(f"Saved {len(args.seeds)} checkpoints: {args.checkpoints}")


def load_model(path, seed, genes, files, hashes, device):
    metadata = json.loads(path.with_suffix(".json").read_text(encoding="utf-8"))
    if metadata.get("seed") != seed or tuple(metadata.get("source_cells", ())) != tuple(files):
        raise ValueError(f"Seed or ordered source-context mismatch: {path}")
    if "source_sha256" in metadata and metadata["source_sha256"] != hashes:
        raise ValueError(f"Source-file digest mismatch: {path}")
    if metadata.get("checkpoint_sha256") != sha256(path):
        raise ValueError(f"Checkpoint digest mismatch: {path}")
    scale = np.float32(metadata["scale"])
    if not np.isfinite(scale) or scale <= 0:
        raise ValueError(f"Invalid checkpoint response scale: {path}")
    model = GRAFT(genes=genes, seed=seed).to(device).eval()
    model.load_state_dict(torch.load(path, map_location=device, weights_only=True), strict=True)
    return model, scale


@torch.inference_mode()
def build_template(args):
    if args.output.exists():
        raise FileExistsError(f"Template already exists: {args.output}")
    paths = source_files(args.sources, args.source_cells)
    sources = load_sources(paths)
    validate_identity_embeddings(sources)
    genes = next(iter(sources.values()))["genes"]
    ids = shared(sources, "gi")
    if len(ids) < 2:
        raise ValueError("Template construction requires at least two common genetic perturbations.")
    genetic_index, genetic_mean, genetic_embeddings = reference(sources, "gi", "gen", "gx")
    drugs, drug_mean, drug_embeddings = reference(sources, "di", "chem", "dx")
    chosen = positions(genetic_index, ids)
    hashes = {cell: sha256(path) for cell, path in paths.items()}
    device = configure_device(args.device, args.threads)
    total = np.zeros((len(drugs), len(genes)), dtype=np.float64)

    def tensor(values):
        return torch.as_tensor(values, dtype=torch.float32, device=device)

    for seed in args.seeds:
        file = args.checkpoints / f"seed{seed}.pt"
        model, scale = load_model(file, seed, len(genes), paths, hashes, device)
        mean = genetic_mean[chosen] / scale
        support = {"genetic": {"x": tensor(genetic_embeddings[chosen]), "mean": tensor(mean), "delta": tensor(-mean)}}
        state = model.encode(support)
        for left in range(0, len(drugs), 512):
            rows = slice(left, left + 512)
            query = {"x": tensor(drug_embeddings[rows]), "mean": tensor(drug_mean[rows] / scale)}
            total[rows] += (model(query, state) * scale).cpu().numpy()
        print(f"Evaluated checkpoint seed {seed}", flush=True)
    template = (total / len(args.seeds)).astype(np.float32)
    if not np.isfinite(template).all():
        raise ValueError("Template construction produced nonfinite predictions.")
    save(args.output, names=np.array(tuple(drugs), dtype=str), genes=genes, donors=ids, template=template,
         source_cells=np.array(tuple(paths), dtype=str), source_sha256=np.array(tuple(hashes.values()), dtype=str),
         seeds=np.array(args.seeds))
    print(f"Built {len(drugs)} drug templates × {len(genes)} genes: {args.output}")

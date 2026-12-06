from pathlib import Path
from subprocess import run
import sys
from tempfile import TemporaryDirectory

import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def call(*args):
    run([sys.executable, *map(str, args)], cwd=ROOT, check=True)


def workflow(folder, genes, sources=None, template=None):
    source_options = [] if sources is None else ["--sources", sources, "--template", template]
    call("-m", "graft", "compile", "--target", folder / "target.npz", "--queries", folder / "queries.csv",
         "--output", folder / "panel.npz", *source_options)
    call("-m", "graft", "predict", "--model", folder / "panel.npz", "--target", folder / "target.npz",
         "--output", folder / "prediction.npz")
    if template is None:
        template = ROOT / "assets" / "catalogue_template.npz"
    with (np.load(folder / "prediction.npz", allow_pickle=False) as result,
          np.load(folder / "target.npz", allow_pickle=False) as target,
          np.load(template, allow_pickle=False) as ref):
        values = result["prediction"]
        assert values.shape == (5, genes) and np.isfinite(values).all()
        indices = {name: i for i, name in enumerate(ref["names"])}
        expected = ref["template"][[indices[name] for name in result["names"]]]
        mask = target["measured_gene_mask"]
        np.testing.assert_array_equal(values[:, ~mask], expected[:, ~mask])
        assert np.any(values[:, mask] != expected[:, mask])
        if sources is not None:
            assert result["names"][-1] == "unique_source_A"
            np.testing.assert_array_equal(values[-1], expected[-1])


def main():
    with TemporaryDirectory(prefix="graft-smoke-") as temporary:
        output = Path(temporary)
        frozen = output / "frozen"
        call(ROOT / "examples" / "make_inputs.py", "frozen", "--output", frozen)
        workflow(frozen, 976)

        fresh = output / "fresh"
        call(ROOT / "examples" / "make_inputs.py", "fresh", "--output", fresh)
        sources = fresh / "sources"
        checkpoints = fresh / "checkpoints"
        template = fresh / "catalogue.npz"
        call("-m", "graft", "train", "--sources", sources, "--checkpoints", checkpoints, "--device", "cpu",
             "--seeds", 52, "--population-steps", 2, "--paired-steps", 3)
        call("-m", "graft", "template", "--sources", sources, "--checkpoints", checkpoints, "--device", "cpu",
             "--seeds", 52, "--output", template)
        workflow(fresh, 64, sources, template)
    print("Both GRAFT workflows passed.")


if __name__ == "__main__":
    main()

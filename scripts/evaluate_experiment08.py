"""Evaluate completed (or timed-out) Experiment 08 Joint Shielding + EFG runs.

Runs neural-network inference on GPU/CPU to produce SHA-256-stamped .npz prediction caches
(requiring only torch/numpy/ase/graph-pes/e3nn — no pandas required), then scores MS and EFG
physical NMR parameters via Soprano 0.11.4 into metrics.csv. If Soprano is unavailable in
the GPU environment, the .npz caches are still written so `--score-from-cache` can finish
locally in seconds.
"""
from __future__ import annotations

import argparse
import csv
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.chdir(ROOT)

import nmr_helpers  # noqa: F401
import numpy as np
import torch
from ase import Atoms
from ase.io import read
from e3nn.io import CartesianTensor
from graph_pes.atomic_graph import AtomicGraph

from nmr_helpers.experiment07 import sha
from scripts.experiment08 import audit_export, check_files, manifest


from functools import lru_cache


@lru_cache(maxsize=1)
def _cartesian_basis():
    ct = CartesianTensor("ij=ji")
    rtp = ct.reduced_tensor_products(torch.zeros(3, 3, dtype=torch.float64))
    return ct, rtp


def reconstruct_joint(coefficients: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(N, 11) [MS_0e, MS_2e x5, EFG_2e x5] -> (ms_3x3 [ppm], efg_3x3 [au])."""
    c = np.asarray(coefficients, dtype=np.float64)
    if c.ndim != 2 or c.shape[1] != 11:
        raise ValueError(f"Expected (N, 11) joint irreps, got {c.shape}")
    ct, rtp = _cartesian_basis()
    ms = ct.to_cartesian(torch.from_numpy(c[:, :6]), rtp=rtp).numpy()
    zeros = np.zeros((len(c), 1), dtype=np.float64)
    efg = ct.to_cartesian(torch.from_numpy(np.concatenate([zeros, c[:, 6:11]], axis=1)), rtp=rtp).numpy()
    return ms, efg


def extract_ms_soprano(ms_tensors: np.ndarray, atomic_numbers: np.ndarray) -> dict[str, np.ndarray]:
    from soprano.properties.nmr import MSAnisotropy, MSAsymmetry, MSIsotropy, MSSkew

    t = np.asarray(ms_tensors, dtype=np.float64).reshape(-1, 3, 3)
    t = 0.5 * (t + np.swapaxes(t, -1, -2))
    z = np.asarray(atomic_numbers, dtype=np.int64)
    atoms = Atoms(numbers=z)
    atoms.set_array("ms", t.reshape(len(z), 9))
    iso = np.asarray(MSIsotropy.get(atoms), dtype=np.float64)
    aniso = np.asarray(MSAnisotropy.get(atoms), dtype=np.float64)
    eta = np.asarray(MSAsymmetry.get(atoms), dtype=np.float64)
    skew = np.asarray(MSSkew.get(atoms), dtype=np.float64)
    return {
        "isotropy": iso,
        "anisotropy": aniso,
        "abs_anisotropy": np.abs(aniso),
        "asymmetry": eta,
        "skew": skew,
    }


def extract_efg_soprano(efg_tensors: np.ndarray, atomic_numbers: np.ndarray) -> dict[str, np.ndarray]:
    from soprano.properties.nmr import EFGAsymmetry, EFGQuadrupolarConstant, EFGVzz

    t = np.asarray(efg_tensors, dtype=np.float64).reshape(-1, 3, 3)
    z = np.asarray(atomic_numbers, dtype=np.int64)
    atoms = Atoms(numbers=z)
    atoms.set_array("efg", t.reshape(len(z), 9))
    cq_mhz = np.asarray(EFGQuadrupolarConstant.get(atoms), dtype=np.float64) / 1e6
    eta_q = np.asarray(EFGAsymmetry.get(atoms), dtype=np.float64)
    vzz_au = np.asarray(EFGVzz.get(atoms), dtype=np.float64)
    return {
        "cq_mhz": cq_mhz,
        "abs_cq_mhz": np.abs(cq_mhz),
        "eta_q": eta_q,
        "vzz_au": vzz_au,
        "abs_vzz_au": np.abs(vzz_au),
    }


def find_runs(allow_missing: bool = False, include_timed_out: bool = False) -> list[tuple[dict, Path, str]]:
    rows = []
    for row in manifest()["runs"]:
        candidates = [
            p
            for base in (ROOT / "graph-pes-results" / "08-JointShieldingEFG", ROOT / "graph-pes-results")
            for p in sorted(base.glob(row["name"] + "-*"))
            if p.is_dir()
        ]
        completed = [p for p in candidates if (p / "experiment08-complete.json").exists()]
        if len(completed) == 1:
            rows.append((row, completed[0], "completed"))
            continue
        if include_timed_out and not completed:
            partial = [
                p
                for p in candidates
                if (p / "model.pt").exists()
                and (p / "checkpoints/best.ckpt").exists()
                and (p / "checkpoints/last.ckpt").exists()
            ]
            if len(partial) == 1:
                print(f"INCLUDING TIMED-OUT RUN {partial[0].name} (no experiment08-complete.json)", flush=True)
                rows.append((row, partial[0], "timed_out"))
                continue
        if allow_missing:
            print(f"SKIPPING {row['name']}: no usable run yet (found {candidates})", flush=True)
            continue
        raise ValueError(f"{row['name']}: expected one completed run, found completed={completed}, all={candidates}")
    return rows


@lru_cache(maxsize=4)
def _load_split_graphs(split: str, cutoff: float):
    """Read extxyz, build neighbor-list AtomicGraphs, and verify target reconstruction ONCE per split."""
    split_path = ROOT / f"data/nmr_joint/{split}.xyz"
    data_sha = sha(split_path)
    frames = read(split_path, ":")
    graphs = [AtomicGraph.from_ase(a, cutoff=cutoff) for a in frames]
    target_joint = np.concatenate([np.asarray(a.arrays["Joint_NMR_Irreps"], dtype=np.float64) for a in frames], axis=0)
    ms = np.concatenate([np.asarray(a.arrays["ms"], dtype=np.float64).reshape(-1, 3, 3) for a in frames], axis=0)
    sym_ms = 0.5 * (ms + ms.transpose(0, 2, 1))
    efg = np.concatenate([np.asarray(a.arrays["efg"], dtype=np.float64).reshape(-1, 3, 3) for a in frames], axis=0)
    z = np.concatenate([a.numbers for a in frames], axis=0)
    rec_ms, rec_efg = reconstruct_joint(target_joint)
    np.testing.assert_allclose(rec_ms, sym_ms, atol=1e-5, rtol=1e-6)
    np.testing.assert_allclose(rec_efg, efg, atol=1e-5, rtol=1e-6)
    return data_sha, graphs, sym_ms, efg, z


@torch.no_grad()
def predict_split(
    run_dir: Path,
    method: str,
    n: int,
    split: str,
    device: str,
    cache_dir: Path,
    run_status: str,
    best_epoch: int,
    final_epoch: int,
) -> dict[str, np.ndarray]:
    split_path = ROOT / f"data/nmr_joint/{split}.xyz"
    data_sha = sha(split_path)
    model_sha = sha(run_dir / "model.pt")
    cache_file = cache_dir / f"{run_dir.name}-{split}.npz"

    if cache_file.exists():
        cached = np.load(cache_file, allow_pickle=False)
        if str(cached["model_sha256"]) == model_sha and str(cached["data_sha256"]) == data_sha:
            return {k: cached[k] for k in ("pred_coeffs", "true_ms", "true_efg", "Z")}

    model, _, _ = audit_export(run_dir)
    model = model.to(device).eval()
    data_sha, graphs, sym_ms, efg, z = _load_split_graphs(split, float(model.cutoff))
    preds = []
    for graph in graphs:
        pred = model(graph.to(device))["tensor"].detach().cpu().numpy()
        assert pred.shape == (len(graph.Z), 11) and np.isfinite(pred).all()
        preds.append(pred)

    arrays = {
        "pred_coeffs": np.concatenate(preds, axis=0),
        "true_ms": sym_ms,
        "true_efg": efg,
        "Z": z,
    }
    cache_dir.mkdir(parents=True, exist_ok=True)
    np.savez(
        cache_file,
        **arrays,
        model_sha256=np.array(model_sha),
        data_sha256=np.array(data_sha),
        method=np.array(method),
        n=np.array(n, dtype=np.int64),
        split=np.array(split),
        device=np.array(device),
        status=np.array(run_status),
        best_epoch=np.array(best_epoch, dtype=np.int64),
        final_epoch=np.array(final_epoch, dtype=np.int64),
    )
    return arrays


def score_joint(arrays: dict[str, np.ndarray]) -> list[dict]:
    pred_ms, pred_efg = reconstruct_joint(arrays["pred_coeffs"])
    z = arrays["Z"]
    ref_ms = extract_ms_soprano(arrays["true_ms"], z)
    got_ms = extract_ms_soprano(pred_ms, z)
    ref_efg = extract_efg_soprano(arrays["true_efg"], z)
    got_efg = extract_efg_soprano(pred_efg, z)

    records = []
    for element, elem_z in (("Si", 14), ("O", 8)):
        mask = z == elem_z
        for q, unit in (
            ("isotropy", "ppm"),
            ("abs_anisotropy", "ppm"),
            ("anisotropy", "ppm"),
            ("asymmetry", "dimensionless"),
            ("skew", "dimensionless"),
        ):
            err = got_ms[q][mask] - ref_ms[q][mask]
            records.append(
                {
                    "tensor": "ms",
                    "element": element,
                    "quantity": q,
                    "unit": unit,
                    "atoms": int(mask.sum()),
                    "rmse": float(np.sqrt(np.mean(err ** 2))),
                    "mae": float(np.mean(np.abs(err))),
                }
            )
        for q, unit in (
            ("abs_cq_mhz", "MHz"),
            ("cq_mhz", "MHz"),
            ("eta_q", "dimensionless"),
            ("abs_vzz_au", "au"),
            ("vzz_au", "au"),
        ):
            err = got_efg[q][mask] - ref_efg[q][mask]
            records.append(
                {
                    "tensor": "efg",
                    "element": element,
                    "quantity": q,
                    "unit": unit,
                    "atoms": int(mask.sum()),
                    "rmse": float(np.sqrt(np.mean(err ** 2))),
                    "mae": float(np.mean(np.abs(err))),
                }
            )
    return records


def write_metrics_csv(rows: list[dict], out_csv: Path) -> None:
    if not rows:
        return
    with out_csv.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    print(f"Saved {len(rows)} metric rows -> {out_csv}", flush=True)


def score_from_cache(output_dir: Path) -> None:
    cache_dir = output_dir / "predictions"
    files = sorted(cache_dir.glob("*.npz"))
    if not files:
        raise FileNotFoundError(f"No .npz prediction caches found in {cache_dir}")
    all_rows = []
    for npz_path in files:
        d = np.load(npz_path, allow_pickle=False)
        arrays = {k: d[k] for k in ("pred_coeffs", "true_ms", "true_efg", "Z")}
        split = str(d["split"])
        run_name = npz_path.stem[: -(len(split) + 1)]
        for rec in score_joint(arrays):
            all_rows.append(
                {
                    "backbone": "in-house",
                    "method": str(d["method"]),
                    "n": int(d["n"]),
                    "split": split,
                    "run_name": run_name,
                    "status": str(d["status"]) if "status" in d else "unknown",
                    "best_epoch": int(d["best_epoch"]) if "best_epoch" in d else -1,
                    "final_epoch": int(d["final_epoch"]) if "final_epoch" in d else -1,
                    **rec,
                }
            )
        print(f"Scored cache {npz_path.name}", flush=True)
    write_metrics_csv(all_rows, output_dir / "metrics.csv")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    parser.add_argument("--output", type=Path, default=ROOT / "experiments/08-JointShieldingEFG-data")
    parser.add_argument("--splits", nargs="+", default=["valid", "test"], choices=["valid", "test"])
    parser.add_argument("--allow-missing", action="store_true")
    parser.add_argument("--include-timed-out", action="store_true")
    parser.add_argument("--score-from-cache", action="store_true")
    args = parser.parse_args()

    if args.score_from_cache:
        score_from_cache(args.output)
        return

    check_files()
    runs = find_runs(allow_missing=args.allow_missing, include_timed_out=args.include_timed_out)
    args.output.mkdir(parents=True, exist_ok=True)
    cache_dir = args.output / "predictions"

    try:
        import soprano  # noqa: F401

        has_soprano = True
    except ImportError:
        has_soprano = False
        print("NOTE: soprano not installed in this env; writing .npz prediction caches only.", flush=True)

    all_rows = []
    for row, run_dir, run_status in runs:
        _, best, last = audit_export(run_dir)
        best_epoch = int(best["epoch"]) + 1
        final_epoch = int(last["epoch"]) + 1
        for split in args.splits:
            arrays = predict_split(
                run_dir, row["method"], row["n"], split, args.device, cache_dir, run_status, best_epoch, final_epoch
            )
            if has_soprano:
                for rec in score_joint(arrays):
                    all_rows.append(
                        {
                            "backbone": "in-house",
                            "method": row["method"],
                            "n": row["n"],
                            "split": split,
                            "run_name": run_dir.name,
                            "status": run_status,
                            "best_epoch": best_epoch,
                            "final_epoch": final_epoch,
                            **rec,
                        }
                    )
            print(f"Evaluated {run_dir.name} ({split}, status={run_status}, best={best_epoch}/{final_epoch})", flush=True)

    if has_soprano:
        write_metrics_csv(all_rows, args.output / "metrics.csv")
    else:
        print(f"All .npz caches saved in {cache_dir}. Run locally with --score-from-cache to generate metrics.csv.", flush=True)


if __name__ == "__main__":
    main()

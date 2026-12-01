"""Evaluate completed Experiment 08 (Joint Shielding + EFG) runs on valid and held-out test sets."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.chdir(ROOT)

import nmr_helpers  # noqa: F401
import numpy as np
import pandas as pd
import torch
from ase.io import read
from graph_pes.atomic_graph import AtomicGraph

from analysis_helpers.efg_parameters import extract_efg_soprano, reconstruct_joint
from analysis_helpers.nmr_parameters import extract_soprano
from nmr_helpers.experiment07 import sha
from scripts.experiment08 import audit_export, check_files, manifest


def find_completed_runs(allow_missing: bool = False, include_timed_out: bool = False) -> list[tuple[dict, Path, str]]:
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


@torch.no_grad()
def predict_split(
    run_dir: Path,
    method: str,
    n: int,
    split: str,
    device: str,
    cache_dir: Path,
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
    frames = read(split_path, ":")
    preds, true_ms_list, true_efg_list, z_list = [], [], [], []
    for atoms in frames:
        graph = AtomicGraph.from_ase(atoms, cutoff=float(model.cutoff)).to(device)
        pred = model(graph)["tensor"].detach().cpu().numpy()
        assert pred.shape == (len(atoms), 11) and np.isfinite(pred).all()
        target_joint = np.asarray(atoms.arrays["Joint_NMR_Irreps"], dtype=np.float64)
        ms = np.asarray(atoms.arrays["ms"], dtype=np.float64).reshape(-1, 3, 3)
        sym_ms = 0.5 * (ms + ms.transpose(0, 2, 1))
        efg = np.asarray(atoms.arrays["efg"], dtype=np.float64).reshape(-1, 3, 3)
        rec_ms, rec_efg = reconstruct_joint(target_joint)
        np.testing.assert_allclose(rec_ms, sym_ms, atol=1e-5, rtol=1e-6)
        np.testing.assert_allclose(rec_efg, efg, atol=1e-5, rtol=1e-6)
        preds.append(pred)
        true_ms_list.append(sym_ms)
        true_efg_list.append(efg)
        z_list.append(atoms.numbers)

    arrays = {
        "pred_coeffs": np.concatenate(preds, axis=0),
        "true_ms": np.concatenate(true_ms_list, axis=0),
        "true_efg": np.concatenate(true_efg_list, axis=0),
        "Z": np.concatenate(z_list, axis=0),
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
    )
    return arrays


def score_joint(arrays: dict[str, np.ndarray]) -> list[dict]:
    pred_ms, pred_efg = reconstruct_joint(arrays["pred_coeffs"])
    z = arrays["Z"]
    ref_ms = extract_soprano(arrays["true_ms"], z)
    got_ms = extract_soprano(pred_ms, z)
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
        ):
            ref_vals = np.abs(ref_ms["anisotropy"]) if q == "abs_anisotropy" else ref_ms[q]
            got_vals = np.abs(got_ms["anisotropy"]) if q == "abs_anisotropy" else got_ms[q]
            err = got_vals[mask] - ref_vals[mask]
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


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    parser.add_argument("--output", type=Path, default=ROOT / "experiments/08-JointShieldingEFG-data")
    parser.add_argument("--splits", nargs="+", default=["valid", "test"], choices=["valid", "test"])
    parser.add_argument("--allow-missing", action="store_true")
    parser.add_argument("--include-timed-out", action="store_true")
    args = parser.parse_args()

    check_files()
    runs = find_completed_runs(allow_missing=args.allow_missing, include_timed_out=args.include_timed_out)
    args.output.mkdir(parents=True, exist_ok=True)
    cache_dir = args.output / "predictions"

    all_rows = []
    for row, run_dir, run_status in runs:
        _, best, last = audit_export(run_dir)
        best_epoch = int(best["epoch"]) + 1
        final_epoch = int(last["epoch"]) + 1
        for split in args.splits:
            arrays = predict_split(run_dir, row["method"], row["n"], split, args.device, cache_dir)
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

    df = pd.DataFrame(all_rows)
    df.to_csv(args.output / "metrics.csv", index=False)
    print(f"Saved {len(df)} metric rows -> {args.output / 'metrics.csv'}", flush=True)


if __name__ == "__main__":
    main()

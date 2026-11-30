"""Generate Experiment 08 (in-house Joint Shielding + EFG) configs, manifest, and pending.tsv."""
from __future__ import annotations

import json
from pathlib import Path
import sys
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from nmr_helpers.experiment07 import sha
from nmr_helpers.joint_nmr import JOINT_LOSS_CONSTANTS

SIZES = [10, 50, 100, 200, 800]
METHODS = ["scratch", "elora", "full"]
METHOD_LR = {"scratch": 0.003, "elora": 0.003, "full": 0.0001}
EXP04_CKPT = "graph-pes-results/04-EF-Pretrain-TensorBackbone-OpenEquivariance-9265688/model-e3nn.pt"
EXP04_SHA = "c5229e19d27f1ed965bb507e48caa21bf0d837b5613f8efb44915fcf39513654"


def base_joint_model() -> dict:
    return {
        "+nmr_helpers.joint_nmr.JointTensorNequIP": {
            "elements": ["Si", "O"],
            "cutoff": 6.0,
            "layers": 4,
            "radial_features": 64,
            "features": {
                "node_irreps": "128x0e + 128x0o + 128x1e + 128x1o + 128x2e + 128x2o",
                "edge_irreps": "1x0e + 1x1o + 1x2e",
            },
            "prune_last_layer": True,
            "target_tensor_irreps": "1x0e + 2x2e",
        }
    }


def make_model_spec(method: str) -> dict:
    if method == "scratch":
        return base_joint_model()
    if method == "full":
        return {
            "+nmr_helpers.joint_nmr.from_energy_force_model": {
                "checkpoint": EXP04_CKPT,
                "expected_sha256": EXP04_SHA,
                "freeze_backbone": False,
                "model": base_joint_model(),
            }
        }
    if method == "elora":
        return {
            "+nmr_helpers.joint_nmr.add_elora": {
                "rank": 4,
                "model": {
                    "+nmr_helpers.joint_nmr.from_energy_force_model": {
                        "checkpoint": EXP04_CKPT,
                        "expected_sha256": EXP04_SHA,
                        "freeze_backbone": True,
                        "model": base_joint_model(),
                    }
                },
            }
        }
    raise ValueError(method)


def make_config(method: str, n: int, run_name: str) -> dict:
    return {
        "general": {"seed": 42, "progress": "logged"},
        "model": make_model_spec(method),
        "data": {
            "train": {
                "path": "data/nmr_joint/train.xyz",
                "property_map": {"Joint_NMR_Irreps": "tensor"},
                "n": int(n),
                "shuffle": True,
                "seed": 42,
            },
            "valid": {
                "path": "data/nmr_joint/valid.xyz",
                "property_map": {"Joint_NMR_Irreps": "tensor"},
            },
            "test": None,
        },
        "loss": {
            "joint_nmr": {
                "+nmr_helpers.joint_nmr.JointBalancedMSE": {
                    **JOINT_LOSS_CONSTANTS,
                    "weight": 1.0,
                }
            }
        },
        "fitting": {
            "pre_fit_model": True,
            "max_n_pre_fit": None,
            "callbacks": [
                {"+nmr_helpers.joint_nmr.JointRMSELogger": {}},
                {"+nmr_helpers.joint_nmr.JointCurveAudit": {"method": method, "n": int(n)}},
            ],
            "trainer_kwargs": {
                "accelerator": "auto",
                "devices": 1,
                "precision": "32-true",
                "accumulate_grad_batches": 4,
                "max_epochs": 3000,
                "num_sanity_val_steps": 0,
                "log_every_n_steps": 10,
            },
            "loader_kwargs": {
                "batch_size": 1,
                "num_workers": 0,
                "persistent_workers": False,
                "pin_memory": False,
            },
            "optimizer": {
                "name": "AdamW",
                "lr": METHOD_LR[method],
                "weight_decay": 0.01,
            },
            "scheduler": {
                "name": "ReduceLROnPlateau",
                "patience": 25,
                "factor": 0.8,
            },
            "early_stopping": {"patience": 300},
            "keep": "best",
        },
        "wandb": {
            "entity": "trin4011-university-of-oxford",
            "project": "tensor-nmr-transfer",
            "name": run_name,
            "log_model": False,
        },
    }


def main() -> None:
    exp07_manifest = json.loads((ROOT / "provenance/experiment07/manifest.json").read_text())
    cfg_dir = ROOT / "configs/tensor/08-JointShieldingEFG"
    prov_dir = ROOT / "provenance/experiment08"
    cfg_dir.mkdir(parents=True, exist_ok=True)
    prov_dir.mkdir(parents=True, exist_ok=True)

    assert sha(ROOT / EXP04_CKPT) == EXP04_SHA, "Exp 04 checkpoint SHA mismatch"

    input_files = {
        "data/nmr_joint/train.xyz": sha(ROOT / "data/nmr_joint/train.xyz"),
        "data/nmr_joint/valid.xyz": sha(ROOT / "data/nmr_joint/valid.xyz"),
        "data/nmr_joint/test.xyz": sha(ROOT / "data/nmr_joint/test.xyz"),
        EXP04_CKPT: EXP04_SHA,
    }

    runs = []
    pending_lines = []
    idx = 0
    for method in METHODS:
        for n in SIZES:
            run_name = f"08-JointNMR-{method}-N{n}"
            cfg_rel = f"configs/tensor/08-JointShieldingEFG/{run_name}.yaml"
            cfg = make_config(method, n, run_name)
            (ROOT / cfg_rel).write_text(yaml.safe_dump(cfg, sort_keys=False))
            runs.append(
                {
                    "index": idx,
                    "method": method,
                    "n": n,
                    "lr": METHOD_LR[method],
                    "name": run_name,
                    "config": cfg_rel,
                }
            )
            pending_lines.append(f"{idx}\t{cfg_rel}\t{run_name}")
            idx += 1

    (prov_dir / "pending.tsv").write_text("\n".join(pending_lines) + "\n")
    manifest = {
        "experiment": "08-JointShieldingEFG",
        "target": "Joint_NMR_Irreps (1x0e MS_iso + 1x2e MS_aniso + 1x2e EFG)",
        "methods": METHODS,
        "sizes": SIZES,
        "seed": 42,
        "loss_constants": JOINT_LOSS_CONSTANTS,
        "files": input_files,
        "subsets": exp07_manifest["subsets"],
        "runs": runs,
    }
    (prov_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(f"Generated {len(runs)} Experiment 08 configs -> {cfg_dir.relative_to(ROOT)}")


if __name__ == "__main__":
    main()

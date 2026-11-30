"""Joint symmetric shielding (0e + 2e) + EFG (2e) model, transfer, ELoRA, loss, and audit."""
from __future__ import annotations

import csv
import hashlib
import json
import math
from pathlib import Path

import torch
from torch import nn
from e3nn import o3
from pytorch_lightning import Callback
from graph_pes.atomic_graph import AtomicGraph
from graph_pes.models import NequIP, TensorNequIP
from graph_pes.training.loss import Loss
from graph_pes.utils.nn import PerElementParameter

from .elora import PathELoRA
from .experiment07 import install_job_local_graph_cache
from .shared_head_training import ElementRMSELogger

BACKBONE_PARTS = ("Z_embedding", "initial_node_embedding", "edge_embedding", "layers")

# Fixed 800-structure training-pool constants from data/nmr_joint/train.xyz.
# Shielding constants match Experiment 7; EFG constants are the per-element 2e RMS in a.u.
JOINT_LOSS_CONSTANTS = {
    "si_iso_std": 8.789599019766634,
    "o_iso_std": 19.19768992067052,
    "si_aniso_rms": 18.027189481773213,
    "o_aniso_rms": 27.842888412488165,
    "si_efg_rms": 0.21194231629192664,
    "o_efg_rms": 0.5529629391064295,
}


class JointTarget(str):
    """graph-pes 1.0.2 LinearReadOut prepends '1x' to the string; '0e + 2x2e' -> '1x0e + 2x2e'."""

    def __new__(cls):
        return super().__new__(cls, "0e + 2x2e")

    def __iter__(self):
        return iter(o3.Irreps(str(self)))


class JointIrrepAffine(nn.Module):
    """Per-element O(3)-equivariant affine scaling for [MS_0e (1), MS_2e (5), EFG_2e (5)].

    - MS 0e (col 0): per-element scale and scalar offset.
    - MS 2e (cols 1:6): one shared per-element scale, zero offset.
    - EFG 2e (cols 6:11): one shared per-element scale, zero offset.
    """

    def __init__(self):
        super().__init__()
        self.scales = PerElementParameter.of_shape((3,), default_value=1.0)
        self.offsets = PerElementParameter.of_shape((1,), default_value=0.0)

    def forward(self, x: torch.Tensor, graph: AtomicGraph) -> torch.Tensor:
        if x.ndim != 2 or x.shape[1] != 11:
            raise ValueError(f"Expected (atoms, 11) joint irrep tensor, got {tuple(x.shape)}")
        scales = self.scales[graph.Z]
        return torch.cat(
            (
                x[:, :1] * scales[:, :1] + self.offsets[graph.Z],
                x[:, 1:6] * scales[:, 1:2],
                x[:, 6:11] * scales[:, 2:3],
            ),
            dim=1,
        )

    @torch.no_grad()
    def pre_fit(self, graph: AtomicGraph) -> None:
        y = graph.properties["tensor"]
        if y.shape != (len(graph.Z), 11):
            raise ValueError(f"Expected (atoms, 11) joint targets, got {tuple(y.shape)}")
        for z in torch.unique(graph.Z).tolist():
            v = y[graph.Z == z]
            self.offsets[z] = v[:, 0].mean()
            self.scales[z, 0] = v[:, 0].std(unbiased=False).clamp_min(1e-3)
            self.scales[z, 1] = v[:, 1:6].square().mean().sqrt().clamp_min(1e-3)
            self.scales[z, 2] = v[:, 6:11].square().mean().sqrt().clamp_min(1e-3)

    def non_decayable_parameters(self):
        return [self.scales, self.offsets]


class JointTensorNequIP(TensorNequIP):
    """Four-layer NequIP backbone with direct 1x0e + 2x2e readout and JointIrrepAffine."""

    def __init__(self, target_tensor_irreps: str = "1x0e + 2x2e", **kwargs):
        if o3.Irreps(target_tensor_irreps) != o3.Irreps("1x0e + 2x2e"):
            raise ValueError("JointTensorNequIP requires exactly 1x0e + 2x2e output")
        super().__init__(
            target_tensor_irreps=JointTarget(),
            target_method="direct",
            props="tensor",
            **kwargs,
        )
        self.scaler = JointIrrepAffine()


class JointBalancedMSE(Loss):
    """Equal weight (1/6) across each of the 6 element-blocks: Si/O x {MS_0e, MS_2e, EFG_2e}.

    Every normaliser is fixed from the full 800-structure training pool so a constant
    training-pool mean predictor has exact expected loss 1.0.
    """

    def __init__(
        self,
        si_iso_std: float,
        o_iso_std: float,
        si_aniso_rms: float,
        o_aniso_rms: float,
        si_efg_rms: float,
        o_efg_rms: float,
        weight: float = 1.0,
    ):
        super().__init__(weight=weight, is_per_atom=True)
        values = [si_iso_std, o_iso_std, si_aniso_rms, o_aniso_rms, si_efg_rms, o_efg_rms]
        if not all(math.isfinite(v) and v > 0 for v in values):
            raise ValueError(f"Scales must be finite and positive: {values}")
        self.iso = [float(si_iso_std), float(o_iso_std)]
        self.aniso = [float(si_aniso_rms), float(o_aniso_rms)]
        self.efg = [float(si_efg_rms), float(o_efg_rms)]

    @property
    def required_properties(self):
        return ["tensor"]

    @property
    def name(self):
        return "joint_element_block_balanced_mse"

    def forward(self, model, graph, predictions):
        p, y = predictions["tensor"], graph.properties["tensor"]
        if p.shape != y.shape or y.shape != (len(graph.Z), 11):
            raise ValueError(f"Expected matching (atoms, 11) irreps, got {tuple(p.shape)} vs {tuple(y.shape)}")
        if not bool(((graph.Z == 14) | (graph.Z == 8)).all()):
            raise ValueError("Only Si (14) and O (8) supported")
        loss = p.new_zeros(())
        for i, z in enumerate((14, 8)):
            mask = graph.Z == z
            if not bool(mask.any()):
                raise ValueError(f"Both Si and O must be present (missing Z={z})")
            err = (p[mask] - y[mask]).square()
            loss = loss + (1.0 / 6.0) * (
                err[:, 0].mean() / (3.0 * self.iso[i] ** 2)
                + err[:, 1:6].mean() / (self.aniso[i] ** 2)
                + err[:, 6:11].mean() / (self.efg[i] ** 2)
            )
        return loss


class JointRMSELogger(ElementRMSELogger):
    """Log per-element RMSE for MS iso (ppm), MS aniso (ppm), and EFG (au)."""

    def _update(self, stage, task, batch):
        def collect(module, args):
            _, graph, predictions = args
            err = (predictions["tensor"].detach() - graph.properties["tensor"]).double().square()
            values = torch.stack(
                [
                    v
                    for z in (14, 8)
                    for v in (
                        err[graph.Z == z, 0].sum() / 3.0,
                        err[graph.Z == z, 1:6].sum() / 5.0,
                        err[graph.Z == z, 6:11].sum() / 5.0,
                        (graph.Z == z).sum(),
                    )
                ]
            )
            previous = getattr(self, "_" + stage)
            setattr(self, "_" + stage, values if previous is None else previous + values)

        self._hook = task.total_loss.register_forward_pre_hook(collect)

    def _log(self, stage, trainer, task):
        values = getattr(self, "_" + stage)
        if values is None or trainer.sanity_checking:
            return
        for i, element in enumerate(("Si", "O")):
            count = values[4 * i + 3]
            for j, block in enumerate(("iso", "aniso", "efg")):
                task.log(
                    f"{stage}/metrics/{element}_{block}_rmse",
                    (values[4 * i + j] / count).sqrt(),
                    on_step=False,
                    on_epoch=True,
                )


def from_energy_force_model(model, checkpoint, freeze_backbone=False, expected_sha256=None):
    """Transfer the verified Exp 04 E/F backbone into a fresh JointTensorNequIP model."""
    if not isinstance(model, JointTensorNequIP):
        raise TypeError("Expected a direct JointTensorNequIP destination")
    if o3.Irreps(model.target_tensor_irreps) != o3.Irreps("1x0e + 2x2e"):
        raise ValueError("Destination must predict exactly 1x0e + 2x2e")
    if bool(model._has_been_pre_fit):
        raise ValueError("Destination must be a fresh, un-prefitted NMR model")
    if hasattr(model, "_joint_transfer_source_sha256"):
        raise ValueError("This destination already received a transferred backbone")
    if type(freeze_backbone) is not bool:
        raise TypeError("freeze_backbone must be a boolean")

    path = Path(checkpoint)
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    if expected_sha256 is not None and digest != expected_sha256:
        raise ValueError(f"Source checkpoint SHA256 mismatch: expected {expected_sha256}, got {digest}")
    source = torch.load(path, map_location="cpu", weights_only=False)
    if not hasattr(source, "models") or "nequip" not in source.models:
        raise TypeError("Expected an E/F AdditionModel with a named nequip backbone")
    old = source.models["nequip"]
    if not isinstance(old, NequIP):
        raise TypeError("Expected a NequIP E/F backbone")
    if len(old.layers) != 4 or len(model.layers) != 4:
        raise ValueError("Experiment 08 requires four interaction layers")
    if any(type(layer.message_tensor_product) is not o3.TensorProduct for layer in old.layers):
        raise ValueError("Use the corrected model-e3nn.pt export, not the raw OEQ checkpoint")
    if not torch.equal(old.cutoff.cpu(), model.cutoff.cpu()):
        raise ValueError("Source and destination cutoffs differ")
    if not torch.equal(old.Z_embedding.Z_to_idx.cpu(), model.Z_embedding.Z_to_idx.cpu()):
        raise ValueError("Source and destination element ordering differs")
    if repr(old.edge_embedding) != repr(model.edge_embedding):
        raise ValueError("Source and destination edge representations differ")
    for index, (before, after) in enumerate(zip(old.layers, model.layers)):
        if before.irreps_in != after.irreps_in or before.irreps_out != after.irreps_out:
            raise ValueError(f"Interaction-layer irreps differ at layer {index}")
        if repr(before.aggregation) != repr(after.aggregation):
            raise ValueError(f"Neighbour aggregation differs at layer {index}")
        if before.message_tensor_product.instructions != after.message_tensor_product.instructions:
            raise ValueError(f"Message tensor-product paths differ at layer {index}")

    for name in BACKBONE_PARTS:
        before, after = getattr(old, name).state_dict(), getattr(model, name).state_dict()
        if before.keys() != after.keys():
            raise ValueError(f"Backbone state keys differ in {name}")
        for key, value in before.items():
            if not torch.is_tensor(value) or value.shape != after[key].shape:
                raise ValueError(f"Backbone state shape/type differs in {name}.{key}")
    for name in BACKBONE_PARTS:
        getattr(model, name).load_state_dict(getattr(old, name).state_dict(), strict=True)
    model.requires_grad_(True)
    if freeze_backbone:
        for name in BACKBONE_PARTS:
            getattr(model, name).requires_grad_(False)
    model._joint_transfer_source_sha256 = digest
    model._joint_transfer_backbone_frozen = freeze_backbone
    model.train()
    print(f"Transferred four-layer 0e+2e backbone into JointTensorNequIP from {path}", flush=True)
    print(f"Source SHA256: {digest}; frozen backbone: {freeze_backbone}", flush=True)
    return model


def add_elora(model, rank: int = 4):
    """Wrap all 12 interaction operators of JointTensorNequIP with rank-r PathELoRA."""
    if not isinstance(model, JointTensorNequIP):
        raise TypeError("Expected a direct JointTensorNequIP destination")
    if len(model.layers) != 4 or o3.Irreps(model.target_tensor_irreps) != o3.Irreps("1x0e + 2x2e"):
        raise ValueError("Expected the four-layer joint 1x0e + 2x2e model")
    if not hasattr(model, "_joint_transfer_source_sha256"):
        raise ValueError("Transfer the E/F backbone before adding joint ELoRA")
    if bool(model._has_been_pre_fit) or hasattr(model, "_joint_elora_rank"):
        raise ValueError("Add ELoRA once, before pre-fitting the fresh NMR scaler")
    if type(rank) is not int or rank < 1:
        raise ValueError("ELoRA rank must be a positive integer")
    if any(parameter.device.type != "cpu" for parameter in model.parameters()):
        raise ValueError("Construct ELoRA on CPU before the trainer moves it to CUDA")

    operations = []
    for layer in model.layers:
        if layer.self_interaction is None or not hasattr(layer.self_interaction, "tensor_product"):
            raise ValueError("Expected tensor-product self-interactions in every layer")
        operations.extend(
            [
                (layer, "pre_message_linear"),
                (layer, "post_message_linear"),
                (layer.self_interaction, "tensor_product"),
            ]
        )
    for parent, name in operations:
        base = getattr(parent, name)
        if not isinstance(base, (o3.Linear, o3.FullyConnectedTensorProduct)):
            raise TypeError(f"Unsupported ELoRA operator {type(base).__name__}")
        if not base.internal_weights or not base.shared_weights:
            raise ValueError("ELoRA requires internally stored, shared channel weights")
        if isinstance(base, o3.Linear) and base.bias_numel:
            raise ValueError("Expected bias-free equivariant linears")
        for weight in base.weight_views():
            if rank > min(math.prod(weight.shape[:-1]), weight.shape[-1]):
                raise ValueError(f"Rank {rank} exceeds channel block {tuple(weight.shape)}")

    model.requires_grad_(False)
    model.tensor_readout.requires_grad_(True)
    model.scaler.requires_grad_(True)
    with torch.random.fork_rng(devices=[]):
        for parent, name in operations:
            setattr(parent, name, PathELoRA(getattr(parent, name), rank))
    model._joint_elora_rank = rank
    model._joint_transfer_backbone_frozen = True
    model.train()
    print(f"Added rank-{rank} ELoRA to {len(operations)} operators across four joint-NMR layers.", flush=True)
    return model


def expected_trainable_joint(name: str, method: str) -> bool:
    if method in ("scratch", "full"):
        return True
    if name.startswith(("tensor_readout.", "scaler.")):
        return True
    if method == "elora":
        return ".A." in name or ".B." in name
    raise ValueError(f"Unsupported Experiment 08 method: {method!r}")


class JointCurveAudit(Callback):
    """Audit freeze masks, restore SaveBestModel threshold on resume, and log CSV metrics."""

    def __init__(self, method: str, n: int):
        self.method = method
        self.n = n
        self.audit_steps = 0
        install_job_local_graph_cache()

    def on_train_start(self, trainer, task):
        if len(trainer.train_dataloader.dataset) != self.n:
            raise ValueError("Wrong training subset size")
        for name, p in task.model.named_parameters():
            if p.requires_grad != expected_trainable_joint(name, self.method):
                raise ValueError(f"Unexpected freeze mask: {name}")
        self.directory = Path(trainer.checkpoint_callbacks[0].dirpath).parent
        if trainer.ckpt_path:
            from graph_pes.training.callbacks import SaveBestModel

            state = torch.load(trainer.ckpt_path, map_location="cpu", weights_only=False)
            scores = [
                v["best_model_score"]
                for k, v in state["callbacks"].items()
                if k.startswith("ModelCheckpoint") and v.get("monitor") == "valid/loss/total"
            ]
            if len(scores) != 1:
                raise ValueError("Resume checkpoint lacks a unique validation best score")
            for cb in trainer.callbacks:
                if isinstance(cb, SaveBestModel):
                    cb.best_val_loss = float(scores[0])
        details = {
            "method": self.method,
            "n": self.n,
            "target_irreps": "1x0e + 2x2e",
            "trainable_names": [k for k, p in task.model.named_parameters() if p.requires_grad],
            "source_sha256": getattr(task.model, "_joint_transfer_source_sha256", None),
        }
        (self.directory / "experiment08-fit-audit.json").write_text(json.dumps(details, indent=2) + "\n")

    def on_before_optimizer_step(self, trainer, task, optimizer):
        if self.audit_steps >= 2:
            return
        for name, p in task.model.named_parameters():
            if p.grad is not None and not torch.isfinite(p.grad).all():
                raise FloatingPointError(f"Non-finite gradient: {name}")
            if not p.requires_grad and p.grad is not None:
                raise RuntimeError(f"Frozen parameter received a gradient: {name}")
        self.audit_steps += 1

    def on_train_epoch_end(self, trainer, task):
        values = {"epoch": int(trainer.current_epoch), "global_step": int(trainer.global_step)}
        keys = [f"{s}/loss/total" for s in ("train", "valid")]
        keys += [
            f"{s}/metrics/{e}_{b}_rmse"
            for s in ("train", "valid")
            for e in ("Si", "O")
            for b in ("iso", "aniso", "efg")
        ]
        for key in keys:
            value = trainer.callback_metrics.get(key)
            if value is None:
                raise RuntimeError(f"Missing epoch metric: {key}")
            value = float(value)
            if not torch.isfinite(torch.tensor(value)):
                raise FloatingPointError(key)
            values[key] = value
        values["lr"] = trainer.optimizers[0].param_groups[0]["lr"]
        path = self.directory / "epoch-metrics.csv"
        exists = path.exists() and path.stat().st_size > 0
        with path.open("a", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(values))
            if not exists:
                writer.writeheader()
            writer.writerow(values)

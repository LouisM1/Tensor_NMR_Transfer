"""Soprano EFG and joint shielding+EFG parameter extraction (fresh ase.Atoms per tensor set)."""
from __future__ import annotations

import numpy as np
import torch
from ase import Atoms
import graph_pes  # noqa: F401  # allow e3nn 0.4.4 constants load on PyTorch 2.6+
from e3nn.io import CartesianTensor
from soprano.properties.nmr import EFGAsymmetry, EFGQuadrupolarConstant, EFGVzz


def reconstruct_joint(coefficients: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(N, 11) [MS_0e, MS_2e x5, EFG_2e x5] -> (ms_3x3 [ppm], efg_3x3 [au])."""
    c = np.asarray(coefficients, dtype=np.float64)
    if c.ndim != 2 or c.shape[1] != 11:
        raise ValueError(f"Expected (N, 11) joint irreps, got {c.shape}")
    ct = CartesianTensor("ij=ji")
    rtp = ct.reduced_tensor_products(torch.zeros(3, 3, dtype=torch.float64))
    ms = ct.to_cartesian(torch.from_numpy(c[:, :6]), rtp=rtp).numpy()
    zeros = np.zeros((len(c), 1), dtype=np.float64)
    efg = ct.to_cartesian(torch.from_numpy(np.concatenate([zeros, c[:, 6:11]], axis=1)), rtp=rtp).numpy()
    return ms, efg


def extract_efg_soprano(efg_tensors: np.ndarray, atomic_numbers: np.ndarray) -> dict[str, np.ndarray]:
    """Extract EFG NMR parameters on a fresh ase.Atoms object to prevent Soprano cache leakage.

    Returns:
      - cq_mhz:      signed quadrupolar coupling constant C_Q in MHz (0 for spin-1/2 29Si; ~5-6 MHz for 17O)
      - abs_cq_mhz:  |C_Q| in MHz (continuous across eta_Q ~ 1 axis-label swaps)
      - eta_q:       quadrupolar asymmetry parameter in [0, 1]
      - vzz_au:      signed largest-magnitude principal component V_zz in atomic units
      - abs_vzz_au:  |V_zz| in atomic units (meaningful for both Si and O)
    """
    t = np.asarray(efg_tensors, dtype=np.float64).reshape(-1, 3, 3)
    z = np.asarray(atomic_numbers, dtype=np.int64)
    assert len(t) == len(z)
    atoms = Atoms(numbers=z)
    atoms.set_array("efg", t.reshape(len(z), 9))
    cq_hz = np.asarray(EFGQuadrupolarConstant.get(atoms), dtype=np.float64)
    eta_q = np.asarray(EFGAsymmetry.get(atoms), dtype=np.float64)
    vzz = np.asarray(EFGVzz.get(atoms), dtype=np.float64)
    cq_mhz = cq_hz / 1e6
    return {
        "cq_mhz": cq_mhz,
        "abs_cq_mhz": np.abs(cq_mhz),
        "eta_q": eta_q,
        "vzz_au": vzz,
        "abs_vzz_au": np.abs(vzz),
    }

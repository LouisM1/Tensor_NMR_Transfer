"""Create data/nmr_joint copies with joint shielding + EFG irreps; never overwrite originals.

Run: .venv/bin/python -m nmr_helpers.extract_joint_nmr
Array written per atom (all original arrays including ms and efg preserved untouched):
  - Joint_NMR_Irreps: (atoms, 11) concatenated [MS_0e (1, ppm), MS_2e (5, ppm), EFG_2e (5, au)] -> 1x0e + 2x2e
"""
from pathlib import Path
import argparse
import hashlib
import json
import numpy as np
import torch
from ase.io import iread, write

# Ensure e3nn 0.4.4 constants load cleanly on PyTorch 2.6+ via graph_pes safe patch.
import graph_pes  # noqa: F401
from e3nn.io import CartesianTensor


def sha(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--output-dir", type=Path, default=Path("data/nmr_joint"))
    args = parser.parse_args()
    out = args.output_dir
    sources = [args.data_dir / f"{s}.xyz" for s in ("raw", "train", "valid", "test")]
    outputs = [out / p.name for p in sources]
    for p in sources:
        assert p.is_file(), f"Missing source: {p}"
    for p in [*outputs, out / "manifest.json"]:
        assert not p.exists(), f"Refusing to overwrite {p}"
    assert not any(p.resolve() == q.resolve() for p in sources for q in outputs)

    hashes = {str(p): sha(p) for p in sources}
    out.mkdir(parents=True, exist_ok=True)

    torch.set_default_dtype(torch.float64)
    ct = CartesianTensor("ij=ji")
    rtp = ct.reduced_tensor_products(torch.zeros(3, 3))

    created: list[Path] = []
    records = []
    train_stats: dict[str, float] = {}
    try:
        for src, dst in zip(sources, outputs):
            frames = atoms_count = 0
            max_efg_asymm = 0.0
            max_efg_trace = 0.0
            si_iso, o_iso, si_aniso, o_aniso, si_efg, o_efg = [], [], [], [], [], []
            with dst.open("x") as f:
                created.append(dst)
                for a in iread(src, ":"):
                    assert "Joint_NMR_Irreps" not in a.arrays, "Unexpected existing key Joint_NMR_Irreps"
                    ms = np.asarray(a.arrays["ms"], dtype=np.float64).reshape(len(a), 3, 3)
                    efg = np.asarray(a.arrays["efg"], dtype=np.float64).reshape(len(a), 3, 3)
                    assert np.isfinite(ms).all() and np.isfinite(efg).all()

                    s = 0.5 * (ms + ms.transpose(0, 2, 1))
                    ms_coeff = ct.from_cartesian(torch.from_numpy(s), rtp=rtp).numpy()
                    np.testing.assert_allclose(
                        ct.to_cartesian(torch.from_numpy(ms_coeff), rtp=rtp).numpy(), s, rtol=0, atol=1e-9
                    )
                    np.testing.assert_allclose(
                        ms_coeff[:, 0] / np.sqrt(3.0), np.trace(ms, axis1=1, axis2=2) / 3.0, rtol=0, atol=1e-9
                    )

                    asymm = float(np.abs(efg - efg.transpose(0, 2, 1)).max())
                    tr = float(np.abs(np.trace(efg, axis1=1, axis2=2)).max())
                    assert asymm < 1e-6, f"Non-symmetric EFG: {asymm}"
                    assert tr < 1e-6, f"Non-traceless EFG: {tr}"
                    max_efg_asymm = max(max_efg_asymm, asymm)
                    max_efg_trace = max(max_efg_trace, tr)

                    v = 0.5 * (efg + efg.transpose(0, 2, 1))
                    v = v - np.eye(3)[None] * (np.trace(v, axis1=1, axis2=2)[:, None, None] / 3.0)
                    efg_full = ct.from_cartesian(torch.from_numpy(v), rtp=rtp).numpy()
                    assert np.abs(efg_full[:, 0]).max() < 1e-12
                    efg_coeff = efg_full[:, 1:]
                    zeros = np.zeros((len(a), 1), dtype=np.float64)
                    np.testing.assert_allclose(
                        ct.to_cartesian(torch.from_numpy(np.concatenate([zeros, efg_coeff], axis=1)), rtp=rtp).numpy(),
                        v,
                        rtol=0,
                        atol=1e-9,
                    )

                    joint = np.concatenate([ms_coeff, efg_coeff], axis=1)
                    assert joint.shape == (len(a), 11)

                    a.set_array("Joint_NMR_Irreps", joint)
                    write(f, a, format="extxyz")
                    frames += 1
                    atoms_count += len(a)

                    if src.name == "train.xyz":
                        z = a.numbers
                        si_iso.append(ms_coeff[z == 14, 0] / np.sqrt(3.0))
                        o_iso.append(ms_coeff[z == 8, 0] / np.sqrt(3.0))
                        si_aniso.append(ms_coeff[z == 14, 1:])
                        o_aniso.append(ms_coeff[z == 8, 1:])
                        si_efg.append(efg_coeff[z == 14])
                        o_efg.append(efg_coeff[z == 8])

            # Re-read written files to verify precision and retention of all original arrays.
            for a, b in zip(iread(src, ":"), iread(dst, ":"), strict=True):
                np.testing.assert_array_equal(a.numbers, b.numbers)
                np.testing.assert_allclose(a.positions, b.positions, rtol=0, atol=1e-8)
                np.testing.assert_allclose(a.cell.array, b.cell.array, rtol=0, atol=1e-8)
                np.testing.assert_array_equal(a.pbc, b.pbc)
                for key in a.arrays:
                    np.testing.assert_array_equal(a.arrays[key], b.arrays[key])
                assert a.info == b.info
                ms = a.arrays["ms"].reshape(len(a), 3, 3)
                s = 0.5 * (ms + ms.transpose(0, 2, 1))
                efg = a.arrays["efg"].reshape(len(a), 3, 3)
                joint_read = b.arrays["Joint_NMR_Irreps"]
                assert joint_read.shape == (len(a), 11)
                np.testing.assert_allclose(
                    ct.to_cartesian(torch.from_numpy(joint_read[:, :6]), rtp=rtp).numpy(), s, rtol=0, atol=2e-8
                )
                zeros = np.zeros((len(a), 1), dtype=np.float64)
                np.testing.assert_allclose(
                    ct.to_cartesian(torch.from_numpy(np.concatenate([zeros, joint_read[:, 6:]], axis=1)), rtp=rtp).numpy(),
                    efg,
                    rtol=0,
                    atol=2e-8,
                )

            if src.name == "train.xyz":
                train_stats = {
                    "si_iso_std": float(np.concatenate(si_iso).std(ddof=0)),
                    "o_iso_std": float(np.concatenate(o_iso).std(ddof=0)),
                    "si_aniso_rms": float(np.sqrt(np.mean(np.concatenate(si_aniso) ** 2))),
                    "o_aniso_rms": float(np.sqrt(np.mean(np.concatenate(o_aniso) ** 2))),
                    "si_efg_rms": float(np.sqrt(np.mean(np.concatenate(si_efg) ** 2))),
                    "o_efg_rms": float(np.sqrt(np.mean(np.concatenate(o_efg) ** 2))),
                }

            records.append(
                dict(
                    source=str(src),
                    output=str(dst),
                    source_sha256=hashes[str(src)],
                    output_sha256=sha(dst),
                    structures=frames,
                    atoms=atoms_count,
                    max_efg_asymm=max_efg_asymm,
                    max_efg_trace=max_efg_trace,
                )
            )
            print(f"{dst}: {frames} structures, {atoms_count} atoms (efg max_trace={max_efg_trace:.2e})", flush=True)

        assert all(sha(p) == hashes[str(p)] for p in sources)
        import e3nn

        manifest = dict(
            format="extxyz",
            units={"ms": "ppm", "efg": "au"},
            symmetry={"ms": "S=(ms+ms.T)/2", "efg": "traceless symmetric V"},
            arrays={
                "Joint_NMR_Irreps": "(atoms, 11) [MS_0e (1, ppm), MS_2e (5, ppm), EFG_2e (5, au)] -> 1x0e + 2x2e",
            },
            train_pool_normalisers=train_stats,
            e3nn_version=e3nn.__version__,
            originals_unchanged=True,
            records=records,
        )
        (out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
        print("Train pool normalisers:", json.dumps(train_stats, indent=2), flush=True)
    except BaseException:
        for p in created:
            if p.exists():
                p.unlink()
        raise


if __name__ == "__main__":
    main()

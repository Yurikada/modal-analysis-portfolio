"""Generate the bundled synthetic MIMO sample dataset.

This script builds a fully synthetic, physically consistent dataset with known
ground truth that exercises the whole portfolio workflow (FRF import, rotation
estimation, pole detection, SIMO/MIMO fitting, mode shapes, strain):

- structure: 4-story spring-mass frame tower, 4 base nodes (grounded) +
  16 free nodes (IDs 5-20), axial springs for columns/beams/braces,
  slightly randomized nodal masses so modes are not perfectly symmetric,
- modal damping 0.5-3 percent per mode (seeded random),
- excitation: node 20 (top corner) in X, Y and Z -> 3 FRF files,
- responses: all 16 free nodes x X/Y/Z (48 DOFs), velocity FRFs in (m/s)/N,
- noise: 3 percent multiplicative complex noise + 1 percent additive floor,
- outputs: sample_FRF_synth_X/Y/Z.csv (app CSV format), nodes_synth.csv,
  elements_synth.csv, sample_synth_truth.csv (true fn / zeta per mode).

Run:  python make_synthetic_sample.py [output_dir]
"""
from pathlib import Path
import sys

import numpy as np
import pandas as pd

SEED = 42
F_MAX = 150.0
DF = 0.25
TARGET_F1 = 8.0
NOISE_MULTIPLICATIVE = 0.03
NOISE_FLOOR = 0.01
EXCITE_NODE = 20

STIFFNESS = {"column": 2.0e6, "beam": 1.0e6, "brace": 5.0e5}
COLORS = {"column": "#0f172a", "beam": "#3b82f6", "brace": "#94a3b8"}


def build_geometry():
    corners = [(-0.5, -0.5), (0.5, -0.5), (0.5, 0.5), (-0.5, 0.5)]
    nodes = []
    for c, (x, y) in enumerate(corners):  # base, IDs 1-4
        nodes.append({"ID": c + 1, "x": x, "y": y, "z": 0.0})
    for level in range(1, 5):  # IDs 5-20
        for c, (x, y) in enumerate(corners):
            nodes.append({"ID": 4 * level + c + 1, "x": x, "y": y, "z": 0.5 * level})
    nodes = pd.DataFrame(nodes)

    elements = []

    def add(n1, n2, part):
        elements.append({"node1": n1, "node2": n2, "part": part, "line_color": COLORS[part]})

    for level in range(4):  # columns
        for c in range(4):
            add(4 * level + c + 1, 4 * (level + 1) + c + 1, "column")
    for level in range(1, 5):  # perimeter beams + plan diagonals
        ids = [4 * level + c + 1 for c in range(4)]
        for c in range(4):
            add(ids[c], ids[(c + 1) % 4], "beam")
        add(ids[0], ids[2], "brace")
        add(ids[1], ids[3], "brace")
    for level in range(4):  # face diagonals (one per face per story)
        lower = [4 * level + c + 1 for c in range(4)]
        upper = [4 * (level + 1) + c + 1 for c in range(4)]
        for c in range(4):
            add(lower[c], upper[(c + 1) % 4], "brace")
    return nodes, pd.DataFrame(elements)


def assemble(nodes: pd.DataFrame, elements: pd.DataFrame, rng: np.random.Generator):
    free_ids = nodes.loc[nodes["z"] > 0, "ID"].astype(int).tolist()
    index = {node_id: i for i, node_id in enumerate(free_ids)}
    coords = nodes.set_index("ID")[["x", "y", "z"]].astype(float)
    n_dof = 3 * len(free_ids)
    K = np.zeros((n_dof, n_dof))
    for _, element in elements.iterrows():
        n1, n2 = int(element["node1"]), int(element["node2"])
        k = STIFFNESS[element["part"]]
        vector = coords.loc[n2].to_numpy() - coords.loc[n1].to_numpy()
        unit = vector / np.linalg.norm(vector)
        # deliberate anisotropy + per-element jitter: splits the near-duplicate
        # mode pairs a symmetric tower would produce, so the sample has mostly
        # well-separated modes (plus a few moderately close ones for CMIF demos)
        k *= 1.0 + 0.6 * abs(unit[0]) - 0.3 * abs(unit[1])
        k *= rng.uniform(0.85, 1.15)
        block = k * np.outer(unit, unit)
        for node, other in ((n1, n2), (n2, n1)):
            if node in index:
                s = 3 * index[node]
                K[s : s + 3, s : s + 3] += block
                if other in index:
                    t = 3 * index[other]
                    K[s : s + 3, t : t + 3] -= block
    masses = rng.uniform(0.7, 1.3, len(free_ids))
    M = np.diag(np.repeat(masses, 3))
    return K, M, free_ids


def main(output_dir: Path) -> None:
    rng = np.random.default_rng(SEED)
    nodes, elements = build_geometry()
    K, M, free_ids = assemble(nodes, elements, rng)

    # symmetric generalized eigenproblem: A = M^-1/2 K M^-1/2 (M is diagonal)
    m_inv_sqrt = 1.0 / np.sqrt(np.diag(M))
    a = (K * m_inv_sqrt[:, None]) * m_inv_sqrt[None, :]
    eigenvalues, vectors = np.linalg.eigh((a + a.T) / 2.0)
    order = np.argsort(eigenvalues)
    eigenvalues = eigenvalues[order]
    phi = m_inv_sqrt[:, None] * vectors[:, order]
    assert eigenvalues.min() > 1e-6, "structure has a mechanism"

    # scale stiffness so the first mode lands at TARGET_F1
    f1 = np.sqrt(eigenvalues[0]) / (2 * np.pi)
    scale = (TARGET_F1 / f1) ** 2
    eigenvalues = eigenvalues * scale
    wn = np.sqrt(eigenvalues)
    fn = wn / (2 * np.pi)

    mr = np.diag(phi.T @ M @ phi)
    kr = mr * wn**2
    zeta = 0.005 + 0.025 * rng.random(len(fn))
    cr = 2 * np.sqrt(mr * kr) * zeta

    frequency = np.arange(0.0, F_MAX + DF / 2, DF)
    w = 2 * np.pi * frequency
    input_rows = {d: 3 * free_ids.index(EXCITE_NODE) + i for i, d in enumerate("XYZ")}

    denominator = kr[None, :] - mr[None, :] * (w[:, None] ** 2) + 1j * cr[None, :] * w[:, None]
    h_disp = {}
    for direction, row in input_rows.items():
        # (freq, dof) = sum_r phi_or * phi_ir / denom_r
        h_disp[direction] = (phi[None, :, :] * (phi[row, :] / denominator)[:, None, :]).sum(axis=2).T
    truth = pd.DataFrame({"Mode": np.arange(1, len(fn) + 1), "Natural frequency [Hz]": fn, "Damping ratio [-]": zeta})
    truth = truth[truth["Natural frequency [Hz]"] <= F_MAX].reset_index(drop=True)

    labels = []
    meta = []
    for node_id in free_ids:
        for axis_index, axis in enumerate("XYZ"):
            labels.append(f"{node_id}{axis}:{EXCITE_NODE}")
            meta.append((node_id, axis_index + 1))

    for direction in "XYZ":
        h_velocity = 1j * w[:, None] * h_disp[direction].T  # (freq, dof) velocity FRF
        h_velocity = h_velocity.T  # (dof, freq)
        floor = NOISE_FLOOR * np.median(np.abs(h_velocity[np.abs(h_velocity) > 0]))
        noisy = h_velocity * (
            1 + NOISE_MULTIPLICATIVE * (rng.standard_normal(h_velocity.shape) + 1j * rng.standard_normal(h_velocity.shape))
        ) + floor * (rng.standard_normal(h_velocity.shape) + 1j * rng.standard_normal(h_velocity.shape))

        header = [""] + [x for label in labels for x in (f"{label}{direction}", " ")]
        node_row = ["Node"] + [x for node_id, _ in meta for x in (str(node_id), "")]
        dof_row = ["DOF"] + [x for _, dof in meta for x in (str(dof), "")]
        direction_row = ["Direction"] + [x for _ in meta for x in ("1", "")]
        column_row = ["Frequency"] + ["Magnitude", "Phase"] * len(labels)
        lines = [",".join(header), ",".join(node_row), ",".join(dof_row), ",".join(direction_row), ",".join(column_row)]
        magnitude = np.abs(noisy)
        phase = np.rad2deg(np.angle(noisy))
        for k in range(len(frequency)):
            values = [f"{frequency[k]:.6g}"]
            for row in range(len(labels)):
                values.append(f"{magnitude[row, k]:.7g}")
                values.append(f"{phase[row, k]:.7g}")
            lines.append(",".join(values))
        path = output_dir / f"sample_FRF_synth_{direction}.csv"
        path.write_text("\n".join(lines) + "\n", encoding="utf-8")
        print("wrote", path.name, f"({len(labels)} responses x {len(frequency)} lines)")

    nodes.to_csv(output_dir / "nodes_synth.csv", index=False)
    elements.to_csv(output_dir / "elements_synth.csv", index=False)
    truth.to_csv(output_dir / "sample_synth_truth.csv", index=False)
    print("wrote nodes_synth.csv, elements_synth.csv, sample_synth_truth.csv")
    print(f"modes in band (<= {F_MAX} Hz): {len(truth)}")
    print(truth.head(12).round(4).to_string(index=False))


if __name__ == "__main__":
    target = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parent / "data" / "sample"
    target.mkdir(parents=True, exist_ok=True)
    main(target)

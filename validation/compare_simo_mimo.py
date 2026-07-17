"""SIMO vs MIMO differential-iteration fit comparison and regression tests.

Part 1: small synthetic systems with known ground truth
  - input placed at an exact mode node (SIMO failure mode)
  - Monte Carlo noise robustness
Part 2: bundled synthetic tower sample (data/sample/sample_FRF_synth_X/Y/Z.csv,
        noisy MIMO data with ground truth in sample_synth_truth.csv)

Run from the project root:
  pytest validation/compare_simo_mimo.py
  python validation/compare_simo_mimo.py  # verbose comparison report
"""
import time
from pathlib import Path

import numpy as np
import pandas as pd

from modal_portfolio import (
    FrequencyResponse,
    combine_frequency_responses,
    detect_initial_poles,
    detect_resonance_peaks,
    fit_modal_parameters,
    fit_modal_parameters_mimo,
    read_frequency_response_csv,
    select_frequency_band,
)

PROJECT_ROOT = Path(__file__).resolve().parents[1]
ROOT = PROJECT_ROOT
SAMPLE_DIR = ROOT / "data" / "sample"
rng = np.random.default_rng(7)


# ---------------------------------------------------------------- synthetic --
def chain_system(n, fixed_both=False, k=1e4):
    M = np.eye(n)
    K = np.zeros((n, n))
    for i in range(n):
        if i == 0:
            K[0, 0] = k
        else:
            K[i - 1 : i + 1, i - 1 : i + 1] += np.array([[1, -1], [-1, 1]]) * k
    if fixed_both:
        K[n - 1, n - 1] += k
    return M, K


def make_frf(M, K, zeta, inputs, freq):
    n = len(M)
    w = 2 * np.pi * freq
    lam, phi = np.linalg.eig(np.linalg.inv(M) @ K)
    order = np.argsort(lam)
    lam, phi = lam[order], phi[:, order]
    mr = np.diag(phi.T @ M @ phi)
    kr = np.diag(phi.T @ K @ phi)
    cr = 2 * np.sqrt(mr * kr) * zeta
    H = np.zeros((n, len(freq), len(inputs)), dtype=complex)
    for jj, exc in enumerate(inputs):
        for out in range(n):
            for r in range(n):
                H[out, :, jj] += phi[out, r] * phi[exc, r] / (-mr[r] * w**2 + 1j * cr[r] * w + kr[r])
    return H, np.sqrt(lam) / (2 * np.pi), phi


def wrap(freq, H, names):
    labels = pd.DataFrame(
        {
            "Label": [f"{i + 1}Z" for i in range(H.shape[0])],
            "Node": range(1, H.shape[0] + 1),
            "DOF": [3] * H.shape[0],
            "Direction": [1.0] * H.shape[0],
        }
    )
    return FrequencyResponse(frequency=freq, response=H, labels=labels, input_names=names, source="synthetic")


def experiment_node_input():
    print("=" * 70)
    print("Exp 1: 3-DOF fixed-fixed chain; mode 2 has an exact node at DOF 2.")
    M, K = chain_system(3, fixed_both=True)
    freq = np.arange(0.5, 40.05, 0.05)
    zeta = 0.02
    H, fn_true, phi = make_frf(M, K, zeta, [1, 0], freq)
    print("True fn [Hz]:", np.round(fn_true, 3), " |phi(DOF2,mode2)| =", f"{abs(phi[1,1]):.1e}")
    frf = wrap(freq, H, ["DOF2 (node)", "DOF1"])
    init = fn_true * [1.04, 0.95, 1.03]
    for name, kind, idx in [("SIMO @DOF2 (node input)", "s", 0), ("SIMO @DOF1", "s", 1), ("MIMO (both)", "m", None)]:
        fit = (
            fit_modal_parameters(frf, init, input_index=idx, iterations=20)
            if kind == "s"
            else fit_modal_parameters_mimo(frf, init, iterations=20)
        )
        print(f"{name:26s} fn={np.round(np.sort(fit.natural_frequency), 3)} zeta={np.round(fit.damping_ratio, 4)}")


def experiment_noise(trials=15):
    print("=" * 70)
    print("Exp 2: 4-DOF chain, inputs DOF1&2, zeta=0.04, 5% noise, MC trials.")
    M, K = chain_system(4)
    freq = np.arange(0.5, 40.05, 0.05)
    zeta = 0.04
    H0, fn_true, _ = make_frf(M, K, zeta, [0, 1], freq)
    floor = 0.02 * np.median(np.abs(H0))
    res = {"SIMO@1": ([], []), "SIMO@2": ([], []), "MIMO": ([], [])}
    for _ in range(trials):
        noise = 1 + 0.05 * (rng.standard_normal(H0.shape) + 1j * rng.standard_normal(H0.shape))
        add = floor * (rng.standard_normal(H0.shape) + 1j * rng.standard_normal(H0.shape))
        frf = wrap(freq, H0 * noise + add, ["in1", "in2"])
        init = fn_true * (1 + rng.uniform(-0.05, 0.05, 4))
        for name, kind, idx in [("SIMO@1", "s", 0), ("SIMO@2", "s", 1), ("MIMO", "m", None)]:
            fit = (
                fit_modal_parameters(frf, init, input_index=idx, iterations=15)
                if kind == "s"
                else fit_modal_parameters_mimo(frf, init, iterations=15)
            )
            res[name][0].append((np.abs(np.sort(fit.natural_frequency) - fn_true) / fn_true).max())
            res[name][1].append(np.abs(fit.damping_ratio - zeta).max())
    for name, (a, z) in res.items():
        a, z = np.array(a), np.array(z)
        print(
            f"{name:8s} max fn err: mean={a.mean():.2e} worst={a.max():.2e} | "
            f"max zeta err: mean={z.mean():.2e} worst={z.max():.2e}"
        )


def test_mimo_recovers_mode_when_one_input_is_at_a_node():
    M, K = chain_system(3, fixed_both=True)
    freq = np.arange(0.5, 40.05, 0.05)
    zeta = 0.02
    H, fn_true, phi = make_frf(M, K, zeta, [1, 0], freq)
    assert abs(phi[1, 1]) < 1e-10

    frf = wrap(freq, H, ["DOF2 (node)", "DOF1"])
    init = fn_true * [1.04, 0.95, 1.03]
    simo_node = fit_modal_parameters(frf, init, input_index=0, iterations=20)
    mimo = fit_modal_parameters_mimo(frf, init, iterations=20)

    simo_error = np.max(np.abs(np.sort(simo_node.natural_frequency) - fn_true) / fn_true)
    mimo_error = np.max(np.abs(np.sort(mimo.natural_frequency) - fn_true) / fn_true)

    assert mimo_error < 1e-4
    assert simo_error > 1e-2


def test_mimo_noise_robustness_stays_within_expected_error():
    M, K = chain_system(4)
    freq = np.arange(0.5, 40.05, 0.05)
    zeta = 0.04
    H0, fn_true, _ = make_frf(M, K, zeta, [0, 1], freq)
    floor = 0.02 * np.median(np.abs(H0))
    local_rng = np.random.default_rng(7)
    fn_errors = []
    damping_errors = []

    for _ in range(5):
        noise = 1 + 0.05 * (local_rng.standard_normal(H0.shape) + 1j * local_rng.standard_normal(H0.shape))
        add = floor * (local_rng.standard_normal(H0.shape) + 1j * local_rng.standard_normal(H0.shape))
        frf = wrap(freq, H0 * noise + add, ["in1", "in2"])
        init = fn_true * (1 + local_rng.uniform(-0.05, 0.05, 4))
        fit = fit_modal_parameters_mimo(frf, init, iterations=15)
        fn_errors.append(np.max(np.abs(np.sort(fit.natural_frequency) - fn_true) / fn_true))
        damping_errors.append(np.max(np.abs(fit.damping_ratio - zeta)))

    assert max(fn_errors) < 5e-3
    assert max(damping_errors) < 2e-2


# -------------------------------------------------- bundled tower sample ----
def experiment_tower_sample():
    print("=" * 70)
    print("Exp 3: bundled synthetic tower sample, 3 inputs at node 20 (band 5-50 Hz).")
    items = [
        read_frequency_response_csv(SAMPLE_DIR / f"sample_FRF_synth_{d}.csv", measured_mode=1, input_name=f"synth {d}")
        for d in "XYZ"
    ]
    frf = select_frequency_band(combine_frequency_responses(items), 5.0, 50.0)
    truth = pd.read_csv(SAMPLE_DIR / "sample_synth_truth.csv")
    truth = truth[(truth["Natural frequency [Hz]"] >= 5) & (truth["Natural frequency [Hz]"] <= 50)]
    print(f"true modes in band: {len(truth)}")
    for i, name in enumerate([None] + frf.input_names):
        p = detect_resonance_peaks(frf, input_index=None if name is None else i - 1, peak_count=10)
        tag = "all inputs" if name is None else name
        print(f"peaks seen from {tag}:", np.round(p["Frequency [Hz]"].to_numpy(), 2))

    init = detect_initial_poles(frf, input_index=None, method="lscf", max_modes=10)["Frequency [Hz]"].tolist()
    fits = {}
    for name, kind, idx in [("SIMO@X", "s", 0), ("SIMO@Y", "s", 1), ("SIMO@Z", "s", 2), ("MIMO", "m", None)]:
        t0 = time.time()
        fits[name] = (
            fit_modal_parameters(frf, init, input_index=idx, iterations=12)
            if kind == "s"
            else fit_modal_parameters_mimo(frf, init, iterations=12)
        )
        print(f"{name}: {time.time() - t0:.1f}s")

    rows = []
    for name, fit in fits.items():
        order = np.argsort(fit.natural_frequency)
        rows.append([name] + [f"{fit.natural_frequency[k]:.2f} ({fit.damping_ratio[k] * 100:.2f}%)" for k in order])
    print(pd.DataFrame(rows, columns=["fit"] + [f"mode{k + 1}" for k in range(len(init))]).to_string(index=False))

    print("max |fn error| of fitted poles vs nearest true mode:")
    true_fn = truth["Natural frequency [Hz]"].to_numpy()
    for name, fit in fits.items():
        errors = [np.min(np.abs(true_fn - f)) / f for f in fit.natural_frequency]
        print(f"  {name}: {max(errors):.2e}")

    mimo = fits["MIMO"]
    order_m = np.argsort(mimo.natural_frequency)
    print("MAC of SIMO mode shapes vs MIMO:")
    for name in ["SIMO@X", "SIMO@Y", "SIMO@Z"]:
        fit = fits[name]
        order_s = np.argsort(fit.natural_frequency)
        macs = []
        for ks, km in zip(order_s, order_m):
            a, b = fit.residues[:, ks], mimo.residues[:, km]
            macs.append(abs(a.conj() @ b) ** 2 / ((a.conj() @ a).real * (b.conj() @ b).real))
        print(f"  {name}: " + "  ".join(f"{m:.3f}" for m in macs))

    part = np.abs(mimo.input_coefficients[:, order_m])
    part = part / part.max(axis=0, keepdims=True)
    print("MIMO input participation |Pr| (normalized per mode):")
    print(
        pd.DataFrame(
            part, index=mimo.input_names, columns=[f"{mimo.natural_frequency[k]:.1f}Hz" for k in order_m]
        )
        .round(3)
        .to_string()
    )


def test_bundled_tower_sample_mimo_matches_ground_truth_frequencies():
    items = [
        read_frequency_response_csv(SAMPLE_DIR / f"sample_FRF_synth_{d}.csv", measured_mode=1, input_name=f"synth {d}")
        for d in "XYZ"
    ]
    frf = select_frequency_band(combine_frequency_responses(items), 5.0, 50.0)
    truth = pd.read_csv(SAMPLE_DIR / "sample_synth_truth.csv")
    truth = truth[(truth["Natural frequency [Hz]"] >= 5) & (truth["Natural frequency [Hz]"] <= 50)]
    true_fn = truth["Natural frequency [Hz]"].to_numpy()

    init = detect_initial_poles(frf, input_index=None, method="lscf", max_modes=10)["Frequency [Hz]"].tolist()
    fit = fit_modal_parameters_mimo(frf, init, iterations=12)
    errors = [np.min(np.abs(true_fn - f)) / f for f in fit.natural_frequency]

    assert len(fit.natural_frequency) >= 8
    assert max(errors) < 1e-2


if __name__ == "__main__":
    experiment_node_input()
    experiment_noise()
    experiment_tower_sample()

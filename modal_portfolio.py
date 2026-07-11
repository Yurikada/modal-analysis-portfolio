from __future__ import annotations

from dataclasses import dataclass
from io import StringIO
from pathlib import Path
from typing import BinaryIO

import numpy as np
import pandas as pd
from scipy import linalg
from scipy import signal
from scipy import sparse
from scipy.signal import find_peaks


TRANSLATION_DOFS = (1, 2, 3)
ROTATION_DOFS = (4, 5, 6)
_EPS = np.finfo(float).eps


@dataclass
class FrequencyResponse:
    frequency: np.ndarray
    response: np.ndarray
    labels: pd.DataFrame
    input_names: list[str]
    source: str

    @property
    def output_count(self) -> int:
        return self.response.shape[0]

    @property
    def input_count(self) -> int:
        return self.response.shape[2]


@dataclass
class ModalFitResult:
    natural_frequency: np.ndarray
    damping_ratio: np.ndarray
    sigma: np.ndarray
    damped_angular_frequency: np.ndarray
    residues: np.ndarray
    residual_flexibility: np.ndarray
    residual_rigidity: np.ndarray
    reconstructed: np.ndarray
    objective: np.ndarray
    input_index: int

    @property
    def mode_count(self) -> int:
        return len(self.natural_frequency)


@dataclass
class MimoModalFitResult:
    natural_frequency: np.ndarray
    damping_ratio: np.ndarray
    sigma: np.ndarray
    damped_angular_frequency: np.ndarray
    residues: np.ndarray  # (output, mode) complex output-side coefficients Ur + jVr (scaled)
    input_coefficients: np.ndarray  # (input, mode) complex input-side coefficients Pr + jQr
    residual_flexibility: np.ndarray  # (output, input)
    residual_rigidity: np.ndarray  # (output, input)
    reconstructed: np.ndarray  # (output, frequency, input)
    objective: np.ndarray
    input_names: list[str]

    @property
    def mode_count(self) -> int:
        return len(self.natural_frequency)

    @property
    def input_count(self) -> int:
        return self.input_coefficients.shape[0]


@dataclass
class StructuralModificationResult:
    summary: pd.DataFrame
    modal_summary: pd.DataFrame
    frequency: np.ndarray
    baseline_frf: np.ndarray
    modified_frf: np.ndarray
    response_labels: pd.DataFrame
    connected_labels: pd.DataFrame
    reduced_mass: np.ndarray
    reduced_stiffness: np.ndarray


def load_nodes(path_or_file) -> pd.DataFrame:
    nodes = pd.read_csv(path_or_file)
    required = {"ID", "x", "y", "z"}
    missing = required.difference(nodes.columns)
    if missing:
        raise ValueError(f"nodes CSV is missing columns: {', '.join(sorted(missing))}")
    return nodes


def load_elements(path_or_file) -> pd.DataFrame:
    elements = pd.read_csv(path_or_file)
    required = {"node1", "node2"}
    missing = required.difference(elements.columns)
    if missing:
        raise ValueError(f"elements CSV is missing columns: {', '.join(sorted(missing))}")
    if "line_color" not in elements.columns:
        elements["line_color"] = "#64748b"
    if "part" not in elements.columns:
        elements["part"] = "structure"
    return elements


def read_frequency_response_csv(
    source,
    *,
    measured_mode: int = 0,
    input_name: str | None = None,
    input_direction: float = 1.0,
) -> FrequencyResponse:
    text = _read_text(source)
    lines = text.splitlines()
    data_start = _find_frequency_header(lines)
    if data_start is None:
        raise ValueError("Could not find a Frequency header row in the FRF CSV.")

    data = pd.read_csv(StringIO("\n".join(lines[data_start:])))
    if "Frequency" not in data.columns:
        raise ValueError("FRF CSV must contain a Frequency column.")

    frequency = data["Frequency"].to_numpy(dtype=float)
    labels = _parse_frf_labels(lines[:data_start], data.columns)
    response_count = (data.shape[1] - 1) // 2
    response = np.zeros((response_count, len(frequency), 1), dtype=complex)

    jw = 2j * np.pi * frequency
    conversion = np.ones_like(jw, dtype=complex)
    if measured_mode:
        nonzero = frequency != 0
        conversion = np.zeros_like(jw, dtype=complex)
        conversion[nonzero] = jw[nonzero] ** (-measured_mode)

    for index in range(response_count):
        magnitude = data.iloc[:, 2 * index + 1].to_numpy(dtype=float)
        phase = data.iloc[:, 2 * index + 2].to_numpy(dtype=float)
        direction = float(labels.loc[index, "Direction"])
        if input_direction * direction < 0:
            phase = phase + 180.0
        response[index, :, 0] = magnitude * np.exp(1j * np.deg2rad(phase)) * conversion

    return FrequencyResponse(
        frequency=frequency,
        response=response,
        labels=labels,
        input_names=[input_name or _source_name(source)],
        source=_source_name(source),
    )


def combine_frequency_responses(items: list[FrequencyResponse]) -> FrequencyResponse:
    if not items:
        raise ValueError("At least one FRF dataset is required.")
    base = items[0]
    tensors = []
    for item in items:
        if not np.array_equal(base.labels[["Node", "DOF"]].values, item.labels[["Node", "DOF"]].values):
            raise ValueError("All FRF files must use the same response point order for MIMO analysis.")
        if not np.allclose(base.frequency, item.frequency):
            aligned = np.zeros_like(base.response)
            for row in range(item.response.shape[0]):
                aligned[row, :, 0] = np.interp(base.frequency, item.frequency, item.response[row, :, 0].real) + 1j * np.interp(
                    base.frequency, item.frequency, item.response[row, :, 0].imag
                )
            tensors.append(aligned)
        else:
            tensors.append(item.response)
    return FrequencyResponse(
        frequency=base.frequency,
        response=np.concatenate(tensors, axis=2),
        labels=base.labels.copy(),
        input_names=[item.input_names[0] for item in items],
        source=", ".join(item.source for item in items),
    )


def frequency_response_from_time_csv(
    source,
    *,
    input_columns: list[str],
    output_columns: list[str],
    node_dof_map: pd.DataFrame,
    sampling_rate: float | None = None,
    segment_length: int = 2048,
) -> FrequencyResponse:
    data = pd.read_csv(source)
    if not input_columns or not output_columns:
        raise ValueError("Select at least one input column and one output column.")

    if sampling_rate is None:
        time_col = data.columns[0]
        time = data[time_col].to_numpy(dtype=float)
        sampling_rate = 1.0 / np.median(np.diff(time))

    inputs = data[input_columns].to_numpy(dtype=float)
    outputs = data[output_columns].to_numpy(dtype=float)
    nperseg = min(segment_length, len(data))

    frequency, _ = signal.welch(inputs[:, 0], fs=sampling_rate, nperseg=nperseg)
    response = np.zeros((len(output_columns), len(frequency), len(input_columns)), dtype=complex)

    sxx = np.zeros((len(frequency), len(input_columns), len(input_columns)), dtype=complex)
    syx = np.zeros((len(frequency), len(output_columns), len(input_columns)), dtype=complex)

    for i in range(len(input_columns)):
        for j in range(len(input_columns)):
            _, sxx[:, i, j] = signal.csd(inputs[:, i], inputs[:, j], fs=sampling_rate, nperseg=nperseg)
    for output_index in range(len(output_columns)):
        for input_index in range(len(input_columns)):
            _, syx[:, output_index, input_index] = signal.csd(
                outputs[:, output_index], inputs[:, input_index], fs=sampling_rate, nperseg=nperseg
            )

    for frequency_index in range(len(frequency)):
        response[:, frequency_index, :] = syx[frequency_index] @ np.linalg.pinv(sxx[frequency_index])

    labels = node_dof_map.loc[node_dof_map["Column"].isin(output_columns), ["Node", "DOF", "Direction"]].copy()
    labels = labels.reset_index(drop=True)
    labels["Label"] = output_columns

    return FrequencyResponse(
        frequency=frequency,
        response=response,
        labels=labels,
        input_names=input_columns,
        source=_source_name(source),
    )


def infer_node_dof_columns(columns: list[str]) -> pd.DataFrame:
    rows = []
    for column in columns:
        token = str(column).strip()
        node = None
        dof = None
        digits = "".join(ch for ch in token if ch.isdigit())
        if digits:
            node = int(digits)
        upper = token.upper()
        if upper.endswith("X"):
            dof = 1
        elif upper.endswith("Y"):
            dof = 2
        elif upper.endswith("Z"):
            dof = 3
        if node is not None and dof is not None:
            rows.append({"Column": column, "Node": node, "DOF": dof, "Direction": 1.0})
    return pd.DataFrame(rows)


def estimate_rotations(
    frf: FrequencyResponse,
    nodes: pd.DataFrame,
    elements: pd.DataFrame,
    *,
    target_nodes: list[int] | None = None,
) -> tuple[pd.DataFrame, dict[int, np.ndarray]]:
    translations = _translation_lookup(frf)
    node_positions = nodes.set_index("ID")[["x", "y", "z"]].astype(float)
    neighbors = _neighbor_map(elements)
    if target_nodes is None:
        target_nodes = sorted(set(translations).intersection(neighbors))

    rows = []
    rotation_by_node: dict[int, np.ndarray] = {}
    for node in target_nodes:
        if node not in translations or node not in node_positions.index:
            continue
        usable_neighbors = [
            neighbor for neighbor in neighbors.get(node, []) if neighbor in translations and neighbor in node_positions.index
        ]
        if not usable_neighbors:
            continue

        a_blocks = []
        b_blocks = []
        origin = node_positions.loc[node].to_numpy(dtype=float)
        u0 = translations[node]
        for neighbor in usable_neighbors:
            r = node_positions.loc[neighbor].to_numpy(dtype=float) - origin
            a_blocks.append(-_skew(r))
            b_blocks.append(translations[neighbor] - u0)
        a = np.vstack(a_blocks)
        b = np.vstack(b_blocks)
        theta = np.linalg.pinv(a) @ b.reshape((b.shape[0], -1))
        theta = theta.reshape((3, frf.response.shape[1], frf.response.shape[2]))
        rotation_by_node[node] = theta

        magnitude = np.linalg.norm(theta, axis=0)
        peak_index = np.unravel_index(np.nanargmax(np.abs(magnitude)), magnitude.shape)
        rows.append(
            {
                "Node": node,
                "Neighbors": len(usable_neighbors),
                "Peak rotation": float(np.abs(magnitude[peak_index])),
                "Peak frequency [Hz]": float(frf.frequency[peak_index[0]]),
                "Input": frf.input_names[peak_index[1]],
                "Mean rotation": float(np.nanmean(np.abs(magnitude))),
            }
        )

    return pd.DataFrame(rows).sort_values("Peak rotation", ascending=False), rotation_by_node


def select_frequency_band(frf: FrequencyResponse, minimum: float, maximum: float) -> FrequencyResponse:
    mask = (frf.frequency >= minimum) & (frf.frequency <= maximum)
    return FrequencyResponse(
        frequency=frf.frequency[mask],
        response=frf.response[:, mask, :],
        labels=frf.labels.copy(),
        input_names=frf.input_names.copy(),
        source=frf.source,
    )


def detect_resonance_peaks(
    frf: FrequencyResponse,
    *,
    input_index: int | None = 0,
    peak_count: int = 8,
    prominence_ratio: float = 0.05,
) -> pd.DataFrame:
    if input_index is None:
        average = np.nanmean(np.abs(frf.response), axis=(0, 2))
    else:
        average = np.nanmean(np.abs(frf.response[:, :, input_index]), axis=0)
    if not np.any(np.isfinite(average)):
        return pd.DataFrame(columns=["Frequency [Hz]", "Magnitude", "Prominence"])
    prominence = max(np.nanmax(average) * prominence_ratio, np.finfo(float).eps)
    peak_indices, properties = find_peaks(average, prominence=prominence)
    if len(peak_indices) == 0:
        peak_indices = np.argsort(average)[-peak_count:]
        prominences = np.zeros(len(peak_indices))
    else:
        prominences = properties.get("prominences", np.zeros(len(peak_indices)))
    order = np.argsort(average[peak_indices])[::-1][:peak_count]
    peak_indices = peak_indices[order]
    prominences = prominences[order]
    result = pd.DataFrame(
        {
            "Frequency [Hz]": frf.frequency[peak_indices],
            "Magnitude": average[peak_indices],
            "Prominence": prominences,
        }
    )
    return result.sort_values("Frequency [Hz]").reset_index(drop=True)


def cmif(frf: FrequencyResponse) -> np.ndarray:
    """Complex Mode Indicator Function.

    Singular values of the (output x input) FRF matrix at every frequency
    line, shape (frequency, min(outputs, inputs)). Peaks of the first
    singular value indicate modes excited by any input; simultaneous peaks
    of lower singular values reveal repeated or closely spaced modes.
    """
    h = np.transpose(frf.response, (1, 0, 2))
    return np.linalg.svd(h, compute_uv=False)


def simo_indicator(frf: FrequencyResponse, input_index: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """Single-reference detection curves for one input.

    Returns (amplitude, mif): amplitude is the RMS of |H| over all outputs
    (peaks at resonances); mif is the normal Mode Indicator Function
    sum(|Re H| |H|) / sum(|H|^2), which dips toward 0 at resonances where the
    response becomes imaginary-dominant. Using both curbs false peaks.
    """
    h = frf.response[:, :, input_index]
    amplitude = np.sqrt(np.nanmean(np.abs(h) ** 2, axis=0))
    denominator = np.maximum(np.nansum(np.abs(h) ** 2, axis=0), _EPS)
    mif = np.nansum(np.abs(np.real(h)) * np.abs(h), axis=0) / denominator
    return amplitude, mif


def _lscf_poles(h_pairs: np.ndarray, frequency: np.ndarray, order: int, dt: float) -> tuple[np.ndarray, np.ndarray]:
    """Common-denominator LSCF poles for one model order.

    z-domain least-squares complex frequency estimator: every response/input
    pair shares one denominator polynomial. The numerators are eliminated
    per pair through the reduced normal equations, leaving one small
    (order x order) system for the denominator coefficients.
    """
    w = 2 * np.pi * frequency
    z = np.exp(1j * w * dt)
    basis = z[:, np.newaxis] ** np.arange(order + 1)[np.newaxis, :]
    gram = np.real(basis.conj().T @ basis)
    cross = np.einsum("kr,pk,kc->prc", basis.conj(), -h_pairs, basis).real
    diag = np.real(basis.conj().T @ (np.sum(np.abs(h_pairs) ** 2, axis=0)[:, np.newaxis] * basis))
    reduced = diag - np.matmul(cross.transpose(0, 2, 1), np.linalg.solve(gram, cross)).sum(axis=0)
    try:
        denominator = -np.linalg.solve(reduced[:order, :order], reduced[:order, order])
    except np.linalg.LinAlgError:
        denominator = -np.linalg.lstsq(reduced[:order, :order], reduced[:order, order], rcond=None)[0]
    roots = np.roots(np.concatenate([denominator, [1.0]])[::-1])
    lam = np.log(roots + _EPS) / dt
    fn = np.abs(lam) / (2 * np.pi)
    zeta = -np.real(lam) / np.maximum(np.abs(lam), _EPS)
    keep = (np.imag(lam) > 0) & (zeta > 1e-5) & (zeta < 0.5) & (fn > frequency[0]) & (fn < frequency[-1])
    return fn[keep], zeta[keep]


def lscf_stabilization(
    frf: FrequencyResponse,
    *,
    input_index: int | None = None,
    max_order: int = 40,
    order_step: int = 2,
    max_pairs: int = 40,
    freq_tol: float = 0.01,
    damp_tol: float = 0.10,
    min_stable: int = 3,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """LSCF pole estimation with an automatic stabilization diagram.

    This is a self-contained common-denominator LSCF implementation with an
    automatic selection rule: a pole at order n is "stable" when a pole at
    order n-step matches within ``freq_tol`` (frequency, relative) and
    ``damp_tol`` (damping, relative); stable poles from all orders are
    clustered and clusters appearing at least ``min_stable`` times are kept.

    Returns (diagram, poles): the full candidate table (for plotting the
    stabilization diagram) and the consolidated pole list with median
    frequency/damping per cluster.
    """
    response = frf.response if input_index is None else frf.response[:, :, [input_index]]
    pairs = response.transpose(0, 2, 1).reshape(-1, response.shape[1])
    energy = np.nansum(np.abs(pairs) ** 2, axis=1)
    top = np.argsort(energy)[::-1][: min(max_pairs, len(pairs))]
    h_pairs = np.nan_to_num(pairs[top])
    frequency = frf.frequency
    dt = 1.0 / (2.0 * frequency[-1])

    rows = []
    previous = None
    for order in range(order_step, max_order + 1, order_step):
        fn, zeta = _lscf_poles(h_pairs, frequency, order, dt)
        stable = np.zeros(len(fn), dtype=bool)
        if previous is not None and len(previous[0]):
            for i in range(len(fn)):
                relative = np.abs(previous[0] - fn[i]) / fn[i]
                j = int(np.argmin(relative))
                damping_shift = abs(previous[1][j] - zeta[i]) / max(zeta[i], 1e-6)
                stable[i] = bool(relative[j] < freq_tol and damping_shift < damp_tol)
        for i in range(len(fn)):
            rows.append({"Order": order, "Frequency [Hz]": fn[i], "Damping [-]": zeta[i], "Stable": bool(stable[i])})
        previous = (fn, zeta)
    diagram = pd.DataFrame(rows)
    empty = pd.DataFrame(columns=["Frequency [Hz]", "Damping estimate [-]", "Stability count"])
    if diagram.empty:
        return diagram, empty

    clusters: list[dict[str, list[float]]] = []
    for _, row in diagram[diagram["Stable"]].sort_values("Frequency [Hz]").iterrows():
        for cluster in clusters:
            if abs(row["Frequency [Hz]"] - np.median(cluster["f"])) / np.median(cluster["f"]) < 2 * freq_tol:
                cluster["f"].append(row["Frequency [Hz]"])
                cluster["z"].append(row["Damping [-]"])
                break
        else:
            clusters.append({"f": [row["Frequency [Hz]"]], "z": [row["Damping [-]"]]})
    selected = [
        {
            "Frequency [Hz]": float(np.median(cluster["f"])),
            "Damping estimate [-]": float(np.median(cluster["z"])),
            "Stability count": len(cluster["f"]),
        }
        for cluster in clusters
        if len(cluster["f"]) >= min_stable
    ]
    poles = pd.DataFrame(selected).sort_values("Frequency [Hz]").reset_index(drop=True) if selected else empty
    return diagram, poles


def detect_initial_poles(
    frf: FrequencyResponse,
    *,
    input_index: int | None = None,
    max_modes: int = 10,
    prominence_db: float = 6.0,
    min_separation_hz: float | None = None,
    method: str | None = None,
) -> pd.DataFrame:
    """Initial pole (frequency + damping) detection for the iterative fit.

    method="lscf" (default): LSCF + automatic stabilization
    diagram (see lscf_stabilization). Damping estimates come from the pole
    itself, which is far more reliable than half-power widths.

    method="cmif": peaks of the first CMIF singular value, so a mode only
    needs to be excited by one of the inputs to be found. The SV2/SV1 ratio
    at each peak flags possible repeated/close modes.

    method="simo": peaks of the RMS band amplitude of the selected input,
    qualified by the normal-MIF dip at the peak.

    For "cmif"/"simo" the initial damping ratios come from the half-power
    (-3 dB) bandwidth of the detection curve, clipped to [1e-4, 0.2].
    If LSCF finds no stable poles it falls back to "cmif"/"simo".
    """
    frequency = frf.frequency
    if method is None or method == "lscf":
        _, poles = lscf_stabilization(frf, input_index=input_index)
        if not poles.empty:
            poles = poles.sort_values("Stability count", ascending=False).head(max_modes)
            return poles.sort_values("Frequency [Hz]").reset_index(drop=True)
        method = None  # fall back to indicator-based detection
    if method is None:
        method = "cmif" if input_index is None and frf.input_count > 1 else "simo"
    if method == "cmif":
        singular_values = cmif(frf)
        amplitude = singular_values[:, 0]
        quality = singular_values[:, 1] / np.maximum(singular_values[:, 0], _EPS) if singular_values.shape[1] > 1 else None
        quality_name = "SV2/SV1"
    else:
        amplitude, mif = simo_indicator(frf, input_index or 0)
        quality = mif
        quality_name = "MIF"

    finite = np.isfinite(amplitude) & (amplitude > 0)
    if not np.any(finite):
        return pd.DataFrame(columns=["Frequency [Hz]", "Damping estimate [-]", "Level [dB]", "Prominence [dB]", quality_name])
    curve_db = 20.0 * np.log10(np.maximum(amplitude, np.nanmin(amplitude[finite]) * 1e-3))

    distance = None
    if min_separation_hz:
        df = float(np.median(np.diff(frequency))) if len(frequency) > 1 else 1.0
        distance = max(1, int(round(min_separation_hz / df)))
    peak_indices, properties = find_peaks(curve_db, prominence=prominence_db, distance=distance)
    if len(peak_indices) == 0:
        peak_indices, properties = find_peaks(curve_db, prominence=prominence_db / 2.0, distance=distance)
    if len(peak_indices) == 0:
        return pd.DataFrame(columns=["Frequency [Hz]", "Damping estimate [-]", "Level [dB]", "Prominence [dB]", quality_name])

    prominences = properties.get("prominences", np.zeros(len(peak_indices)))
    order = np.argsort(prominences)[::-1][:max_modes]
    selected = np.sort(peak_indices[order])
    all_peaks = np.sort(peak_indices)

    rows = []
    for peak in selected:
        position = np.searchsorted(all_peaks, peak)
        low = int(all_peaks[position - 1]) if position > 0 else 0
        high = int(all_peaks[position + 1]) if position + 1 < len(all_peaks) else len(frequency) - 1
        zeta = _half_power_damping(frequency, amplitude, int(peak), low, high)
        row = {
            "Frequency [Hz]": frequency[peak],
            "Damping estimate [-]": zeta,
            "Level [dB]": curve_db[peak],
            "Prominence [dB]": float(prominences[np.argmax(peak_indices == peak)]) if peak in peak_indices else 0.0,
        }
        if quality is not None:
            row[quality_name] = float(quality[peak])
        rows.append(row)
    return pd.DataFrame(rows)


def _half_power_damping(frequency, amplitude, peak, low, high, default=0.01):
    """Half-power (-3 dB) bandwidth damping estimate around one peak."""
    target = amplitude[peak] / np.sqrt(2.0)
    f_left = None
    for i in range(peak - 1, low - 1, -1):
        if amplitude[i] <= target:
            f_left = float(np.interp(target, [amplitude[i], amplitude[i + 1]], [frequency[i], frequency[i + 1]]))
            break
    f_right = None
    for i in range(peak + 1, high + 1):
        if amplitude[i] <= target:
            f_right = float(np.interp(target, [amplitude[i], amplitude[i - 1]], [frequency[i], frequency[i - 1]]))
            break
    if f_left is None and f_right is None:
        return default
    if f_left is None:
        width = 2.0 * (f_right - frequency[peak])
    elif f_right is None:
        width = 2.0 * (frequency[peak] - f_left)
    else:
        width = f_right - f_left
    if frequency[peak] <= 0 or width <= 0:
        return default
    return float(np.clip(width / (2.0 * frequency[peak]), 1e-4, 0.2))


def _prepare_initial_poles(initial_frequencies, initial_damping_ratio):
    initial_frequencies = np.asarray(initial_frequencies, dtype=float)
    ratio = np.asarray(initial_damping_ratio, dtype=float)
    if ratio.ndim == 0:
        ratio = np.full(initial_frequencies.shape, float(ratio))
    elif ratio.shape != initial_frequencies.shape:
        raise ValueError("initial_damping_ratio must be a scalar or match initial_frequencies in length.")
    mask = np.isfinite(initial_frequencies) & (initial_frequencies > 0)
    initial_frequencies = initial_frequencies[mask]
    ratio = ratio[mask]
    if len(initial_frequencies) == 0:
        raise ValueError("At least one initial modal frequency is required.")
    wdr = 2 * np.pi * initial_frequencies
    sigma = np.maximum(wdr * np.maximum(ratio, 0.0), np.finfo(float).eps)
    return wdr, sigma


def fit_modal_parameters(
    frf: FrequencyResponse,
    initial_frequencies: list[float] | np.ndarray,
    *,
    input_index: int = 0,
    iterations: int = 8,
    initial_damping_ratio: float | np.ndarray = 0.01,
    weight_power: float = 1.0,
) -> ModalFitResult:
    wdr, sigma = _prepare_initial_poles(initial_frequencies, initial_damping_ratio)
    response = frf.response[:, :, input_index]
    w = 2 * np.pi * frf.frequency
    valid = w > 0
    response = response[:, valid]
    w = w[valid]
    residues, _, y, z, wdr, sigma, reconstructed, objective = _differential_iteration_mimo(
        response[:, :, np.newaxis], w, wdr, sigma, iterations=iterations, weight_power=weight_power, estimate_inputs=False
    )
    full_reconstructed = np.zeros((frf.output_count, len(frf.frequency)), dtype=complex)
    full_reconstructed[:, valid] = reconstructed[:, :, 0]
    y = y.reshape(-1)
    z = z.reshape(-1)
    natural_frequency = np.sqrt(np.maximum(wdr**2 + sigma**2, 0.0)) / (2 * np.pi)
    damping_ratio = sigma / np.sqrt(np.maximum(wdr**2 + sigma**2, np.finfo(float).eps))
    return ModalFitResult(
        natural_frequency=natural_frequency,
        damping_ratio=damping_ratio,
        sigma=sigma,
        damped_angular_frequency=wdr,
        residues=residues,
        residual_flexibility=y,
        residual_rigidity=z,
        reconstructed=full_reconstructed,
        objective=objective,
        input_index=input_index,
    )


def fit_modal_parameters_mimo(
    frf: FrequencyResponse,
    initial_frequencies: list[float] | np.ndarray,
    *,
    iterations: int = 8,
    initial_damping_ratio: float | np.ndarray = 0.01,
    weight_power: float = 1.0,
) -> MimoModalFitResult:
    """MIMO differential-iteration fit using all inputs simultaneously.

    Output-side coefficients ``Ur/Vr`` per response DOF, input-side coefficients ``Pr/Qr``
    per excitation point, residual terms ``Y/Z`` per response-input pair, and
    the shared poles ``wdr``/``sigma_r`` are estimated together.
    """
    wdr, sigma = _prepare_initial_poles(initial_frequencies, initial_damping_ratio)
    w = 2 * np.pi * frf.frequency
    valid = w > 0
    response = frf.response[:, valid, :]
    w = w[valid]
    residues, input_coefficients, y, z, wdr, sigma, reconstructed, objective = _differential_iteration_mimo(
        response, w, wdr, sigma, iterations=iterations, weight_power=weight_power
    )
    full_reconstructed = np.zeros((frf.output_count, len(frf.frequency), frf.input_count), dtype=complex)
    full_reconstructed[:, valid, :] = reconstructed
    natural_frequency = np.sqrt(np.maximum(wdr**2 + sigma**2, 0.0)) / (2 * np.pi)
    damping_ratio = sigma / np.sqrt(np.maximum(wdr**2 + sigma**2, np.finfo(float).eps))
    return MimoModalFitResult(
        natural_frequency=natural_frequency,
        damping_ratio=damping_ratio,
        sigma=sigma,
        damped_angular_frequency=wdr,
        residues=residues,
        input_coefficients=input_coefficients,
        residual_flexibility=y,
        residual_rigidity=z,
        reconstructed=full_reconstructed,
        objective=objective,
        input_names=frf.input_names.copy(),
    )


def input_participation_table(fit: MimoModalFitResult) -> pd.DataFrame:
    rows = []
    for input_index, input_name in enumerate(fit.input_names):
        for mode_index in range(fit.mode_count):
            value = fit.input_coefficients[input_index, mode_index]
            rows.append(
                {
                    "Input": input_name,
                    "Mode": mode_index + 1,
                    "Natural frequency [Hz]": fit.natural_frequency[mode_index],
                    "Magnitude": np.abs(value),
                    "Phase [deg]": np.rad2deg(np.angle(value)),
                    "Real": np.real(value),
                    "Imag": np.imag(value),
                }
            )
    return pd.DataFrame(rows)


def modal_summary(fit: ModalFitResult) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "Mode": np.arange(1, fit.mode_count + 1),
            "Natural frequency [Hz]": fit.natural_frequency,
            "Damping ratio [-]": fit.damping_ratio,
            "Damping [%]": fit.damping_ratio * 100.0,
            "Sigma [rad/s]": fit.sigma,
            "Damped omega [rad/s]": fit.damped_angular_frequency,
        }
    )


def mode_shape_table(fit: ModalFitResult, labels: pd.DataFrame, *, mode_index: int) -> pd.DataFrame:
    values = fit.residues[:, mode_index]
    table = labels[["Label", "Node", "DOF"]].copy()
    table["Real"] = np.real(values)
    table["Imag"] = np.imag(values)
    table["Magnitude"] = np.abs(values)
    table["Phase [deg]"] = np.rad2deg(np.angle(values))
    max_value = table["Magnitude"].max()
    table["Normalized magnitude"] = table["Magnitude"] / max_value if max_value else 0.0
    return table


def displacement_shape_from_vector(
    labels: pd.DataFrame,
    values: np.ndarray,
    nodes: pd.DataFrame,
) -> np.ndarray:
    node_ids = nodes["ID"].astype(int).to_list()
    shape = np.zeros((len(node_ids), 3), dtype=complex)
    node_to_row = {node_id: index for index, node_id in enumerate(node_ids)}
    for value, label in zip(values, labels.itertuples()):
        node = int(label.Node)
        dof = int(label.DOF)
        if node in node_to_row and dof in TRANSLATION_DOFS:
            shape[node_to_row[node], dof - 1] = value
    return shape


def frf_shape_at_frequency(frf: FrequencyResponse, nodes: pd.DataFrame, *, frequency: float, input_index: int = 0) -> np.ndarray:
    index = int(np.argmin(np.abs(frf.frequency - frequency)))
    return displacement_shape_from_vector(frf.labels, frf.response[:, index, input_index], nodes)


def mode_displacement_shape(fit: ModalFitResult, labels: pd.DataFrame, nodes: pd.DataFrame, *, mode_index: int) -> np.ndarray:
    return displacement_shape_from_vector(labels, fit.residues[:, mode_index], nodes)


def strain_summary(nodes: pd.DataFrame, elements: pd.DataFrame, shape: np.ndarray) -> pd.DataFrame:
    node_index = {int(node): idx for idx, node in enumerate(nodes["ID"])}
    coords = nodes[["x", "y", "z"]].to_numpy(dtype=float)
    rows = []
    for _, element in elements.iterrows():
        n1 = int(element["node1"])
        n2 = int(element["node2"])
        if n1 not in node_index or n2 not in node_index:
            continue
        i = node_index[n1]
        j = node_index[n2]
        vector = coords[j] - coords[i]
        length = np.linalg.norm(vector)
        if length <= 0:
            continue
        unit = vector / length
        delta = shape[j] - shape[i]
        axial = np.dot(delta, unit) / length
        rows.append(
            {
                "Element": element.get("ID", len(rows) + 1),
                "node1": n1,
                "node2": n2,
                "part": element.get("part", "structure"),
                "Axial strain magnitude": float(np.abs(axial)),
                "Axial strain real": float(np.real(axial)),
                "Axial strain imag": float(np.imag(axial)),
            }
        )
    return pd.DataFrame(rows).sort_values("Axial strain magnitude", ascending=False)


def mac_matrix(shapes: np.ndarray) -> np.ndarray:
    phi = np.asarray(shapes, dtype=complex)
    numerator = np.abs(phi.conj().T @ phi) ** 2
    denominator = np.real(np.diag(phi.conj().T @ phi))
    denominator = denominator[:, None] * denominator[None, :]
    return np.divide(numerator, denominator, out=np.zeros_like(numerator, dtype=float), where=denominator != 0)


def oma_contribution(
    oma_shape: np.ndarray,
    fit: ModalFitResult,
) -> pd.DataFrame:
    phi = fit.residues
    coeff = np.linalg.pinv(phi) @ oma_shape.reshape((-1, 1))
    scaled = coeff.reshape(-1) * np.linalg.norm(phi, axis=0)
    norm = np.linalg.norm(scaled)
    contribution = np.abs(scaled / norm * 100.0) if norm else np.zeros_like(scaled, dtype=float)
    return pd.DataFrame(
        {
            "Mode": np.arange(1, fit.mode_count + 1),
            "Natural frequency [Hz]": fit.natural_frequency,
            "Contribution [%]": contribution,
        }
    ).sort_values("Contribution [%]", ascending=False)


def modification_template(nodes: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    node_template = nodes[["ID", "x", "y", "z"]].copy()
    element_template = pd.DataFrame(
        columns=["ID", "node1", "node2", "part", "line_color", "rho", "Angle", "E", "G", "A", "Ix", "Iy", "Iz"]
    )
    return node_template, element_template


def beam_change_summary(modified_elements: pd.DataFrame, modified_nodes: pd.DataFrame) -> pd.DataFrame:
    rows = []
    if modified_elements.empty:
        return pd.DataFrame(columns=["Element", "Length", "Mass", "Axial stiffness", "Bending stiffness Y", "Bending stiffness Z"])
    node_lookup = modified_nodes.set_index("ID")[["x", "y", "z"]].astype(float)
    for _, element in modified_elements.iterrows():
        if int(element["node1"]) not in node_lookup.index or int(element["node2"]) not in node_lookup.index:
            continue
        p1 = node_lookup.loc[int(element["node1"])].to_numpy()
        p2 = node_lookup.loc[int(element["node2"])].to_numpy()
        length = float(np.linalg.norm(p2 - p1))
        if length <= 0:
            continue
        rho = float(element.get("rho", 0.0))
        area = float(element.get("A", 0.0))
        young = float(element.get("E", 0.0))
        iy = float(element.get("Iy", 0.0))
        iz = float(element.get("Iz", 0.0))
        rows.append(
            {
                "Element": element.get("ID", len(rows) + 1),
                "Length": length,
                "Mass": rho * area * length,
                "Axial stiffness": young * area / length if length else 0.0,
                "Bending stiffness Y": young * iy / length**3 if length else 0.0,
                "Bending stiffness Z": young * iz / length**3 if length else 0.0,
            }
        )
    return pd.DataFrame(rows)


def simulate_structural_modification(
    fit: ModalFitResult | MimoModalFitResult,
    labels: pd.DataFrame,
    nodes: pd.DataFrame,
    elements: pd.DataFrame,
    modified_nodes: pd.DataFrame,
    modified_elements: pd.DataFrame,
    frequency: np.ndarray,
    *,
    reference_node: int | None = None,
    reference_dof: int | None = None,
) -> StructuralModificationResult:
    """Estimate structural-change effects using modal projection.

      1. assemble added beam dM/dK on translational + rotational DOFs,
      2. statically condense DOFs introduced only by added nodes,
      3. estimate existing-node rotations from measured translation mode shapes,
      4. project dM/dK into the identified modal subspace,
      5. reconstruct baseline and modified FRFs for one reference force DOF.

    The result is a screening model, not a replacement for a full validated FEM.
    """
    if modified_elements.empty:
        raise ValueError("modified_elements is empty.")
    mode_count = fit.mode_count
    residues = np.asarray(fit.residues[:, :mode_count], dtype=complex)
    if residues.size == 0:
        raise ValueError("Run modal fit before structural modification simulation.")

    response_labels = labels[["Label", "Node", "DOF"]].copy() if "Label" in labels.columns else labels[["Node", "DOF"]].copy()
    response_labels["Node"] = response_labels["Node"].astype(int)
    response_labels["DOF"] = response_labels["DOF"].astype(int)
    reference_index = _reference_label_index(response_labels, residues, reference_node, reference_dof)
    reference_node = int(response_labels.iloc[reference_index]["Node"])
    reference_dof = int(response_labels.iloc[reference_index]["DOF"])

    mass_normalized = _reference_mass_normalize_modes(residues, fit.damped_angular_frequency, reference_index)
    rotation_modes = _rotation_modes_from_translations(mass_normalized, response_labels, nodes, elements)
    connected_labels, reduced_mass, reduced_stiffness = _assemble_reduced_modification_matrices(
        response_labels, nodes, elements, modified_nodes, modified_elements
    )
    phi_connected = _expand_modes_to_connected_labels(mass_normalized, rotation_modes, response_labels, connected_labels)
    modal_delta_mass = phi_connected.conj().T @ reduced_mass @ phi_connected
    modal_delta_stiffness = phi_connected.conj().T @ reduced_stiffness @ phi_connected

    omega_n = 2.0 * np.pi * np.asarray(fit.natural_frequency, dtype=float)
    sigma = np.asarray(fit.sigma, dtype=float)
    modal_mass = np.eye(mode_count, dtype=complex)
    modal_damping = np.diag(2.0 * sigma.astype(complex))
    modal_stiffness = np.diag((omega_n**2).astype(complex))
    modified_mass = modal_mass + modal_delta_mass
    modified_stiffness = modal_stiffness + modal_delta_stiffness

    force = np.zeros((len(connected_labels), 1), dtype=complex)
    force_index = _label_index(connected_labels, reference_node, reference_dof)
    if force_index is None:
        raise ValueError("Reference DOF is not present in the connected modification labels.")
    force[force_index, 0] = 1.0

    baseline_frf = _reconstruct_modal_frf(phi_connected, modal_mass, modal_damping, modal_stiffness, force, frequency)
    modified_frf = _reconstruct_modal_frf(phi_connected, modified_mass, modal_damping, modified_stiffness, force, frequency)
    baseline_response = baseline_frf[: len(response_labels)]
    modified_response = modified_frf[: len(response_labels)]

    baseline_freq = np.asarray(fit.natural_frequency, dtype=float)
    modified_freq = _matched_modal_frequencies(modified_mass, modified_stiffness, baseline_freq)
    delta_mass = np.real(np.diag(modal_delta_mass))
    delta_stiffness = np.real(np.diag(modal_delta_stiffness))
    modal_table = pd.DataFrame(
        {
            "Mode": np.arange(1, mode_count + 1),
            "Baseline fn [Hz]": baseline_freq,
            "Modified fn [Hz]": modified_freq,
            "Delta fn [Hz]": modified_freq - baseline_freq,
            "Delta fn [%]": np.divide(
                modified_freq - baseline_freq,
                baseline_freq,
                out=np.zeros_like(modified_freq),
                where=baseline_freq != 0,
            )
            * 100.0,
            "Projected added modal mass": delta_mass,
            "Projected added modal stiffness": delta_stiffness,
        }
    )

    summary = beam_change_summary(modified_elements, modified_nodes)
    return StructuralModificationResult(
        summary=summary,
        modal_summary=modal_table,
        frequency=np.asarray(frequency, dtype=float),
        baseline_frf=baseline_response,
        modified_frf=modified_response,
        response_labels=response_labels,
        connected_labels=connected_labels,
        reduced_mass=reduced_mass,
        reduced_stiffness=reduced_stiffness,
    )


def _reference_label_index(labels: pd.DataFrame, residues: np.ndarray, node: int | None, dof: int | None) -> int:
    if node is not None and dof is not None:
        index = _label_index(labels, int(node), int(dof))
        if index is not None:
            return index
    magnitudes = np.linalg.norm(residues, axis=1)
    if magnitudes.size == 0 or not np.isfinite(magnitudes).any():
        return 0
    return int(np.nanargmax(magnitudes))


def _label_index(labels: pd.DataFrame, node: int, dof: int) -> int | None:
    match = labels[(labels["Node"].astype(int) == int(node)) & (labels["DOF"].astype(int) == int(dof))]
    if match.empty:
        return None
    return int(match.index[0])


def _reference_mass_normalize_modes(residues: np.ndarray, wdr: np.ndarray, reference_index: int) -> np.ndarray:
    reference = residues[reference_index]
    scale = np.ones(residues.shape[1], dtype=complex)
    valid = np.abs(reference) > _EPS
    scale[valid] = np.sqrt(np.asarray(wdr, dtype=float)[valid] / reference[valid])
    modes = residues * scale[np.newaxis, :]
    norms = np.linalg.norm(modes, axis=0)
    return np.divide(modes, norms[np.newaxis, :], out=np.zeros_like(modes), where=norms[np.newaxis, :] > _EPS)


def _rotation_modes_from_translations(
    modes: np.ndarray,
    labels: pd.DataFrame,
    nodes: pd.DataFrame,
    elements: pd.DataFrame,
) -> dict[int, np.ndarray]:
    translations_by_mode = []
    for mode_index in range(modes.shape[1]):
        translations_by_mode.append(displacement_shape_from_vector(labels, modes[:, mode_index], nodes))
    node_ids = nodes["ID"].astype(int).to_list()
    node_to_row = {node_id: idx for idx, node_id in enumerate(node_ids)}
    node_positions = nodes.set_index("ID")[["x", "y", "z"]].astype(float)
    neighbors = _neighbor_map(elements)
    rotations: dict[int, np.ndarray] = {}
    for node in node_ids:
        if node not in neighbors or node not in node_positions.index:
            continue
        rows = []
        for neighbor in sorted(neighbors[node]):
            if neighbor not in node_to_row or neighbor not in node_positions.index:
                continue
            r = (node_positions.loc[neighbor] - node_positions.loc[node]).to_numpy(dtype=float)
            rows.append(-_skew(r))
        if len(rows) < 1:
            continue
        design = np.vstack(rows)
        theta = np.zeros((3, modes.shape[1]), dtype=complex)
        for mode_index, shape in enumerate(translations_by_mode):
            rhs = []
            for neighbor in sorted(neighbors[node]):
                if neighbor not in node_to_row or neighbor not in node_positions.index:
                    continue
                rhs.append(shape[node_to_row[neighbor]] - shape[node_to_row[node]])
            if not rhs:
                continue
            theta[:, mode_index] = np.linalg.lstsq(design, np.concatenate(rhs), rcond=None)[0]
        rotations[node] = theta
    return rotations


def _assemble_reduced_modification_matrices(
    response_labels: pd.DataFrame,
    nodes: pd.DataFrame,
    elements: pd.DataFrame,
    modified_nodes: pd.DataFrame,
    modified_elements: pd.DataFrame,
) -> tuple[pd.DataFrame, np.ndarray, np.ndarray]:
    base_nodes = set(nodes["ID"].astype(int))
    modified_nodes = modified_nodes.copy()
    modified_nodes["ID"] = modified_nodes["ID"].astype(int)
    modified_elements = modified_elements.copy()
    modified_elements["node1"] = modified_elements["node1"].astype(int)
    modified_elements["node2"] = modified_elements["node2"].astype(int)
    added_nodes = sorted(set(modified_nodes["ID"].astype(int)) - base_nodes)
    element_nodes = set(modified_elements["node1"]).union(set(modified_elements["node2"]))
    added_rot_nodes = sorted((element_nodes - set(added_nodes)).intersection(base_nodes))

    extra_rows = []
    for node in added_rot_nodes:
        for dof in ROTATION_DOFS:
            if _label_index(response_labels, node, dof) is None:
                extra_rows.append({"Label": f"{node}R{dof - 3}", "Node": node, "DOF": dof})
    connected_labels = pd.concat([response_labels, pd.DataFrame(extra_rows)], ignore_index=True)
    connected_count = len(connected_labels)
    added_rows = []
    for node in added_nodes:
        for dof in (*TRANSLATION_DOFS, *ROTATION_DOFS):
            added_rows.append({"Label": f"{node}:{dof}", "Node": node, "DOF": dof})
    all_labels = pd.concat([connected_labels, pd.DataFrame(added_rows)], ignore_index=True)

    size = len(all_labels)
    dmass_diag = np.zeros(size)
    dstiffness = np.zeros((size, size))
    node_lookup = modified_nodes.set_index("ID")[["x", "y", "z"]].astype(float)
    for _, element in modified_elements.iterrows():
        n1 = int(element["node1"])
        n2 = int(element["node2"])
        if n1 not in node_lookup.index or n2 not in node_lookup.index:
            continue
        p1 = node_lookup.loc[n1].to_numpy(dtype=float)
        p2 = node_lookup.loc[n2].to_numpy(dtype=float)
        length = float(np.linalg.norm(p2 - p1))
        if length <= _EPS:
            continue
        stiffness = _beam_global_stiffness(element, p1, p2)
        dof_pairs = [(n1, 1), (n1, 2), (n1, 3), (n1, 4), (n1, 5), (n1, 6), (n2, 1), (n2, 2), (n2, 3), (n2, 4), (n2, 5), (n2, 6)]
        indices = [_label_index(all_labels, node, dof) for node, dof in dof_pairs]
        for local_i, global_i in enumerate(indices):
            if global_i is None:
                continue
            for local_j, global_j in enumerate(indices):
                if global_j is not None:
                    dstiffness[global_i, global_j] += stiffness[local_i, local_j]
        rho = float(element.get("rho", 0.0))
        area = float(element.get("A", 0.0))
        nodal_mass = rho * area * length / 2.0
        for node, dof in [(n1, 1), (n1, 2), (n1, 3), (n2, 1), (n2, 2), (n2, 3)]:
            index = _label_index(all_labels, node, dof)
            if index is not None:
                dmass_diag[index] += nodal_mass

    dmass = np.diag(dmass_diag)
    if connected_count == size:
        return connected_labels.reset_index(drop=True), dmass, dstiffness
    mcc = dmass[:connected_count, :connected_count]
    mcu = dmass[:connected_count, connected_count:]
    muc = dmass[connected_count:, :connected_count]
    muu = dmass[connected_count:, connected_count:]
    kcc = dstiffness[:connected_count, :connected_count]
    kcu = dstiffness[:connected_count, connected_count:]
    kuc = dstiffness[connected_count:, :connected_count]
    kuu = dstiffness[connected_count:, connected_count:]
    kuu_inv = np.linalg.pinv(kuu)
    reduced_mass = mcc - mcu @ kuu_inv @ kuc + (kcu @ kuu_inv) @ (muu @ kuu_inv @ kuc - muc)
    reduced_stiffness = kcc - kcu @ kuu_inv @ kuc
    return connected_labels.reset_index(drop=True), reduced_mass, reduced_stiffness


def _beam_global_stiffness(element: pd.Series, p1: np.ndarray, p2: np.ndarray) -> np.ndarray:
    length = float(np.linalg.norm(p2 - p1))
    local = _beam_local_stiffness(
        length,
        float(element.get("E", 0.0)),
        float(element.get("G", 0.0)),
        float(element.get("A", 0.0)),
        float(element.get("Ix", 0.0)),
        float(element.get("Iy", 0.0)),
        float(element.get("Iz", 0.0)),
    )
    rotation = _beam_rotation_matrix(p1, p2, float(element.get("Angle", 0.0)))
    transform = np.zeros((12, 12))
    for start in (0, 3, 6, 9):
        transform[start : start + 3, start : start + 3] = rotation
    return np.linalg.inv(transform) @ local @ transform


def _beam_rotation_matrix(p1: np.ndarray, p2: np.ndarray, angle: float) -> np.ndarray:
    delta = p2 - p1
    length = float(np.linalg.norm(delta))
    if length <= _EPS:
        return np.eye(3)
    l, m, n = delta / length
    norm_horz = float(np.sqrt(l * l + m * m))
    if norm_horz < 1.0e-10:
        trans = np.array([[0.0, 0.0, n], [n, 0.0, 0.0], [0.0, 1.0, 0.0]])
    else:
        trans = np.array(
            [
                [l, m, n],
                [-m / norm_horz, l / norm_horz, 0.0],
                [-l * n / norm_horz, -m * n / norm_horz, norm_horz],
            ]
        )
    c = np.cos(angle)
    s = np.sin(angle)
    section_rotation = np.array([[1.0, 0.0, 0.0], [0.0, c, s], [0.0, -s, c]])
    return section_rotation @ trans


def _beam_local_stiffness(length: float, young: float, shear: float, area: float, ix: float, iy: float, iz: float) -> np.ndarray:
    if length <= _EPS:
        return np.zeros((12, 12))
    ea_l = young * area / length
    gj_l = shear * ix / length
    eiy_l1 = young * iy / length
    eiz_l1 = young * iz / length
    eiy_l2 = eiy_l1 / length
    eiz_l2 = eiz_l1 / length
    eiy_l3 = eiy_l2 / length
    eiz_l3 = eiz_l2 / length
    return np.array(
        [
            [ea_l, 0, 0, 0, 0, 0, -ea_l, 0, 0, 0, 0, 0],
            [0, 12 * eiz_l3, 0, 0, 0, 6 * eiz_l2, 0, -12 * eiz_l3, 0, 0, 0, 6 * eiz_l2],
            [0, 0, 12 * eiy_l3, 0, -6 * eiy_l2, 0, 0, 0, -12 * eiy_l3, 0, -6 * eiy_l2, 0],
            [0, 0, 0, gj_l, 0, 0, 0, 0, 0, -gj_l, 0, 0],
            [0, 0, -6 * eiy_l2, 0, 4 * eiy_l1, 0, 0, 0, 6 * eiy_l2, 0, 2 * eiy_l1, 0],
            [0, 6 * eiz_l2, 0, 0, 0, 4 * eiz_l1, 0, -6 * eiz_l2, 0, 0, 0, 2 * eiz_l1],
            [-ea_l, 0, 0, 0, 0, 0, ea_l, 0, 0, 0, 0, 0],
            [0, -12 * eiz_l3, 0, 0, 0, -6 * eiz_l2, 0, 12 * eiz_l3, 0, 0, 0, -6 * eiz_l2],
            [0, 0, -12 * eiy_l3, 0, 6 * eiy_l2, 0, 0, 0, 12 * eiy_l3, 0, 6 * eiy_l2, 0],
            [0, 0, 0, -gj_l, 0, 0, 0, 0, 0, gj_l, 0, 0],
            [0, 0, -6 * eiy_l2, 0, 2 * eiy_l1, 0, 0, 0, 6 * eiy_l2, 0, 4 * eiy_l1, 0],
            [0, 6 * eiz_l2, 0, 0, 0, 2 * eiz_l1, 0, -6 * eiz_l2, 0, 0, 0, 4 * eiz_l1],
        ],
        dtype=float,
    )


def _expand_modes_to_connected_labels(
    modes: np.ndarray,
    rotations: dict[int, np.ndarray],
    response_labels: pd.DataFrame,
    connected_labels: pd.DataFrame,
) -> np.ndarray:
    expanded = np.zeros((len(connected_labels), modes.shape[1]), dtype=complex)
    response_lookup = {(int(row.Node), int(row.DOF)): idx for idx, row in response_labels.reset_index(drop=True).iterrows()}
    for i, row in connected_labels.iterrows():
        key = (int(row.Node), int(row.DOF))
        if key in response_lookup:
            expanded[i] = modes[response_lookup[key]]
        elif int(row.DOF) in ROTATION_DOFS and int(row.Node) in rotations:
            expanded[i] = rotations[int(row.Node)][int(row.DOF) - 4]
    return expanded


def _reconstruct_modal_frf(phi: np.ndarray, mass: np.ndarray, damping: np.ndarray, stiffness: np.ndarray, force: np.ndarray, frequency: np.ndarray) -> np.ndarray:
    omega = 2.0 * np.pi * np.asarray(frequency, dtype=float)
    phi_t_force = phi.conj().T @ force
    frf = np.zeros((phi.shape[0], len(omega)), dtype=complex)
    for i, w in enumerate(omega):
        dynamic = -w**2 * mass + 1j * w * damping + stiffness
        modal_response = np.linalg.pinv(dynamic) @ phi_t_force
        frf[:, i] = (phi @ modal_response).reshape(-1)
    return frf


def _matched_modal_frequencies(mass: np.ndarray, stiffness: np.ndarray, baseline_frequency: np.ndarray) -> np.ndarray:
    try:
        eigvals = linalg.eigvals(stiffness, mass)
    except Exception:
        return np.full_like(baseline_frequency, np.nan, dtype=float)
    eigvals = np.real_if_close(eigvals, tol=1000)
    eigvals = np.real(eigvals[np.isfinite(eigvals)])
    eigvals = eigvals[eigvals > 0.0]
    if eigvals.size == 0:
        return np.full_like(baseline_frequency, np.nan, dtype=float)
    candidates = np.sort(np.sqrt(eigvals) / (2.0 * np.pi))
    matched = np.full_like(baseline_frequency, np.nan, dtype=float)
    remaining = list(candidates)
    for i, base in enumerate(baseline_frequency):
        if not remaining:
            break
        j = int(np.argmin(np.abs(np.asarray(remaining) - base)))
        matched[i] = remaining.pop(j)
    return matched


def _differential_iteration_mimo(
    response: np.ndarray,
    w: np.ndarray,
    wdr: np.ndarray,
    sigma: np.ndarray,
    *,
    iterations: int,
    weight_power: float,
    estimate_inputs: bool = True,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Shared differential-iteration core.

    With ``estimate_inputs=True`` this is the MIMO/multi-reference method
    (Pr/Qr estimated alongside the poles). With ``estimate_inputs=False`` the
    input coefficients stay fixed at Pr=1, Qr=0, which reduces exactly to the
    SIMO formulation; the SIMO path reuses this core with a single input so
    the design matrix stays block-diagonal (kron) instead of one huge dense
    matrix per response set.
    """
    if iterations <= 1:
        iterations = 2
    output_count, point_count, input_count = response.shape
    mode_count = len(wdr)
    eps = np.finfo(float).eps

    # Row order: response DOF (outer) -> input (inner) -> [Re(nf); Im(nf)].
    h = np.transpose(response, (0, 2, 1))  # (output, input, frequency)
    target_stack = np.concatenate([np.real(h), np.imag(h)], axis=2)
    target = sparse.csr_matrix(target_stack.reshape((-1, 1)))
    magnitude = np.maximum(np.concatenate([np.abs(h), np.abs(h)], axis=2), eps)
    weight_matrix = sparse.diags((1.0 / magnitude**weight_power).reshape(-1))

    pr = np.ones((input_count, mode_count))
    qr = np.zeros((input_count, mode_count))
    stride = 2 * mode_count + 2 * input_count

    def solve_linear(wdr_c, sigma_c, pr_c, qr_c):
        block = sparse.csr_matrix(_linear_modal_block_mimo(wdr_c, sigma_c, w, pr_c, qr_c))
        linear = sparse.kron(sparse.eye(output_count), block, format="csr")
        params_c = sparse.linalg.spsolve(linear.T @ weight_matrix @ linear, linear.T @ weight_matrix @ target)
        model_c = linear @ sparse.csr_matrix(params_c.reshape((-1, 1)))
        objective_c = ((target - model_c).T @ weight_matrix @ (target - model_c)).toarray()[0, 0]
        return params_c, model_c, objective_c

    objective = np.zeros(iterations)
    params, model, objective[0] = solve_linear(wdr, sigma, pr, qr)

    for iteration in range(1, iterations):
        blocks = params.reshape((output_count, stride))
        ur = blocks[:, :mode_count]
        vr = blocks[:, mode_count : 2 * mode_count]
        nonlinear = _nonlinear_modal_matrix_mimo(ur, vr, wdr, sigma, w, pr, qr)
        if not estimate_inputs:
            nonlinear = nonlinear[:, : 2 * mode_count]
        gram = (nonlinear.T @ weight_matrix @ nonlinear).toarray()
        rhs = np.asarray((nonlinear.T @ weight_matrix @ (target - model)).todense()).reshape(-1)
        delta = np.linalg.lstsq(gram, rhs, rcond=None)[0]
        if estimate_inputs:
            base = np.concatenate([sigma, wdr, pr.reshape(-1), qr.reshape(-1)])
        else:
            base = np.concatenate([sigma, wdr])
        coeff = 1.0
        previous = objective[iteration - 1]
        while True:
            candidate = base + coeff * delta
            sigma_candidate = np.maximum(candidate[:mode_count], eps)
            wdr_candidate = np.maximum(candidate[mode_count : 2 * mode_count], eps)
            if estimate_inputs:
                pr_candidate = candidate[2 * mode_count : 2 * mode_count + input_count * mode_count].reshape(
                    (input_count, mode_count)
                )
                qr_candidate = candidate[2 * mode_count + input_count * mode_count :].reshape((input_count, mode_count))
            else:
                pr_candidate = pr
                qr_candidate = qr
            candidate_params, candidate_model, candidate_objective = solve_linear(
                wdr_candidate, sigma_candidate, pr_candidate, qr_candidate
            )
            coeff *= 0.5
            if candidate_objective < previous or coeff < 1e-6:
                break
        sigma = sigma_candidate
        wdr = wdr_candidate
        pr = pr_candidate
        qr = qr_candidate
        params = candidate_params
        model = candidate_model
        objective[iteration] = candidate_objective
        if coeff < 1e-6:
            objective = objective[: iteration + 1]
            break

    dense = model.toarray().reshape((output_count, input_count, 2 * point_count))
    reconstructed = np.transpose(dense[:, :, :point_count] + 1j * dense[:, :, point_count:], (0, 2, 1))
    blocks = params.reshape((output_count, stride))
    residues = (blocks[:, :mode_count] + 1j * blocks[:, mode_count : 2 * mode_count]) * 2j
    y = blocks[:, 2 * mode_count : 2 * mode_count + input_count]
    z = blocks[:, 2 * mode_count + input_count :]
    input_coefficients = pr + 1j * qr
    return residues, input_coefficients, y, z, wdr, sigma, reconstructed, objective


def _linear_modal_block_mimo(wdr, sigma, w, pr, qr):
    """Linear design block for one response DOF, stacking all inputs.

    Columns: [U_1..U_N, V_1..V_N, Y_1..Y_E, Z_1..Z_E]; rows per input j are
    [Re(nf); Im(nf)]. With Pr=1, Qr=0 this reduces to the SIMO formulation.
    """
    input_count, mode_count = pr.shape
    point_count = len(w)
    ar = sigma[np.newaxis, :] ** 2 + (w[:, np.newaxis] - wdr[np.newaxis, :]) ** 2
    br = sigma[np.newaxis, :] ** 2 + (w[:, np.newaxis] + wdr[np.newaxis, :]) ** 2
    t1 = sigma[np.newaxis, :] * (1.0 / ar + 1.0 / br)
    t2 = (w[:, np.newaxis] - wdr[np.newaxis, :]) / ar - (w[:, np.newaxis] + wdr[np.newaxis, :]) / br
    t3 = (w[:, np.newaxis] - wdr[np.newaxis, :]) / ar + (w[:, np.newaxis] + wdr[np.newaxis, :]) / br
    t4 = sigma[np.newaxis, :] * (1.0 / ar - 1.0 / br)
    re_y = np.divide(1.0, w**2, out=np.zeros_like(w), where=w != 0)

    block = np.zeros((input_count * 2 * point_count, 2 * mode_count + 2 * input_count))
    for j in range(input_count):
        p = pr[j][np.newaxis, :]
        q = qr[j][np.newaxis, :]
        row = j * 2 * point_count
        block[row : row + point_count, :mode_count] = p * t1 + q * t2
        block[row : row + point_count, mode_count : 2 * mode_count] = -q * t1 + p * t2
        block[row + point_count : row + 2 * point_count, :mode_count] = q * t4 - p * t3
        block[row + point_count : row + 2 * point_count, mode_count : 2 * mode_count] = p * t4 + q * t3
        block[row : row + point_count, 2 * mode_count + j] = re_y
        block[row : row + point_count, 2 * mode_count + input_count + j] = 1.0
    return block


def _nonlinear_modal_matrix_mimo(ur, vr, wdr, sigma, w, pr, qr):
    """Jacobian w.r.t. the nonlinear parameters [sigma, wdr, Pr, Qr].

    Analytic derivatives of the model
        Re G = X*sigma*(1/Ar + 1/Br) + Y*((w-wd)/Ar - (w+wd)/Br)
        Im G = Y*sigma*(1/Ar - 1/Br) - X*((w-wd)/Ar + (w+wd)/Br)
    with X = U*P - V*Q, Y = U*Q + V*P, Ar = sigma^2 + (w-wd)^2, Br = sigma^2 + (w+wd)^2.
    The derivative expressions are checked against synthetic 4-DOF /
    2-input benchmarks and finite-difference expectations. The Pr/Qr
    derivative block mirrors the linear block with U/V in place of P/Q.
    """
    output_count, mode_count = ur.shape
    input_count = pr.shape[0]
    point_count = len(w)
    ar = sigma[np.newaxis, :] ** 2 + (w[:, np.newaxis] - wdr[np.newaxis, :]) ** 2
    br = sigma[np.newaxis, :] ** 2 + (w[:, np.newaxis] + wdr[np.newaxis, :]) ** 2
    cr = -sigma[np.newaxis, :] ** 2 + (w[:, np.newaxis] - wdr[np.newaxis, :]) ** 2
    dr = -sigma[np.newaxis, :] ** 2 + (w[:, np.newaxis] + wdr[np.newaxis, :]) ** 2
    # pole derivatives
    g1 = cr / ar**2
    g2 = 2 * (w[:, np.newaxis] - wdr[np.newaxis, :]) * sigma[np.newaxis, :] / ar**2
    g3 = dr / br**2
    g4 = 2 * (w[:, np.newaxis] + wdr[np.newaxis, :]) * sigma[np.newaxis, :] / br**2
    # input-coefficient derivatives (same kernels as the linear block, with U/V in place of P/Q)
    t1 = sigma[np.newaxis, :] * (1.0 / ar + 1.0 / br)
    t2 = (w[:, np.newaxis] - wdr[np.newaxis, :]) / ar - (w[:, np.newaxis] + wdr[np.newaxis, :]) / br
    t3 = (w[:, np.newaxis] - wdr[np.newaxis, :]) / ar + (w[:, np.newaxis] + wdr[np.newaxis, :]) / br
    t4 = sigma[np.newaxis, :] * (1.0 / ar - 1.0 / br)

    columns = 2 * mode_count + 2 * input_count * mode_count
    matrix = np.zeros((output_count * input_count * 2 * point_count, columns))
    for i in range(output_count):
        u = ur[i][np.newaxis, :]
        v = vr[i][np.newaxis, :]
        for j in range(input_count):
            p = pr[j][np.newaxis, :]
            q = qr[j][np.newaxis, :]
            x = u * p - v * q
            y = u * q + v * p
            row = (i * input_count + j) * 2 * point_count
            re_rows = slice(row, row + point_count)
            im_rows = slice(row + point_count, row + 2 * point_count)
            matrix[re_rows, :mode_count] = x * (g1 + g3) + y * (g4 - g2)
            matrix[re_rows, mode_count : 2 * mode_count] = x * (g2 - g4) + y * (g1 + g3)
            matrix[im_rows, :mode_count] = y * (g1 - g3) + x * (g2 + g4)
            matrix[im_rows, mode_count : 2 * mode_count] = -x * (g1 - g3) + y * (g2 + g4)
            p_cols = slice(2 * mode_count + j * mode_count, 2 * mode_count + (j + 1) * mode_count)
            q_cols = slice(
                2 * mode_count + (input_count + j) * mode_count, 2 * mode_count + (input_count + j + 1) * mode_count
            )
            matrix[re_rows, p_cols] = u * t1 + v * t2
            matrix[re_rows, q_cols] = -v * t1 + u * t2
            matrix[im_rows, p_cols] = -u * t3 + v * t4
            matrix[im_rows, q_cols] = v * t3 + u * t4
    return sparse.csr_matrix(matrix)


def _read_text(source) -> str:
    if hasattr(source, "getvalue"):
        raw = source.getvalue()
        return raw.decode("utf-8-sig") if isinstance(raw, bytes) else str(raw)
    path = Path(source)
    return path.read_text(encoding="utf-8-sig")


def _source_name(source) -> str:
    if hasattr(source, "name"):
        return str(source.name)
    return Path(source).name


def _find_frequency_header(lines: list[str]) -> int | None:
    for index, line in enumerate(lines[:50]):
        if line.split(",")[0].strip() == "Frequency":
            return index
    return None


def _parse_frf_labels(meta_lines: list[str], columns: pd.Index) -> pd.DataFrame:
    response_count = (len(columns) - 1) // 2
    rows = []
    meta = [line.split(",") for line in meta_lines]
    by_name = {parts[0].strip().lower(): parts for parts in meta if parts}
    node_row = by_name.get("node", [])
    dof_row = by_name.get("coord", by_name.get("dof", []))
    direction_row = by_name.get("direction", [])

    for index in range(response_count):
        col = 2 * index + 1
        label = str(columns[col]).strip() or f"Response {index + 1}"
        node = _safe_int(_safe_get(node_row, col), default=index + 1)
        dof = _safe_int(_safe_get(dof_row, col), default=((index % 3) + 1))
        direction = _safe_float(_safe_get(direction_row, col), default=1.0)
        rows.append({"Label": label, "Node": node, "DOF": dof, "Direction": direction})
    return pd.DataFrame(rows)


def _safe_get(values: list[str], index: int) -> str:
    return values[index].strip() if index < len(values) else ""


def _safe_int(value: str, default: int) -> int:
    try:
        return int(float(value))
    except (TypeError, ValueError):
        return default


def _safe_float(value: str, default: float) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def _translation_lookup(frf: FrequencyResponse) -> dict[int, np.ndarray]:
    lookup: dict[int, dict[int, np.ndarray]] = {}
    for row_index, label in frf.labels.iterrows():
        node = int(label["Node"])
        dof = int(label["DOF"])
        if dof in TRANSLATION_DOFS:
            lookup.setdefault(node, {})[dof] = frf.response[row_index]

    complete = {}
    for node, dofs in lookup.items():
        if all(dof in dofs for dof in TRANSLATION_DOFS):
            complete[node] = np.stack([dofs[1], dofs[2], dofs[3]], axis=0)
    return complete


def _neighbor_map(elements: pd.DataFrame) -> dict[int, set[int]]:
    neighbors: dict[int, set[int]] = {}
    for _, row in elements.iterrows():
        a = int(row["node1"])
        b = int(row["node2"])
        neighbors.setdefault(a, set()).add(b)
        neighbors.setdefault(b, set()).add(a)
    return neighbors


def _skew(vector: np.ndarray) -> np.ndarray:
    x, y, z = vector
    return np.array([[0.0, -z, y], [z, 0.0, -x], [-y, x, 0.0]])

"""Structural modification smoke tests.

Run from the project root:
    python validation/test_structural_modification.py
"""
from pathlib import Path
import sys

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from modal_portfolio import (
    _beam_global_stiffness,
    fit_modal_parameters,
    load_elements,
    load_nodes,
    read_frequency_response_csv,
    select_frequency_band,
    simulate_structural_modification,
)


def main() -> None:
    root = PROJECT_ROOT
    element = pd.Series(
        {
            "E": 2.0e11,
            "G": 7.9e10,
            "A": 1.0e-3,
            "Ix": 1.0e-8,
            "Iy": 2.0e-8,
            "Iz": 3.0e-8,
            "Angle": 0.0,
        }
    )
    stiffness = _beam_global_stiffness(element, np.array([0.0, 0.0, 0.0]), np.array([1.0, 0.0, 0.0]))
    assert stiffness.shape == (12, 12)
    assert np.allclose(stiffness, stiffness.T, atol=1e-6)

    frf = read_frequency_response_csv(
        root / "data/sample/sample_FRF_synth_X.csv", measured_mode=1, input_name="synth X"
    )
    frf = select_frequency_band(frf, 5.0, 50.0)
    fit = fit_modal_parameters(frf, [8.0, 10.8, 11.07, 23.73], input_index=0, iterations=4)
    nodes = load_nodes(root / "data/sample/nodes_synth.csv")
    elements = load_elements(root / "data/sample/elements_synth.csv")
    modified_nodes = pd.read_csv(root / "data/modifications/modified_nodes_synth.csv")
    modified_elements = pd.read_csv(root / "data/modifications/modified_elements_synth.csv")
    result = simulate_structural_modification(
        fit,
        frf.labels,
        nodes,
        elements,
        modified_nodes,
        modified_elements,
        frf.frequency,
        reference_node=20,
        reference_dof=1,
    )
    assert len(result.modal_summary) == fit.mode_count
    assert result.baseline_frf.shape == result.modified_frf.shape
    assert result.baseline_frf.shape[0] == frf.output_count
    assert result.baseline_frf.shape[1] == frf.frequency.size
    assert result.reduced_mass.shape == result.reduced_stiffness.shape
    assert result.reduced_mass.shape[0] == len(result.connected_labels)
    assert np.isfinite(result.modal_summary["Baseline fn [Hz]"]).all()
    print("structural modification smoke tests passed")


if __name__ == "__main__":
    main()

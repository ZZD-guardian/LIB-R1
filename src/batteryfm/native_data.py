"""Cell-balanced sample weights for the numerical branch."""
import numpy as np


def cell_objective_weights(input_index, group_column="cell_uid") -> np.ndarray:
    """N/(C*n_group), input IDs only; never change source anchor identifiers."""
    if group_column not in ("cell_uid", "physical_cell_id"):
        raise ValueError("objective group column must be cell_uid or physical_cell_id")
    if group_column not in input_index.columns:
        raise ValueError(f"required objective group column is missing: {group_column}")
    cells = input_index[group_column]
    if len(cells) == 0 or cells.isna().any() or (cells.astype(str).str.strip().str.len() == 0).any():
        raise ValueError("nonempty input cell identifiers are required for objective weighting")
    if (group_column == "physical_cell_id"
            and (input_index.groupby("cell_uid")[group_column].nunique() != 1).any()):
        raise ValueError("each source cell_uid must map to exactly one physical cell")
    cells = cells.astype(str)
    counts = cells.value_counts()
    return (len(cells) / len(counts) / cells.map(counts).to_numpy(dtype=np.float64))

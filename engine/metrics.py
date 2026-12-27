"""Error metrics: state RMSE, coefficient error against truth, and forecast error."""
import numpy as np


def state_rmse(a, b):
    """Root-mean-square error across all states and samples."""
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    if a.shape != b.shape:
        raise ValueError("arrays must have identical shapes")
    return float(np.sqrt(np.mean((a - b) ** 2)))


def coefficient_error(run, true_coefficients):
    """Compare a fitted run with a dict {state: {term: coef}}.

    Returns (per-term relative error array for the true nonzero terms, support_match flag).
    """
    term_names = run["term_names"]
    state_names = run["state_names"]
    Xi = np.asarray(run["coefficients"], dtype=float)
    errors = []
    true_support = set()
    for s_idx, s in enumerate(state_names):
        for term, true_val in true_coefficients.get(s, {}).items():
            if term not in term_names:
                errors.append(np.inf)
                continue
            j = term_names.index(term)
            true_support.add((j, s_idx))
            errors.append(abs(Xi[j, s_idx] - true_val) / abs(true_val))
    found = set(zip(*np.nonzero(Xi)))
    found = {(int(j), int(k)) for j, k in found}
    support_match = found == true_support
    return np.array(errors, dtype=float), bool(support_match)


def forecast_error(truth, pred):
    """Absolute error per time sample and state (shape matches inputs)."""
    truth = np.asarray(truth, dtype=float)
    pred = np.asarray(pred, dtype=float)
    return np.abs(truth - pred)

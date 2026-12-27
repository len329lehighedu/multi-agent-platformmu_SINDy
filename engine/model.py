"""Engine: fits STLSQ models per split, validates by rollout, and simulates fitted runs."""
import itertools
import time

import numpy as np
from scipy.integrate import solve_ivp

from engine import systems
from engine.library import build_library
from engine.derivatives import estimate_derivatives
from engine.stlsq import stlsq
from engine.metrics import state_rmse
from engine.ensemble import fit_ensemble

SOLVER_RTOL = 1e-8
SOLVER_ATOL = 1e-10
DIVERGENCE_CUTOFF = 1e6
WALL_TIME_CAP = 5.0
MAX_RUN_HISTORY = 50
ENSEMBLE_MIN_ROWS = 10


class Engine:
    """Stateless scientific engine; per-session run storage lives in the caller."""

    def __init__(self):
        self._counter = itertools.count(1)

    def fit(self, data, config):
        """Fit a SINDy model to observed data.

        data: dict with keys 't' (m,), 'observed' (m, n), 'state_names' list, 'source' str,
        and optionally 'clean' (m, n) for built-ins. config: dict with noise_sd, seed,
        train_fraction, poly_degree, use_fourier, threshold, ridge_alpha, derivative_method,
        system, and optionally ensemble_mode ('off' or 'on'), ensemble_size, inclusion_cutoff.
        When ensemble_mode is off (or absent) the single-fit path is unchanged and no ensemble
        fields are added. Returns a RunResult dict.
        """
        t = np.asarray(data["t"], dtype=float)
        Y = np.asarray(data["observed"], dtype=float)
        state_names = list(data["state_names"])
        m = t.size
        if Y.shape[0] != m:
            raise ValueError("time and observation lengths differ")
        dt = float(np.median(np.diff(t)))
        frac = float(config["train_fraction"])
        n_train = int(round(frac * m))
        n_train = min(max(n_train, 10), m - 10)
        Y_tr, Y_va = Y[:n_train], Y[n_train:]
        t_va = t[n_train:]

        dX_tr, sl_tr = estimate_derivatives(Y_tr, dt, config["derivative_method"])
        X_tr = Y_tr[sl_tr]

        # Scaling and library come from the training segment only.
        Theta_tr, term_names = build_library(X_tr, config["poly_degree"], config["use_fourier"],
                                             names=state_names)
        Xi, active = stlsq(Theta_tr, dX_tr, float(config["threshold"]),
                           float(config["ridge_alpha"]))

        run_id = "run%03d" % next(self._counter)
        run = {
            "run_id": run_id,
            "system": config["system"],
            "noise_sd": float(config["noise_sd"]),
            "seed": int(config["seed"]),
            "train_fraction": frac,
            "poly_degree": int(config["poly_degree"]),
            "use_fourier": bool(config["use_fourier"]),
            "threshold": float(config["threshold"]),
            "ridge_alpha": float(config["ridge_alpha"]),
            "derivative_method": config["derivative_method"],
            "state_names": state_names,
            "term_names": term_names,
            "coefficients": Xi,
            "active": active,
            "dt": dt,
            "t_train_end": float(t[n_train - 1]),
            "t_val": t_va,
            "observed_val": Y_va,
            "source": data.get("source", "built-in"),
            "solver": "RK45 rtol %g atol %g, cutoff |x|>%g" % (SOLVER_RTOL, SOLVER_ATOL, DIVERGENCE_CUTOFF),
            "clean": data.get("clean"),
        }
        run["equations"] = self.equations_text(run)
        # Validation: roll out from the first validation observation.
        status, pred = self.simulate(run, Y_va[0], t_va)
        run["val_status"] = status
        run["val_pred"] = pred
        if status == "ok":
            run["val_rmse"] = state_rmse(pred, Y_va)
        else:
            run["val_rmse"] = float("nan")

        if str(config.get("ensemble_mode", "off")) == "on":
            run["ensemble_mode"] = "on"
            run["ensemble"] = self._fit_ensemble_on_train(
                Y_tr, dt, config, term_names, state_names)
            run["inclusion_cutoff"] = float(config.get("inclusion_cutoff", 0.6))
        return run

    def _fit_ensemble_on_train(self, Y_tr, dt, config, term_names, state_names):
        """Build per-segment derivative and library rows on training data, then bootstrap.

        The training split is treated as one segment (the single fit uses one contiguous
        block). Derivatives are computed once here, before any resampling.
        """
        dX, sl = estimate_derivatives(Y_tr, dt, config["derivative_method"])
        X = Y_tr[sl]
        Theta, _ = build_library(X, config["poly_degree"], config["use_fourier"], names=state_names)
        segments = [(Theta, dX)]
        return fit_ensemble(segments, term_names, float(config["threshold"]),
                            float(config["ridge_alpha"]), int(config.get("ensemble_size", 30)),
                            int(config["seed"]), ENSEMBLE_MIN_ROWS, block_fraction=0.05,
                            cutoff=float(config.get("inclusion_cutoff", 0.6)))

    def simulate(self, run, x0, t_grid):
        """Roll out the discovered model from x0 on t_grid.

        Returns (status, trajectory) where status is 'ok', 'diverged' or 'timeout'.
        Never raises; on failure the trajectory is None.
        """
        try:
            t_grid = np.asarray(t_grid, dtype=float)
            x0 = np.asarray(x0, dtype=float)
            Xi = run["coefficients"]
            term_names = run["term_names"]
            state_names = run["state_names"]
            n = len(state_names)
            if x0.shape != (n,):
                return "diverged", None
            rhs = _make_rhs(Xi, term_names, state_names)
            start = time.monotonic()
            diverged = {"flag": False}

            def event_div(t, x):
                return DIVERGENCE_CUTOFF - np.max(np.abs(x))
            event_div.terminal = True

            def guarded(t, x):
                if time.monotonic() - start > WALL_TIME_CAP:
                    raise TimeoutError()
                return rhs(t, x)

            try:
                sol = solve_ivp(guarded, (t_grid[0], t_grid[-1]), x0, t_eval=t_grid,
                                method="RK45", rtol=SOLVER_RTOL, atol=SOLVER_ATOL,
                                events=event_div)
            except TimeoutError:
                return "timeout", None
            if sol.t_events and len(sol.t_events[0]) > 0:
                diverged["flag"] = True
            if diverged["flag"] or not sol.success:
                if time.monotonic() - start > WALL_TIME_CAP:
                    return "timeout", None
                return "diverged", None
            traj = sol.y.T
            if traj.shape[0] != t_grid.size or not np.all(np.isfinite(traj)):
                return "diverged", None
            return "ok", traj
        except Exception:
            return "diverged", None

    def equations_text(self, run):
        """Return one formatted equation string per state."""
        Xi = run["coefficients"]
        names = run["term_names"]
        out = []
        for k, s in enumerate(run["state_names"]):
            parts = []
            for j in np.flatnonzero(Xi[:, k]):
                c = Xi[j, k]
                parts.append("%+.4g %s" % (c, names[j]))
            body = " ".join(parts) if parts else "0"
            out.append("d%s/dt = %s" % (s, body))
        return out


def _make_rhs(Xi, term_names, state_names):
    """Build a vectorized RHS f(t, x) from the coefficient matrix and term names."""
    exps = []
    fourier = []
    for name in term_names:
        if name.startswith("sin(") or name.startswith("cos("):
            fourier.append((name[:3], state_names.index(name[4:-1])))
            exps.append(None)
        else:
            e = [0] * len(state_names)
            if name != "1":
                for tok in name.split(" "):
                    if "^" in tok:
                        var, p = tok.split("^")
                        e[state_names.index(var)] += int(p)
                    else:
                        e[state_names.index(tok)] += 1
            exps.append(e)
            fourier.append(None)

    def rhs(t, x):
        feats = np.empty(len(term_names))
        for j, (e, f) in enumerate(zip(exps, fourier)):
            if e is None:
                kind, idx = f
                feats[j] = np.sin(x[idx]) if kind == "sin" else np.cos(x[idx])
            else:
                feats[j] = np.prod(x ** np.asarray(e))
        return feats @ Xi
    return rhs

"""Test tab: simulate a fitted run from a new initial condition and compare with truth or data."""
import numpy as np
from bokeh.layouts import column, row
from bokeh.models import Button, ColumnDataSource, Div, Select, Slider, TextInput
from bokeh.plotting import figure

from engine import systems
from engine.metrics import state_rmse
from tabs.controls_state import select_options, run_options, is_upload, disclaimer

CONTROL_WIDTH = 360
MAIN_HEIGHT = 380
DIAG_HEIGHT = 240
SIM_T_MAX = 40.0
COLOR_X1 = "#1f77b4"
COLOR_X2 = "#ff7f0e"

# Starting points away from each system's equilibria (Van der Pol's origin is an equilibrium).
DEFAULT_IC = {"van_der_pol": (2.0, 0.0), "pendulum": (2.0, 0.0), "lorenz": (-8.0, 7.0)}


def test_tab_layout(engine, storage):
    """Build the Test tab. Returns (layout, actions) with 'simulate' and 'refresh' no-argument functions."""
    run_select = Select(title="Fitted run", value="", options=[], width=CONTROL_WIDTH)
    ic1 = Slider(start=-3.0, end=3.0, value=2.0, step=0.05, title="Initial x1", width=CONTROL_WIDTH)
    ic2 = Slider(start=-3.0, end=3.0, value=0.0, step=0.05, title="Initial x2", width=CONTROL_WIDTH)
    sim_btn = Button(label="Simulate", button_type="primary", width=CONTROL_WIDTH)
    rmse_box = TextInput(title="RMSE", value="", disabled=True, width=CONTROL_WIDTH)
    msg = Div(text="Pick a fitted run, set the starting point, press Simulate.", width=700)

    traj_src = ColumnDataSource(data=dict(t=[], t1=[], p1=[], t2=[], p2=[]))
    traj = figure(title="Trajectories: truth or data against the run", height=MAIN_HEIGHT,
                  sizing_mode="stretch_width", x_axis_label="t", y_axis_label="state value")
    traj.line("t", "t1", source=traj_src, legend_label="x1 truth", color=COLOR_X1)
    traj.line("t", "p1", source=traj_src, legend_label="x1 run", color=COLOR_X1, line_dash="dashed")
    traj.line("t", "t2", source=traj_src, legend_label="x2 truth", color=COLOR_X2)
    traj.line("t", "p2", source=traj_src, legend_label="x2 run", color=COLOR_X2, line_dash="dashed")

    phase_src = ColumnDataSource(data=dict(x1t=[], x2t=[], x1p=[], x2p=[]))
    phase = figure(title="Phase plane", height=DIAG_HEIGHT, sizing_mode="stretch_width",
                   x_axis_label="x1", y_axis_label="x2")
    phase.line("x1t", "x2t", source=phase_src, legend_label="truth", color=COLOR_X1)
    phase.line("x1p", "x2p", source=phase_src, legend_label="run", color=COLOR_X2, line_dash="dashed")

    def update_options():
        """Refresh run choices from storage (called on tab activation and after fitting)."""
        opts = run_options(storage)
        run_select.options = opts if opts else [("", "no runs yet")]
        if run_select.value not in [v for v, _ in opts]:
            run_select.value = opts[0][0] if opts else ""

    def _set_default_ic(run):
        """Move the sliders to the default starting point for the run's system."""
        d1, d2 = DEFAULT_IC.get(run["system"], (2.0, 0.0))
        ic1.value = d1
        ic2.value = d2

    def simulate():
        """Simulate the selected run from the new initial condition and update all outputs."""
        run = storage["runs"].get(run_select.value)
        if run is None:
            msg.text = "<b>No fitted run selected.</b> Fit a model on the Train tab first."
            return
        x0 = np.array([ic1.value, ic2.value], dtype=float)[:len(run["state_names"])]
        t_grid = np.linspace(0.0, SIM_T_MAX, 4001)
        try:
            truth = systems.integrate_clean(run["system"], x0, t_grid) if (
                not is_upload(run) and run["system"] in systems.SYSTEMS) else None
        except Exception:
            truth = None
        if truth is None and is_upload(run):
            # Uploads have no true system: compare with observed data where it covers the grid.
            truth = None
        status, pred = engine.simulate(run, x0, t_grid)
        if status != "ok":
            rmse_box.value = "n/a"
            msg.text = "<b>Simulation %s.</b> The run did not stay finite from this start." % status
            traj_src.data = dict(t=[], t1=[], p1=[], t2=[], p2=[])
            phase_src.data = dict(x1t=[], x2t=[], x1p=[], x2p=[])
            return
        if truth is None:
            obs = run["observed_val"] if run["observed_val"] is not None else None
            if obs is None:
                rmse_box.value = "n/a"
                msg.text = "No reference trajectory is available for comparison."
                return
            t_ref = run["t_val"]
            n_cmp = min(len(t_ref), pred.shape[0])
            ref = obs[:n_cmp]
            pr = pred[:n_cmp]
            tt = t_ref[:n_cmp]
            rmse_box.value = "%.4g" % state_rmse(pr, ref)
            msg.text = disclaimer(run)
        else:
            tt = t_grid
            ref = truth
            pr = pred
            rmse_box.value = "%.4g" % state_rmse(pr, ref)
            msg.text = "Comparison is against the true system. Trajectories start from the new initial condition."
        cols = dict(t=tt, t1=ref[:, 0], p1=pr[:, 0])
        if ref.shape[1] > 1:
            cols.update(t2=ref[:, 1], p2=pr[:, 1])
        else:
            cols.update(t2=np.full(tt.size, np.nan), p2=np.full(tt.size, np.nan))
        traj_src.data = cols
        if ref.shape[1] > 1:
            phase_src.data = dict(x1t=ref[:, 0], x2t=ref[:, 1], x1p=pr[:, 0], x2p=pr[:, 1])
        else:
            phase_src.data = dict(x1t=ref[:, 0], x2t=ref[:, 0], x1p=pr[:, 0], x2p=pr[:, 0])

    def on_select_change(attr, old, new):
        run = storage["runs"].get(new)
        if run is not None:
            _set_default_ic(run)

    run_select.on_change("value", on_select_change)
    sim_btn.on_click(lambda: simulate())
    update_options()
    run = storage["runs"].get(run_select.value)
    if run is not None:
        _set_default_ic(run)

    controls = column(run_select, ic1, ic2, sim_btn, rmse_box, msg, width=CONTROL_WIDTH)
    layout = column(row(controls, traj, sizing_mode="stretch_width", align="center"),
                    row(phase, sizing_mode="stretch_width", align="center"),
                    sizing_mode="stretch_width", align="center")
    return layout, {"simulate": simulate, "refresh": update_options}

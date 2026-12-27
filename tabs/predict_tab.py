"""Predict tab: forecast from a user-set initial condition and horizon; show drift against truth."""
import numpy as np
from bokeh.layouts import column, row
from bokeh.models import Button, ColumnDataSource, Div, Select, Slider, TextInput
from bokeh.plotting import figure

from engine import systems
from engine.metrics import forecast_error
from tabs.controls_state import run_options, is_upload, disclaimer

CONTROL_WIDTH = 360
MAIN_HEIGHT = 420
DIAG_HEIGHT = 240
N_STEPS = 1000
COLOR_X1 = "#1f77b4"
COLOR_X2 = "#ff7f0e"


def _parse_ic(text, n_states):
    """Parse a comma-separated initial condition with n_states numbers."""
    parts = [p for p in str(text).replace(";", ",").split(",") if p.strip() != ""]
    if len(parts) < n_states:
        raise ValueError("enter %d comma-separated numbers for the initial condition" % n_states)
    return np.array([float(p) for p in parts[:n_states]], dtype=float)


def predict_tab_layout(engine, storage):
    """Build the Predict tab. Returns (layout, actions) with 'forecast' and 'refresh' no-argument functions."""
    run_select = Select(title="Fitted run", value="", options=[], width=CONTROL_WIDTH)
    ic_box = TextInput(title="Initial condition (comma-separated)", value="2.0, 0.0", width=CONTROL_WIDTH)
    horizon = Slider(start=1.0, end=40.0, value=10.0, step=0.5, title="Horizon (time units)",
                     width=CONTROL_WIDTH)
    forecast_btn = Button(label="Forecast", button_type="primary", width=CONTROL_WIDTH)
    msg = Div(text="Set the starting point and horizon, then press Forecast.", width=700)

    fc_src = ColumnDataSource(data=dict(t=[], t1=[], p1=[], t2=[], p2=[]))
    fc_plot = figure(title="Forecast: truth against discovered model", height=MAIN_HEIGHT,
                     sizing_mode="stretch_width", x_axis_label="t", y_axis_label="state value")
    fc_plot.line("t", "t1", source=fc_src, legend_label="x1 truth", color=COLOR_X1)
    fc_plot.line("t", "p1", source=fc_src, legend_label="x1 forecast", color=COLOR_X1, line_dash="dashed")
    fc_plot.line("t", "t2", source=fc_src, legend_label="x2 truth", color=COLOR_X2)
    fc_plot.line("t", "p2", source=fc_src, legend_label="x2 forecast", color=COLOR_X2, line_dash="dashed")

    err_src = ColumnDataSource(data=dict(t=[], err=[]))
    err_plot = figure(title="Absolute error (log scale)", height=DIAG_HEIGHT,
                      sizing_mode="stretch_width", x_axis_label="t", y_axis_label="absolute error",
                      y_axis_type="log")
    err_plot.line("t", "err", source=err_src, color="#d62728")

    def update_options():
        """Refresh run choices from storage (called on tab activation)."""
        opts = run_options(storage)
        run_select.options = opts if opts else [("", "no runs yet")]
        if run_select.value not in [v for v, _ in opts]:
            run_select.value = opts[0][0] if opts else ""

    def forecast():
        """Forecast with the selected run and compare with truth where available."""
        run = storage["runs"].get(run_select.value)
        if run is None:
            msg.text = "<b>No fitted run selected.</b> Fit a model on the Train tab first."
            return
        n = len(run["state_names"])
        try:
            x0 = _parse_ic(ic_box.value, n)
        except ValueError as exc:
            msg.text = "<b>Invalid initial condition:</b> " + str(exc)
            return
        T = float(horizon.value)
        t_grid = np.linspace(0.0, T, N_STEPS)
        status, pred = engine.simulate(run, x0, t_grid)
        if status != "ok":
            msg.text = "<b>Forecast %s.</b> The discovered model did not stay finite over this horizon." % status
            fc_src.data = dict(t=[], t1=[], p1=[], t2=[], p2=[])
            err_src.data = dict(t=[], err=[])
            return
        if is_upload(run) or run["system"] not in systems.SYSTEMS:
            msg.text = disclaimer(run) or "No true system is available for this run."
            fc_src.data = dict(t=t_grid, t1=np.full(N_STEPS, np.nan), p1=pred[:, 0],
                               t2=np.full(N_STEPS, np.nan), p2=pred[:, 1] if n > 1 else np.full(N_STEPS, np.nan))
            err_src.data = dict(t=[], err=[])
            return
        truth = systems.integrate_clean(run["system"], x0, t_grid)
        err = forecast_error(truth, pred)
        err_mean = np.maximum(err.mean(axis=1), 1e-12)
        fc_src.data = dict(t=t_grid, t1=truth[:, 0], p1=pred[:, 0],
                           t2=truth[:, 1] if n > 1 else np.full(N_STEPS, np.nan),
                           p2=pred[:, 1] if n > 1 else np.full(N_STEPS, np.nan))
        err_src.data = dict(t=t_grid, err=err_mean)
        msg.text = ("Forecast from the given start over %.1f time units. Look for the point where the "
                    "two curves separate: that is the drift point." % T)

    forecast_btn.on_click(lambda: forecast())
    update_options()

    controls = column(run_select, ic_box, horizon, forecast_btn, msg, width=CONTROL_WIDTH)
    layout = column(row(controls, fc_plot, sizing_mode="stretch_width", align="center"),
                    row(err_plot, sizing_mode="stretch_width", align="center"),
                    sizing_mode="stretch_width", align="center")
    return layout, {"forecast": forecast, "refresh": update_options}

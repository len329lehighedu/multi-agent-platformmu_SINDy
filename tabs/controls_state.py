"""Shared run-selection helpers used by the Test and Predict tabs."""

UPLOAD_NOTE = ("Uploaded data has no true system: comparison is against the observed data only, "
               "and forecasts beyond the data length cannot be compared.")


def run_options(storage):
    """Return (value, label) pairs for the run select, newest first."""
    opts = []
    for rid in reversed(storage["order"]):
        run = storage["runs"].get(rid)
        if run is None:
            continue
        label = "%s  %s  deg %d  thr %g" % (rid, run["system"], run["poly_degree"], run["threshold"])
        opts.append((rid, label))
    return opts


def select_options(storage):
    """Return the list of option values for a Bokeh Select."""
    return [v for v, _ in run_options(storage)]


def is_upload(run):
    """True when the run came from an uploaded CSV."""
    return run.get("source") == "upload"


def disclaimer(run):
    """Return the disclaimer text for a run, empty for built-in systems."""
    return UPLOAD_NOTE if is_upload(run) else ""

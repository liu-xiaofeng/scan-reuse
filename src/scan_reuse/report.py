"""1 report for the forecasts of any model."""

import csv
from dataclasses import dataclass

import numpy as np

from .bootstrap import resample, summary
from .experiments import agreement, as_probability, exchange, exchange_outcomes, log_uptake
from .scores import auroc, calibration_intercept, terms

STARTS = {
    "disjoint": "the frames of V2 that selection and forecast have not used",
    "static": "the static image of V2",
    "shared": "the frames of V2 that selected the regions and entered the forecast",
}


@dataclass
class Line:
    """1 score of a report."""

    label: str
    values: dict  # estimate for every outcome, empty for a part of a change
    change: tuple  # shared minus disjoint, as (estimate, lower, upper)
    digits: int


@dataclass
class Report:
    """Scores of the same forecasts in the same regions for every outcome."""

    participants: int
    eligible: int  # participants with a selected region
    regions: int
    k: int
    outcomes: tuple
    lines: list

    def __str__(self):
        head = "".join(f"{name:>10}" for name in (*self.outcomes, "change"))
        rows = [
            f"{self.participants:,} participants, {self.eligible:,} with a selected region, "
            f"{self.regions} regions, up to {self.k} per ranking",
            "",
            f"{'':<40}{head}   95% CI",
        ]
        for line in self.lines:
            cells = [text(line.values.get(name), line.digits) for name in self.outcomes]
            row = f"{line.label:<40}" + "".join(f"{cell:>10}" for cell in cells)
            rows.append(row + estimate_text(line.change, line.digits))
        rows += ["", "The outcome interval starts from"]
        rows += [f"  {name:<10}{STARTS[name]}" for name in self.outcomes]
        rows.append("Forecasts, selected regions, V1 and V3 are the same in every column.")
        rows.append("Change is shared minus disjoint, the effect of using the same frames again.")
        return "\n".join(rows)

    def to_csv(self, path):
        with open(path, "w", newline="") as file:
            table = csv.writer(file, lineterminator="\n")
            table.writerow(["score", *self.outcomes, "change", "lower", "upper"])
            for line in self.lines:
                values = [line.values.get(name, "") for name in self.outcomes]
                table.writerow([line.label.strip(), *values, *line.change])


def evaluate(
    v1,
    v2,
    v3,
    probability=None,
    change=None,
    static=None,
    direction=1,
    k=3,
    strata=None,
    draws=5000,
    seed=1,
):
    """Frame exchange for the forecasts of any model, summarized as a Report.

    v1, v2, v3   regional values, (N, R), (N, 2, R) and (N, R), with V2a and V2b on axis 1 of v2
    probability  (N, 2, R), probability of an event from the frames of each group
    change       (N, 2, R), forecast of the change from V2 to V3 from the frames of each group
    static       (N, R), static image of V2, for an outcome that starts from it
    direction    1 or -1, 1 number or (N,), see experiments.py
    strata       (N,), participants are resampled within strata, such as study and tracer

    Without a forecast the report holds the events and the agreement of the negated prior change, a
    reference that needs no model.
    """
    v1, v2, v3 = (np.asarray(x, float) for x in (v1, v2, v3))
    strata = np.zeros(len(v1), int) if strata is None else np.asarray(strata)
    selected, outcomes = exchange_outcomes(v1, v2, v3, direction, k, static)
    scores = exchange(v1, v2, v3, probability, direction, k, static)
    keep = scores["selected"] > 0
    if not keep.any():
        raise ValueError("no participant has a selected region")
    weights = resample(strata[keep], draws=draws, seed=seed)
    lines = []

    def add(label, replicates, digits):
        values = {name: float(x[0]) for name, x in replicates.items()}
        change = summary(replicates["shared"] - replicates["disjoint"])
        lines.append(Line(label, values, change, digits))

    def mean(key):
        return weights @ scores[key][keep] / keep.sum()

    events = {name: mean("event_" + name) for name in outcomes}
    add("Events in selected regions, %", {name: 100 * x for name, x in events.items()}, 1)
    if probability is not None:
        losses = {name: 1000 * mean("loss_" + name) for name in outcomes}
        everywhere = {name: 1000 * mean("loss_all_" + name) for name in outcomes}
        constant = {name: 1000 * x * (1 - x) for name, x in events.items()}
        rise = losses["shared"] - losses["disjoint"]
        parts = terms(mean("probability"), 1000 * (events["shared"] - events["disjoint"]), rise)
        add("Brier loss x 1,000, selected regions", losses, 1)
        lines.append(Line("  first term (events, mean probability)", {}, summary(parts[0]), 1))
        lines.append(Line("  second term (covariance)", {}, summary(parts[1]), 1))
        add("  constant at the event frequency", constant, 1)
        add("Brier loss x 1,000, all regions", everywhere, 1)
        p = as_probability(probability, selected.shape)
        for label, score in (("Calibration intercept", calibration_intercept), ("AUROC", auroc)):
            values = {n: _entries(score, p, y, selected, weights) for n, y in outcomes.items()}
            add(label + ", selected regions", values, 3)
    everyone = resample(strata, draws=draws, seed=seed) / len(v1)
    negated = log_uptake(v1)[:, None] - log_uptake(v2)
    for label, forecast in (("forecast", change), ("negated prior change", negated)):
        if forecast is not None:
            values = agreement(v2, v3, forecast, static)
            add("Rank agreement, " + label, {name: everyone @ x for name, x in values.items()}, 3)
    return Report(len(v1), int(keep.sum()), v1.shape[1], k, tuple(outcomes), lines)


def _entries(score, probability, event, selected, weights):
    """Score of all selected entries in every draw. Every participant has the same total weight."""
    participant = np.nonzero(selected)[0]
    number = np.bincount(participant, minlength=len(selected))
    row = np.cumsum(number > 0)[participant] - 1  # the weights have a column per eligible person
    entries, share = (probability[selected], event[selected]), 1 / number[participant]
    blocks = np.array_split(weights, len(weights) // 500 + 1)
    return np.concatenate([score(*entries, block[:, row] * share) for block in blocks])


def text(value, digits):
    """A number with fixed digits, empty if it is missing and n/a if it is not defined."""
    if value is None:
        return ""
    return f"{round(value, digits) + 0.0:.{digits}f}" if np.isfinite(value) else "n/a"


def estimate_text(result, digits):
    """An (estimate, lower, upper) as 1 column for the estimate and 1 for the interval."""
    estimate, lower, upper = (text(value, digits) for value in result)
    return f"{estimate:>10}   {lower} to {upper}"

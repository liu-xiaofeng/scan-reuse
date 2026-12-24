"""Tests whether a longitudinal forecast is scored on a scan that has been used before.

scan-reuse demo          the experiments for synthetic participants
scan-reuse score FILE    1 report for the forecasts in a table (columns in docs/data.md)
"""

import argparse

import numpy as np

from . import __version__, synthetic
from .bootstrap import interval
from .experiments import overlap, roles
from .measure import frame_groups, pair_means
from .report import estimate_text, evaluate
from .tables import read_table, write_table


def demo(arguments):
    """The experiments for synthetic participants and a forecast that is a fixed function of V2."""
    data, model = synthetic.cohort(), synthetic.event_probability
    v2, draws = frame_groups(data.frames), arguments.draws
    table = dict(v1=data.v1, v2=v2, v3=data.v3, probability=model(v2), static=data.static)
    print(evaluate(**table, draws=draws))

    print("\nRole experiment, rise in Brier loss x 1,000 if the outcome reuses frames of 1 role")
    pairs = model(pair_means(data.frames))
    for name, p in (("forecast", pairs), ("constant forecast", np.full(pairs.shape, 0.2))):
        result = roles(data.v1, data.frames, data.v3, p)
        for role in ("predictor", "selector"):
            rise = 1000 * (result["loss_" + role] - result["loss_disjoint"])
            _show(f"  {name}, reuse by the {role}", rise, draws)

    print("\nFrame overlap, events in selected regions, %, if selection and outcome use 2 frames")
    for number, events in enumerate(overlap(data.v1, data.frames, data.v3).T):
        _show(f"  {number} of 2 frames shared", 100 * events, draws)
    if arguments.table:
        write_table(arguments.table, **table)
        print(f"\nThe synthetic participants are in {arguments.table}")


def score(arguments):
    """1 report for the forecasts in a table."""
    data = read_table(arguments.file)
    report = evaluate(**data, k=arguments.k, draws=arguments.draws, seed=arguments.seed)
    print(report)
    if arguments.csv:
        report.to_csv(arguments.csv)


def main(argv=None):
    form = argparse.RawTextHelpFormatter
    parser = argparse.ArgumentParser("scan-reuse", description=__doc__, formatter_class=form)
    parser.add_argument("--version", action="version", version=__version__)
    commands = parser.add_subparsers(required=True, metavar="COMMAND")
    options = argparse.ArgumentParser(add_help=False)
    options.add_argument("--draws", type=int, default=5000, help="bootstrap draws, default 5000")

    command = commands.add_parser("demo", parents=[options], help="run on synthetic participants")
    command.add_argument("--table", metavar="FILE", help="also write the participants as a table")
    command.set_defaults(run=demo)

    command = commands.add_parser("score", parents=[options], help="score the forecasts in a table")
    command.add_argument("file", metavar="FILE", help="CSV, 1 row per participant and region")
    command.add_argument("--k", type=int, default=3, help="regions per ranking, default 3")
    command.add_argument("--seed", type=int, default=1, help="seed of the bootstrap, default 1")
    command.add_argument("--csv", metavar="FILE", help="also write the report as CSV")
    command.set_defaults(run=score)
    arguments = parser.parse_args(argv)
    try:
        arguments.run(arguments)
    except (OSError, ValueError) as error:
        parser.error(str(error))


def _show(label, values, draws):
    """1 line with the mean over the participants with a selected region and its 95% interval."""
    result = interval(values[np.isfinite(values)], draws=draws)
    print(f"{label:<44}{estimate_text(result, 1)}")


if __name__ == "__main__":
    main()

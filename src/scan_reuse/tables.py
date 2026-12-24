"""Input table of the command line, with 1 row per participant and region.

Required columns    participant, region, v1, v2a, v2b, v3
Optional columns    p_v2a, p_v2b            probability of an event from V1 and V2a or V2b
                    change_v2a, change_v2b  forecast of the change from V2 to V3
                    v2_static               static image of V2
                    direction               1 (default) or -1
                    stratum                 participants are resampled within strata
"""

import csv

import numpy as np

REQUIRED = ("participant", "region", "v1", "v2a", "v2b", "v3")
PAIRED = {"probability": ("p_v2a", "p_v2b"), "change": ("change_v2a", "change_v2b")}


def read_table(path):
    """Reads the table and returns the arguments of evaluate() as a dictionary."""
    with open(path, newline="") as file:
        rows = list(csv.DictReader(file))
    names = rows[0].keys() if rows else ()
    missing = [name for name in REQUIRED if name not in names]
    if missing:
        raise ValueError("missing columns: " + ", ".join(missing))
    participants, regions = _numbers(rows, "participant"), _numbers(rows, "region")
    place = [(participants[row["participant"]], regions[row["region"]]) for row in rows]
    if len(set(place)) != len(rows) or len(rows) != len(participants) * len(regions):
        raise ValueError("expected exactly 1 row for every participant and region")

    def column(name, kind=float):
        values = np.empty((len(participants), len(regions)), dtype=object)
        for (i, j), row in zip(place, rows):
            values[i, j] = row[name]
        return values.astype(kind)

    def per_participant(name, kind):
        values = column(name, kind)
        if not (values == values[:, :1]).all():
            raise ValueError(f"{name} must have 1 value per participant")
        return values[:, 0]

    data = {"v1": column("v1"), "v3": column("v3")}
    data["v2"] = np.stack([column("v2a"), column("v2b")], 1)
    for argument, pair in PAIRED.items():
        if len(set(pair) & set(names)) == 1:
            raise ValueError(f"{pair[0]} and {pair[1]} belong together")
        if set(pair) <= set(names):
            data[argument] = np.stack([column(name) for name in pair], 1)
    if "v2_static" in names:
        data["static"] = column("v2_static")
    if "direction" in names:
        data["direction"] = per_participant("direction", float)
    if "stratum" in names:
        data["strata"] = per_participant("stratum", str)
    return data


def write_table(
    path, v1, v2, v3, probability=None, change=None, static=None, direction=None, strata=None
):
    """Writes arrays as an input table. Participants and regions are numbered from 1."""
    columns = {"v1": v1, "v2a": v2[:, 0], "v2b": v2[:, 1], "v3": v3}
    for argument, values in (("probability", probability), ("change", change)):
        if values is not None:
            columns |= {name: values[:, group] for group, name in enumerate(PAIRED[argument])}
    if static is not None:
        columns["v2_static"] = static
    for name, values in (("direction", direction), ("stratum", strata)):
        if values is not None:
            columns[name] = np.repeat(np.asarray(values)[:, None], v1.shape[1], 1)
    with open(path, "w", newline="") as file:
        table = csv.writer(file, lineterminator="\n")
        table.writerow(["participant", "region", *columns])
        for i, j in np.ndindex(*v1.shape):
            table.writerow([i + 1, j + 1, *(values[i, j].item() for values in columns.values())])


def _numbers(rows, name):
    """Position of every participant or region in the order of its first row."""
    return {value: i for i, value in enumerate(dict.fromkeys(row[name] for row in rows))}

"""Adjacent against separate outcomes of successive visits: python examples/successive_visits.py

Static images of 4 visits are enough for this comparison. Regions are selected by the change from V1
to V2, and a ridge regression forecasts the change after V2. The outcome is the change from V2 to V3
(adjacent), which starts at a scan used before, or the change from V3 to V4 (separate).

In the synthetic data every region changes at its own constant rate. The model has learned to
forecast a change opposite to the last change. This agrees with the adjacent outcome, because random
error in V2 enters both changes with opposite signs, and it is wrong for the separate outcome.
"""

import numpy as np

import scan_reuse as sr
from scan_reuse.models import ChangeModel, annualized_change
from scan_reuse.synthetic import cohort


def inputs(people):
    """V1, V2 with an axis for its 1 measurement, the intervals in years and the tracer."""
    number = len(people.v1)
    return people.v1, people.static[:, None], np.full((number, 2), 2.0), np.full(number, "tau")


train, test = cohort(800, seed=1), cohort(400, seed=2)
v1, v2, years, tracer = inputs(train)
change = annualized_change(v2, train.v3, years[:, 1])
model = ChangeModel("ridge").fit(v1, v2, change, years, tracer)

v1, v2, years, tracer = inputs(test)
forecast = model.predict(v1, v2, years, tracer)[:, 0]
result = sr.visits(test.v1, test.static, test.v3, test.v4, forecast)

for label, key in (("Event frequency", "event_"), ("Rank agreement", "agreement_")):
    for outcome in ("adjacent", "separate"):
        values = result[key + outcome]
        estimate, lower, upper = sr.interval(values[np.isfinite(values)])
        print(f"{label + ', ' + outcome:<28}{estimate:>6.3f}   {lower:.3f} to {upper:.3f}")

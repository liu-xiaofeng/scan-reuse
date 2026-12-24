"""Frame exchange for 2 fitted models: python examples/frame_exchange.py

The models are fitted to 800 synthetic people and scored in 400 others. The logistic regression of
events is trained on disjoint outcomes, and the ridge regression of change is trained on shared
outcomes, as is common. The ridge forecasts agree with the shared but not with the disjoint change,
because the model has learned the return of high and low readings to their usual values.
"""

import numpy as np

import scan_reuse as sr
from scan_reuse.models import ChangeModel, EventModel, FrameGroups, annualized_change
from scan_reuse.synthetic import cohort


def measurements(people):
    """The inputs of both models. Everyone has the same tracer, and visits are 2 years apart."""
    number, regions = people.v1.shape
    tracer, years = np.full(number, "tau"), np.full((number, 2), 2.0)
    groups = FrameGroups.from_frames(people.frames, np.ones((number, regions)), tracer, tracer)
    return sr.frame_groups(people.frames), groups, years, tracer


train, test = cohort(800, seed=1), cohort(400, seed=2)
v2, groups, years, tracer = measurements(train)
_, outcomes = sr.exchange_outcomes(train.v1, v2, train.v3)
change = annualized_change(v2, train.v3, years[:, 1])
events = EventModel().fit(groups, outcomes["disjoint"])
changes = ChangeModel("ridge").fit(train.v1, v2, change, years, tracer)

v2, groups, years, tracer = measurements(test)
report = sr.evaluate(
    test.v1,
    v2,
    test.v3,
    probability=events.predict(groups),
    change=changes.predict(test.v1, v2, years, tracer),
    static=test.static,
)
print(report)

# Method

## 3 roles of a scan

A participant has the successive visits V1, V2 and V3, and a model forecasts the change after V2. The scan at V2 can have 3 roles.

1. As predictor it is an input of the model.
2. As selector it decides which regions are scored, for example those that have changed most since V1.
3. As start of the outcome it is the measurement from which the change to V3 is taken.

A measurement with several roles carries its random error into all of them. If a region reads high by chance at V2, it looks like a region of rapid increase, and its later decrease is partly a return to its usual value.

## Events

Regions are ranked by the change from V1 to V2, and up to k regions with the largest changes are selected (k = 3 by default). An event is an apparent reversal, which means that a selected region is also among the k largest changes in the opposite direction after V2. With `direction=1` the selection takes increases and an event is a decrease, as for tau and amyloid PET. With `direction=-1` the signs are reversed, as for FDG PET, whose uptake falls with disease.

## Frame exchange

`evaluate` and `exchange` divide the frames of V2 into 2 alternating groups, V2a and V2b. A forecast receives V1 and 1 group, and the same group selects the regions. The change to V3 is then measured in 3 ways.

| Outcome | Start of the interval |
|---|---|
| disjoint | the other group, which neither forecast nor selection has used |
| shared | the group that forecast and selection have used |
| static | the static image of V2, which contains both groups |

Each group takes its turn as input, and all values are means over both assignments and then over participants. Forecasts, selected regions, V1 and V3 do not depend on the outcome. A difference between shared and disjoint can therefore come only from using the same measurement again. Both groups share the position, the registration and the physiological state of the examination, so the exchange captures random variation between frames. The comparison across examinations below also contains the variation between visits.

3 further functions take the comparison apart.

- `roles` uses 4 single frames of V2. 2 frames are the model input, 1 selects the regions and 1 remains. The outcome starts from the remaining frame, from the input frames (reuse by the predictor) or from the selecting frame (reuse by the selector).
- `overlap` selects regions and starts the outcome with 2 frames each, of which 0, 1 or 2 are the same.
- `agreement` needs no selection. It gives the rank correlation across all regions between a forecast of change and the measured change.

## Comparison across examinations

`visits` needs only the static images of 4 successive visits. Regions are selected by the change from V1 to V2. The adjacent outcome is the change from V2 to V3, which starts at a scan that has been used before, and the separate outcome is the change from V3 to V4. This comparison also changes the time between forecast and outcome, which the frame exchange keeps fixed.

## Why the loss changes

Let $p$ be the forecast probability of an event, with mean $\bar{p}$, and let $y_S$ and $y_D$ be 1 if the event occurs in the shared and in the disjoint outcome, and 0 otherwise. The change in Brier loss has 2 terms.

$$\Delta L = (1 - 2\bar{p})\,\mathrm{E}[y_S - y_D] - 2\,\mathrm{Cov}(p,\; y_S - y_D)$$

The first term is the change for a constant forecast. Reuse by the selector adds events, which makes this term positive for every forecast with a mean probability below 0.5. The second term rewards a forecast whose probabilities follow the change in labels. Reuse by the predictor leaves the event frequency unchanged and acts through this term alone. It lowers the loss of a forecast that expects high readings to fall.

## Reading the report

| Row | Meaning |
|---|---|
| Events in selected regions | event frequency in the regions that the selection has chosen |
| Brier loss, selected regions | mean squared difference between probability and event, x 1,000 |
| first term, second term | the 2 parts of the change in this loss, from the equation above |
| constant at the event frequency | loss of the best constant forecast for each outcome |
| Brier loss, all regions | the same loss without a selection |
| Calibration intercept | constant to add to the log odds so that mean probability and event frequency agree, positive if the probabilities are too low |
| AUROC | ability to rank selected regions with an event above those without |
| Rank agreement | rank correlation across regions between forecast and measured change |

The negated prior change is a reference that involves no model. It forecasts that every region returns to its value at V1, so its agreement shows what a score can reach without any model. The intervals come from a bootstrap of participants, within strata if they are given. A score that is not defined, such as the AUROC without any event, appears as n/a.

## In a study

1. Write down which measurement supplies the model input, which selects the regions or participants and which starts the outcome.
2. State the rule of eligibility and the timing of the outcome relative to the input.
3. Report the score next to that of an outcome that shares no measurement with forecast and selection. This is a separate interval where 4 or more examinations exist, and disjoint frames otherwise.

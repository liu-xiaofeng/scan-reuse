# scan-reuse

**Does the score of a longitudinal forecast rest on a scan that has been used before?**

In follow-up studies 1 scan can have 3 roles. It enters the model, it decides which regions are scored, and it starts the interval in which change is measured. A reading that is high by chance then reaches the forecast, the selection and the outcome, and the score changes although the forecast is the same. Holding out participants or whole studies does not prevent this, because the dependence lies inside each test participant.

`scan-reuse` measures this effect without a new scan and without refitting the model. It divides the frames of 1 examination, V2, into 2 alternating groups, V2a and V2b. The model receives V2a, and V2a also selects the regions. The change to V3 is then measured once from V2a (shared) and once from V2b (disjoint). Forecast, regions and interval stay the same, so the difference between the 2 scores is the effect of reuse.

![Frame exchange. V1 and V2a supply the forecast and the regions, and the outcome starts from V2a (shared) or V2b (disjoint).](docs/schematic.svg)

The package works with the forecasts of any model and needs only NumPy.

## Install

```bash
git clone https://github.com/liu-xiaofeng/scan-reuse.git
cd scan-reuse
pip install .
scan-reuse demo
```

The last command runs all experiments for synthetic participants and takes a few seconds.

## Quick start

```python
from scan_reuse import evaluate, frame_groups
from scan_reuse.synthetic import cohort, event_probability

people = cohort()  # 400 synthetic participants, 16 regions, 4 frames at V2
v2 = frame_groups(people.frames)  # regional values from V2a and V2b
probability = event_probability(v2)  # your model, applied to each frame group

print(evaluate(people.v1, v2, people.v3, probability, static=people.static))
```

```text
400 participants, 400 with a selected region, 16 regions, up to 3 per ranking

                                          disjoint    static    shared    change   95% CI
Events in selected regions, %                 19.6      23.6      27.6       8.0   6.9 to 9.2
Brier loss x 1,000, selected regions         165.4     186.5     209.7      44.2   37.3 to 51.2
  first term (events, mean probability)                                     47.8   41.1 to 54.7
  second term (covariance)                                                  -3.6   -5.8 to -1.4
  constant at the event frequency            157.5     180.2     199.9      42.5   35.9 to 49.3
Brier loss x 1,000, all regions              159.3     157.3     155.6      -3.7   -4.0 to -3.5
Calibration intercept, selected regions     -0.047     0.204     0.431     0.477   0.406 to 0.553
AUROC, selected regions                      0.509     0.533     0.534     0.024   0.005 to 0.042
Rank agreement, negated prior change         0.009     0.109     0.193     0.184   0.175 to 0.193

The outcome interval starts from
  disjoint  the frames of V2 that selection and forecast have not used
  static    the static image of V2
  shared    the frames of V2 that selected the regions and entered the forecast
Forecasts, selected regions, V1 and V3 are the same in every column.
Change is shared minus disjoint, the effect of using the same frames again.
```

An event is an apparent reversal, a region that was selected for its increase from V1 to V2 and is among the largest decreases from V2 to V3. In this example, an outcome that starts from the same frames again adds 8.0 percentage points of events and raises the loss by 44.2 units. The loss of a constant forecast with the same mean probability would rise by 47.8 units, so most of the rise says little about the model. The [method page](docs/method.md) explains every row.

## Your own forecasts

Apply your model to V1 with V2a, and again to V1 with V2b. Write 1 row per participant and region.

```text
participant,region,v1,v2a,v2b,v3,p_v2a,p_v2b
```

Then `scan-reuse score FILE` prints the report. A forecast of the amount of change can take the place of a probability. The [data page](docs/data.md) lists all columns, the same input as arrays and the way from images to regional values.

| Function | Question |
|---|---|
| `evaluate` | How do the scores of a forecast change if the outcome reuses its frames? |
| `roles` | Does the change come from the model input or from the selection of regions? |
| `overlap` | Do events become more frequent with every shared frame? |
| `agreement` | Does a forecast of change agree better with the frames it has seen? |
| `visits` | How does a forecast agree with the adjacent and with the separate interval? |

`visits` needs only the static images of 4 visits. The regional models of the article are in `scan_reuse.models`, namely ridge regression and gradient boosting for the change after V2 and logistic regression for the probability of an event. Gradient boosting needs scikit-learn, which `pip install ".[boosting]"` adds.

## Repository

```text
src/scan_reuse/   the package
examples/         2 short scripts that fit the regional models and test them
tests/            unit tests, run with python -m unittest discover -s tests
docs/             the method, the input and the data
data/             source data of the figures and tables of the article
```

This first version contains the method and the regional models. The code of the deep networks and of the clinical analyses accompanies the article.

## Data

The repository holds no data of participants. The values behind the figures and tables of the article are in [data/Source_Data.xlsx](data/Source_Data.xlsx), and the [data page](docs/data.md) shows where to apply for access to the studies.

## Citation

Li S, Yu X, Zhang I, Zhong Y, Zhang F, Huang Y, El Fakhri G, Liu X. Scan reuse changes the evaluation of machine learning forecasts in longitudinal brain PET. Manuscript, 2026.

## License

[MIT](LICENSE)

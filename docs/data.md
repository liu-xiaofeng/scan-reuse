# Input and data

## Table for the command line

`scan-reuse score FILE` reads a CSV file with 1 row per participant and region. Every participant needs the same regions. `scan-reuse demo --table example.csv` writes an example.

| Column | Content | Required |
|---|---|---|
| participant, region | any names | yes |
| v1, v3 | regional uptake at V1 and V3 | yes |
| v2a, v2b | regional uptake at V2 from each group of frames | yes |
| p_v2a, p_v2b | probability of an event, forecast from V1 and V2a or from V1 and V2b | for losses |
| change_v2a, change_v2b | forecast of the change from V2 to V3, on any scale | for rank agreement |
| v2_static | regional uptake in the static image of V2 | no |
| direction | 1 to select increases or -1 to select decreases, default 1 | no |
| stratum | participants are resampled within strata, such as study and tracer | no |

## Arrays for Python

`evaluate` takes the same input as arrays. N is the number of participants and R the number of regions.

| Argument | Shape |
|---|---|
| v1, v3, static | (N, R) |
| v2, probability, change | (N, 2, R), with V2a and V2b on the middle axis |
| direction, strata | (N,) |

## From images to regional values

The static image, the frames and the segmentation must lie on the same grid. The frames are those from which the static image is formed, in the order of acquisition. `pip install ".[images]"` adds nibabel for reading NIfTI files.

```python
import nibabel as nib
from scan_reuse import CORTEX, REFERENCE, frame_groups, regional_values, static_difference

static, frames, labels = (
    nib.load(name).get_fdata() for name in ("static.nii.gz", "frames.nii.gz", "labels.nii.gz")
)
frames = [frames[..., number] for number in range(frames.shape[3])]
v2_static, values = regional_values(static, frames, labels, CORTEX, REFERENCE["tau"])
print(static_difference(v2_static, values))  # at most 0.02 in the article
v2a, v2b = frame_groups(values)
```

`CORTEX` and `REFERENCE` hold the labels of the article for segmentations by FastSurfer or FreeSurfer. Every image is divided by its own mean over the reference voxels. For FDG, `hottest_half=True` keeps the half of these voxels with the highest uptake in the static image.

An existing model can be tested without refitting. Average the images of a frame group, apply the model to V1 and V2a, and apply it again to V1 and V2b.

## Study data

The article used PET and MRI data from 7 studies. Their agreements do not allow us to pass on data of participants, so this repository contains none. Researchers can apply to the studies.

| Study | Access |
|---|---|
| ADNI and ADNI-DoD | [ADNI data](https://adni.loni.usc.edu/data-samples/adni-data/) and [LONI Image and Data Archive](https://ida.loni.usc.edu) |
| U.S. POINTER | [study listing](https://www.gaaindata.org/partner/US-POINTER) and [LONI Image and Data Archive](https://ida.loni.usc.edu) |
| MCSA | [Mayo Clinic Study of Aging](https://www.mayo.edu/research/centers-programs/alzheimers-disease-research-center/research-activities/mayo-clinic-study-aging/for-researchers/data-sharing-resources) |
| SCAN | [National Alzheimer's Coordinating Center](https://www.naccdata.org/data-front-door) |
| A4/LEARN | [data use agreement](https://www.a4studydata.org/dua) |
| HABS-HD | [Institute for Translational Research](https://apps.unthsc.edu/itr/) |

## Source data

[`data/Source_Data.xlsx`](../data/Source_Data.xlsx) holds the values behind the figures and tables of the article, as aggregates over participants. The first 2 sheets describe the workbook and list all others.

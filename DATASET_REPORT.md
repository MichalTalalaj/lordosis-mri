# MRI dataset report

Inspected 17 December 2026. All 8,806 original files were inventoried; all 8,133 DICOM images were decoded and all 672 NIfTI arrays were read. No training, pipeline or project setup was performed. Subject aliases P001–P173 denote lexicographic subject-folder order; original names and identifiers are omitted.

## Structure and provenance

The single top-level dataset folder contains 173 subject folders and one CSV conversion index. The first three directory levels are summarised below; view-folder contents are shown in parentheses.

```text
./
└── <dataset-root>/
    ├── *.csv                         one conversion index
    └── <subject P001–P173>/           173 folders
        ├── AXIAL/                    images/, images_nii/, labels/
        └── SAGITTAL/                 images/, images_nii/, labels/ where available
```

| Original files | Count | Identification |
|---|---:|---|
| DICOM with .dcm extension | 451 | DICOM preamble; readable pixels |
| Extensionless DICOM | 7,682 | DICOM preamble; readable pixels |
| NIfTI .nii.gz images | 342 | 173 axial + 169 sagittal |
| NIfTI .nii.gz masks | 330 | 169 axial + 161 sagittal |
| CSV | 1 | 346 subject/view rows |
| MHA, PNG, JSON, other formats | 0 | Entire inventory checked |

Total: 8,806 files, 1,530 directories, 3,068,375,911 bytes. No README or licence file is included. This looks like a locally converted DICOM collection, with a conversion quality index. Public-dataset identity is unverified. It does not match the published SPIDER release description (447 sagittal series from 218 patients); provenance and permission to use this copy remain undocumented. [SPIDER release](https://zenodo.org/records/10159290).

## Units and counts

A subject folder holds up to two views. Each populated view has one DICOM series, one NIfTI image volume and optionally one NIfTI mask. NIfTI files are conversions of the DICOM slices, not additional acquisitions.

| Unit | Axial | Sagittal | Total |
|---|---:|---:|---:|
| DICOM series / NIfTI image volumes | 173 | 169 | 342 |
| DICOM slice files | 5,502 | 2,631 | 8,133 |
| Paired segmentation volumes | 169 | 161 | 330 |
| Images without masks | 4 | 8 | 12 |
| Subject/view slots without images | 0 | 4 | 4 |

There are 173 subject-folder records and 173 distinct DICOM study UIDs, but the number of unique people is **not established**. There are 165 distinct DICOM patient-identifier values, including shared values across groups of nine and two folders. One folder contains two patient identities and two study UIDs; one study UID is shared between folders. Identifier counts must not be interpreted as verified patient counts.

159 folders have both masks, 10 only an axial mask, two only a sagittal mask, and two neither mask.

## Image characteristics

All DICOM instances have modality MR. Series-description/protocol/sequence text identifies 164 axial and 160 sagittal series as T2; nine axial and nine sagittal series lack an explicit T1/T2 designation. No explicit T1 series was detected. Echo-time ranges are 81.256–117.856 ms axial and 99.352–120 ms sagittal, consistent with predominantly T2 acquisitions; this does not independently establish the unclassified series' weighting.

Orientation was calculated from the cross-product of DICOM ImageOrientationPatient vectors: all 5,502 axial instances have a predominantly superior/inferior normal, and all 2,631 sagittal instances a predominantly left/right normal. These are dominant-plane classifications and permit obliquity. NIfTI affine axis codes are LPS for every axial volume and PIR for every sagittal volume, including masks. The third array axis is the slice axis in both groups. All image qform/sform codes are 1 and agree within 0.001.

Distributions below are **minimum / Q1 / median / Q3 / maximum**, across image volumes. Dimensions follow stored array order, not a resampled anatomical grid.

| Quantity | Axial, n=173 | Sagittal, n=169 |
|---|---|---|
| First and second dimensions, each (pixels) | 256 / 336 / 336 / 336 / 512 | 320 / 336 / 336 / 336 / 512 |
| Slices per volume | 20 / 30 / 30 / 34 / 46 | 13 / 15 / 15 / 16 / 20 |
| First and second voxel spacing, each (mm) | 0.332 / 0.59524 / 0.59524 / 0.59524 / 0.8594 | 0.4688 / 0.8 / 0.8 / 0.8 / 0.93023 |
| NIfTI slice-axis spacing (mm) | 5 / 7.01259 / 7.57517 / 8.08477 / 11.80397 | 4.4 / 4.4 / 4.4 / 4.4 / 5.00001 |
| Image storage dtype | uint16: 163; int16: 10 | uint16: 160; int16: 9 |

DICOM pixels are also 16-bit integers: axial unsigned 5,193 / signed 309 instances; sagittal unsigned 2,489 / signed 142. Some signed DICOM data are big-endian. Every mask is uint8.

Intensity distributions are calculated **within each volume first**, then summarised across volumes. They include background and are stored-array values, not calibrated tissue measurements. DICOM pixel stacks and NIfTI images gave the same distributions.

| Per-volume statistic | Axial: min / Q1 / median / Q3 / max | Sagittal: min / Q1 / median / Q3 / max |
|---|---|---|
| Minimum intensity | 0 / 0 / 0 / 0 / 0 | 0 / 0 / 0 / 0 / 0 |
| p1 intensity | 0 / 0 / 0 / 2 / 51 | 0 / 0 / 0 / 0 / 7 |
| p99 intensity | 275 / 352 / 897 / 984 / 3110 | 296 / 428 / 1364 / 1584 / 1970 |
| Maximum intensity | 412 / 534 / 1346 / 1508 / 5396 | 664 / 891 / 2952 / 3333 / 4684 |

No nonfinite NIfTI values were found.

## Labels and index

No Cobb/lordosis angle, endplate-point or landmark annotation file is present. The only image annotations are 330 dense, per-volume segmentation masks under each subject/view's labels/ folder. All contain exactly label values **0, 1, 2, 3**. Each foreground class occurs in every mask; no mask is empty. Value 0 is the apparent background. There is no included class legend, vertebral numbering table, NIfTI extension or descriptive NIfTI header text establishing the anatomy represented by 1–3.

**L1 and S1 coverage cannot be verified from these labels.** Three foreground values do not supply separate identifiers for the individual lumbar vertebrae and sacrum. Anatomical interpretation, field-of-view coverage and endplate visibility still require review; an L1–S1 Cobb angle cannot currently be treated as an available or validated computable label.

Each labelled view folder has exactly one image and one mask. Their filenames differ: join through subject + view, not exact basename. All 330 pairs match shape and affine within 0.0001; no orphan mask exists. Mask dimensions/spacings follow the image distributions above, with the smaller labelled-subset denominators.

The CSV has one row per subject/view, including four absent sagittal slots. It records patient linkage, view, n_images, dicom_source, geometry, slice_pos_residual_mm, mask_source, other_masks, labels, status and note. Linkage fields were used internally only.

| Index field or status | Counts / missingness |
|---|---|
| patient, view, n_images, status | No missing cells |
| dicom_source, geometry, slice_pos_residual_mm | Four missing each |
| mask_source | 15 missing |
| other_masks | 110 missing |
| labels | 16 missing; 330 entries list 0 1 2 3 |
| note | 163 missing |
| Status OK | 330 |
| Images only, no mask | 11 |
| Images only, rejected mask | 1 |
| Skipped, no sagittal images | 4 |

n_images spans 0–46, median 20, including skipped rows; it sums to 8,133. This is a conversion index, not an angle or clinical-target table. mask_source and other_masks are provenance references, not additional local annotation files; their completeness does not equal usable-mask coverage.

## Available metadata

Counts are by subject folder; these are not verified unique-person totals. Identifying values and free text are omitted.

| Field | Availability / counts |
|---|---|
| Age | Populated in 165; missing in eight; one folder has conflicting values across views |
| Sex | Populated in 173; one inspected representative per folder gives F: 90, M: 83; one folder conflicts across views |
| Manufacturer | Philips Healthcare: 163; GE MEDICAL SYSTEMS: one; anonymized: nine |
| Scanner model | Ingenia: 163; GENESIS_SIGNA: one; anonymized: nine |
| Magnetic field strength | 1.5 T: 171; 3 T: one; implausible 10000 T: one |
| Additional patient history | Nonempty in nine folders; clinical usability not established |
| Admitting diagnosis / patient comments | Neither populated in inspected series representatives |
| Structured pathology labels | No separate table or annotation file found |

## Data problems

- **Identity/pairing conflict:** P047 contains two DICOM patient identities and two study UIDs. It shares a study with P036. Their sagittal image arrays/affines and masks are identical; the sagittal DICOM series has 15 byte-identical duplicate files with duplicate SOP UIDs and identical pixels. Age and sex conflict across P047's views. Do not assume the two views belong to the same person.
- **Duplicates:** 15 excess byte-identical DICOM files; one excess sagittal NIfTI image and one excess sagittal mask by array + affine hash. No duplicated complete axial pixel stacks were found. DICOM and NIfTI representations of an acquisition must also stay in the same split.
- **Axial geometry:** 146/173 series vary ImageOrientationPatient within the series; 172/173 have nonuniform slice positions projected onto the first slice's normal (step spread greater than 0.05 mm). Thus many axial collections contain differently angled or separated slice groups. The index marks all 173 axial conversions nominal (stacked, rectified). Their single NIfTI affine and 5–11.804 mm slice-axis spacing cannot represent the original acquisition geometry faithfully.
- **Sagittal geometry:** Slice orientation is constant within all 169 series. Projected steps span approximately 4.379–5.000 mm overall. The index marks 147 true RAW and 22 reconstructed from IPP. DICOM slice thickness is 4 mm throughout both views; spacing-between-slices tags span 4.4–5 mm.
- **Conversion residuals:** The index's slice_pos_residual_mm spans 0–76.43 mm, median 14.57 mm across 342 populated rows. This supplied metric was not independently reproduced and must not be interpreted as a mask-registration error.
- **Missingness:** Four absent sagittal acquisitions, 12 image volumes without accepted masks, and no anatomical label legend or angle targets.
- **Integrity:** Zero unreadable DICOM headers/pixel arrays or NIfTI arrays; zero image/mask shape or affine mismatches. These checks do not establish anatomical annotation correctness.

## Implications for the project

There is currently **no supervised L1–S1 regression target**. A target could be created by annotating the superior L1 and superior S1 endplates on a specified sagittal plane, or derived from masks only after confirming class meanings, anatomical levels, visible coverage and a validated endplate-fitting method. The available masks alone do not establish those requirements.

For the ResNet-18 and frozen DINOv2 baselines, one reviewed mid-sagittal slice per verified patient is a defensible initial sample unit, provided both endplates are visible. A volume's central index is only a candidate, not an annotated mid-sagittal plane. Several slices could later form one patient-level sample or share a volume-level target only with a justified annotation protocol; slices are not independent labelled patients.

Before modelling: resolve the P036/P047 conflict and shared/anonymized identifiers, establish provenance and label semantics, and obtain validated angle labels. Split by verified patient, keeping all views, slices, conversions and duplicate content together. The 169 sagittal volumes (161 with masks) are upper bounds on available records, not counts of independent, target-ready samples.

## Mask semantics and angle feasibility

Follow-up analysis of the **161 masked sagittal volumes only**, including the known P036/P047 duplicate. Aliases retain the original report's lexicographic subject-folder mapping. Calculations used the stated PIR axes: axis 0 anterior→posterior, axis 1 superior→inferior, axis 2 slices. Anatomical meanings below are morphology-based inferences, not a recovered annotation legend.

**Slice selection and measurements.** For each mask, select the axis-2 slice with the most nonzero pixels; ties choose the lowest index. This is a foreground-area proxy, not verified anatomical mid-sagittal selection. Central index means (number of slices − 1)/2, allowing half-indices. Use 8-connected 2D components separately for labels 1–3, discarding components smaller than 30 pixels. Area uses both in-plane spacings; height/width is the physical superior–inferior bounding-box extent divided by the anterior–posterior extent. No image or mask was modified.

| Selected slice minus central index | Min | Q1 | Median | Q3 | Max |
|---|---:|---:|---:|---:|---:|
| Signed offset, slices | −3 | 0 | 0 | 0.5 | 3 |
| Absolute offset, slices | 0 | 0 | 0 | 1 | 3 |
| Absolute offset, mm | 0 | 0 | 0 | 4.4 | 13.2 |

86/161 selections equal the geometric centre, 28 differ by half a slice, and 47 (29.2%) differ by more than half a slice. All selections succeeded.

**Most likely class meanings.** Counts are per selected slice; areas and ratios pool retained components across volumes. Each distribution is min / Q1 / median / Q3 / max.

| Label; likely meaning; confidence | Component count distribution | Area, mm²: median [Q1–Q3] | Height/width: median [Q1–Q3] |
|---|---|---|---|
| 1: vertebral bodies and sacral bone; high for bone, low for individual levels | 7 / 8 / 9 / 9 / 12 | 749.76 [603.52–890.08] | 0.81 [0.73–0.88] |
| 2: intervertebral discs; high | 6 / 7 / 7 / 8 / 15 | 295.04 [212.48–380.80] | 0.41 [0.35–0.50] |
| 3: spinal canal region; high globally, locally absent/fragmented in some slices | 0 / 1 / 1 / 1 / 9 | 3436.16 [2038.72–3731.84] | 3.73 [3.18–4.20] |

Retained component totals are 1,410 / 1,221 / 195 for classes 1 / 2 / 3; discarded small-component totals are 20 / 14 / 13. Full area ranges are 19.84–2359.04, 20.48–733.09 and 17.72–4928.64 mm² respectively. Full height/width ranges are 0.09–1.87, 0.06–3.95 and 0.60–8.39.

Class 1 forms a superior→inferior stack of relatively bulky components; adjacent centroid gaps have median 31.75 mm [27.38–34.96]. Class 2 forms a thinner stack with median gap 32.50 mm [29.05–35.25]; 1,191/1,221 disc-like centroids (97.5%) lie between the extreme bone-like centroids, and 1,160/1,249 adjacent bone-centroid gaps (92.9%) contain a disc-like centroid. The per-volume median class-2 centroid is typically 6.67 mm anterior to class 1. Class 3 is posterior to class 1 in every slice where retained class 3 exists: median centroid difference 23.49 mm [20.68–26.69], range 11.42–59.98 mm. Its largest component has median superior–inferior height 268.8 mm. It is a single component in 144/161 slices, fragmented in 15, and absent in two. These size, shape and ordering patterns support the proposed semantics; they do not establish vertebral numbering.

**Coverage and the lowest-component assumption.** Sort class-1 components by increasing superior–inferior centroid coordinate.

| Class-1 components in selected slice | 7 | 8 | 9 | 10 | 11 | 12 |
|---|---:|---:|---:|---:|---:|---:|
| Volumes | 9 | 60 | 57 | 32 | 2 | 1 |

All **161/161 (100%)** pass the numerical threshold of at least six bone-like components. This is a count criterion, not proof that S1 and all five lumbar vertebrae are present: extra components may represent thoracic vertebrae, sacral portions or fragments.

The lowest component's area divided by the median area of all components above it is **0.04 / 0.61 / 1.43 / 1.70 / 2.32**. Its major-axis tilt difference from the median tilt above it is **0.44 / 27.10 / 34.04 / 42.04 / 76.52°**, using physical-coordinate PCA and the acute difference between unoriented axes. In 103/161 (64.0%) it is both larger than the median above and tilted by more than 15°; in 98/161 it is the largest component. This is often sacrum-like, but **36/161 (22.4%) have a lowest component smaller than half the median above**, making the lowest = S1 assignment particularly doubtful. Even a large sacral component does not independently validate its superior boundary as the S1 endplate.

**Requested rough angle check.** In all 161 count-eligible volumes, provisionally call the lowest class-1 component S1 and the component five positions above it L1. For each, take the minimum axis-1 coordinate at each occupied anterior–posterior column, retain the central 80% of the occupied column range, and fit superior–inferior position against anterior–posterior position by ordinary least squares in mm. Require at least five boundary columns. Compute the acute angle between the two fitted, unoriented lines. No additional size, canal or plausible-angle filtering was applied.

| Statistic | Min | Q1 | Median | Q3 | Max |
|---|---:|---:|---:|---:|---:|
| Provisional angle, degrees; n=161 | 0.01 | 20.75 | 26.97 | 33.89 | 84.86 |
| Boundary-fit RMS residual, mm; n=322 lines | 0.15 | 1.44 | 3.20 | 4.47 | 9.01 |

**121/161 (75.2%) fall in 20–70° inclusive**; 38 are below 20° and two above 70°. All fits produced finite estimates; fitted anterior–posterior spans range from 5.6 to 79.2 mm. These are geometry checks, not validated Cobb labels. Small inferior fragments, curved boundaries, a selected off-midline slice and counting from an unverified S1 can all yield plausible-looking but anatomically wrong angles. The duplicate pair contributes twice to these volume-level statistics.

**Failures and review flags.** No unreadable mask, empty-foreground slice, fewer-than-six count, or numerical endplate-fit failure occurred. The only missing-class failures were class 3 in P025 and P076 (zero class-3 pixels on the selected slice, despite class 3 existing elsewhere in their volumes). Other rows below are explicit review flags, not automatic exclusions or anatomical diagnoses; flags overlap.

| Reason | Anonymous volume aliases |
|---|---|
| Class 3 absent on selected slice; class-3 morphology unavailable | P025, P076 |
| Class 3 fragmented into multiple retained components | P003, P024, P028, P029, P032, P060, P063, P067, P073, P083, P093, P094, P102, P145, P165 |
| Lowest bone-like area <0.5 × median above; possible fragment/incorrect S1 anchor | P003, P008, P009, P010, P012, P017, P028, P031, P035, P037, P044, P056, P059, P060, P066, P070, P071, P073, P077, P078, P083, P089, P096, P102, P121, P122, P124, P125, P127, P128, P130, P133, P149, P157, P162, P173 |
| Provisional angle <20°; outside requested sanity band | P002, P003, P006, P007, P008, P012, P018, P019, P021, P022, P026, P031, P034, P038, P044, P045, P057, P063, P066, P074, P077, P078, P084, P085, P089, P094, P110, P114, P120, P132, P140, P147, P150, P157, P162, P164, P165, P167 |
| Provisional angle >70°; outside requested sanity band | P053 (71.42°), P133 (84.86°) |
| Previously identified identity/duplicate conflict; not resolved by this check | P047, sharing sagittal data and mask with P036 |

The morphology supports bone/disc/canal class semantics and makes mask-derived angle annotation worth investigating. It does **not** make the lowest-component counting rule a reliable L1–S1 target; confirming the sacral anchor, vertebral numbering and endplate lines remains the blocker.

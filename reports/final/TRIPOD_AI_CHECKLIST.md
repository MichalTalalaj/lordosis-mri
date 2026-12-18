# TRIPOD+AI checklist

Team input is needed for items 1, 2, 3a, 3b, 3c, 5a, 5b, 6a, 8b, 17, 18a, 18b, 18c, 18d, 18e, 18f, 19, 22. The remaining rows map the study to the [official checklist](https://www.tripod-statement.org/wp-content/uploads/2019/12/TRIPODAI_checklist.pdf).

Item|What we report|Where|Status
---|---|---|---
1|**[TEAM TO FILL: Approve a title identifying development and internal evaluation of an MRI lordosis estimator.]**|Team manuscript|TEAM TO FILL
2|**[TEAM TO FILL: Complete the structured abstract using KEY_NUMBERS.md.]**|Team manuscript|TEAM TO FILL
3a|**[TEAM TO FILL: Explain clinical context and existing measurement methods.]**|Team manuscript|TEAM TO FILL
3b|**[TEAM TO FILL: Define intended patients, users and place in care.]**|Team manuscript|TEAM TO FILL
3c|**[TEAM TO FILL: Describe relevant health inequalities and access to imaging.]**|Team manuscript|TEAM TO FILL
4|We developed and internally evaluated direct angle regression from sagittal MRI.|[METHODS.md](METHODS.md)|DONE
5a|**[TEAM TO FILL: Identify the dataset, recruitment design, representativeness and provenance of masks.]**|Team manuscript|TEAM TO FILL
5b|**[TEAM TO FILL: Header years span 2013–2018. Confirm collection dates and recruitment period.]**|Team manuscript|TEAM TO FILL
6a|**[TEAM TO FILL: Confirm country, centres, imaging position and care setting.]**|Team manuscript|TEAM TO FILL
6b|Eligibility required unique sagittal image and mask pairs passing geometry checks.|[tables/flow.md](tables/flow.md)|DONE
6c|Treatment effects were outside this same-scan measurement task.|Study scope|N/A — Treatment effects were outside this same-scan measurement task.
7|All groups used the same geometry checks, physical crop and intensity scaling.|[METHODS.md](METHODS.md)|DONE
8a|Upper endplate tilts on the same scan supplied a continuous reference for spinal curvature.|[figures/T03_schematic.png](figures/T03_schematic.png)|DONE
8b|**[TEAM TO FILL: Confirm original mask assessors and qualifications. Angle fitting was automatic.]**|Team manuscript|TEAM TO FILL
8c|Reference angles were computed before prediction. Slice choice shared the reference masks.|[METHODS.md](METHODS.md)|DONE
9a|We prespecified sagittal intensities to test image-only regression without demographic features.|[METHODS.md](METHODS.md)|DONE
9b|The selected slice came from the reference examination and underwent fixed preprocessing.|[METHODS.md](METHODS.md)|DONE
9c|Slice ranking and intensity measurement required no subjective reader decisions.|Study scope|N/A — Slice ranking and intensity measurement required no subjective reader decisions.
10|All eligible scans were used without a formal power calculation.|[METHODS.md](METHODS.md)|DONE
11|Incomplete pairs were excluded. Missing descriptors were counted and omitted from summaries.|[tables/characteristics.md](tables/characteristics.md)|DONE
12a|Angle-stratified groups separated development folds and the locked test set.|[METHODS.md](METHODS.md)|DONE
12b|Networks received replicated grayscale pixels with fixed channel normalization.|[METHODS.md](METHODS.md)|DONE
12c|Cross-validation compared convolutional regression with frozen and partly adapted transformers.|[tables/search.md](tables/search.md)|DONE
12d|Subject groups stayed together in allocation and bootstrap resampling. Site effects could not be estimated.|[METHODS.md](METHODS.md)|DONE
12e|Absolute and squared errors quantify accuracy while bias, limits and residual plots assess agreement.|[RESULTS.md](RESULTS.md)|DONE
12f|No recalibration or updating followed evaluation.|Study scope|N/A — No recalibration or updating followed evaluation.
12g|The ensemble averaged fold predictions in degrees.|[METHODS.md](METHODS.md)|DONE
13|Continuous regression has no outcome classes.|Study scope|N/A — Continuous regression has no outcome classes.
14|Exploratory sex and age comparisons assessed uneven errors without subgroup-specific tuning.|[RESULTS.md](RESULTS.md)|DONE
15|Output was a continuous angle without decision thresholds.|[METHODS.md](METHODS.md)|DONE
16|Both partitions used the same source and measurements. Test participants were younger by median age.|[tables/characteristics.md](tables/characteristics.md)|DONE
17|**[TEAM TO FILL: Provide ethics committee, approval reference and consent or waiver.]**|Team manuscript|TEAM TO FILL
18a|**[TEAM TO FILL: List funding sources and funder roles.]**|Team manuscript|TEAM TO FILL
18b|**[TEAM TO FILL: Declare conflicts and financial interests.]**|Team manuscript|TEAM TO FILL
18c|**[TEAM TO FILL: Give protocol access or confirm absence.]**|Team manuscript|TEAM TO FILL
18d|**[TEAM TO FILL: Supply registration details or confirm absence.]**|Team manuscript|TEAM TO FILL
18e|**[TEAM TO FILL: Explain data access and restrictions.]**|Team manuscript|TEAM TO FILL
18f|**[TEAM TO FILL: Specify repository access and code licence.]**|Team manuscript|TEAM TO FILL
19|**[TEAM TO FILL: Describe patient and public involvement or confirm none.]**|Team manuscript|TEAM TO FILL
20a|Of 173 folders, 115 scans qualified, with 92 for development and 23 for testing.|[figures/T05_flow.png](figures/T05_flow.png)|DONE
20b|Age, sex, scanner, field strength, years, angles and missingness are tabulated by split.|[tables/characteristics.md](tables/characteristics.md)|DONE
20c|The test angle range extends below the development minimum.|[figures/T05_angles.png](figures/T05_angles.png)|DONE
21|Of 173 folders, 115 scans qualified, with 92 for development and 23 for testing.|[KEY_NUMBERS.md](KEY_NUMBERS.md)|DONE
22|**[TEAM TO FILL: Local configurations and ensemble inference are documented in METHODS.md. Specify access to trained weights.]**|Team manuscript|TEAM TO FILL
23a|ResNet-18 had the lowest test MAE at 5.2° compared with 7.4° for the training mean.|[tables/performance.md](tables/performance.md)|DONE
23b|No independent centre comparisons were possible with the available metadata.|Study scope|N/A — No independent centre comparisons were possible with the available metadata.
24|No updated models were fitted.|Study scope|N/A — No updated models were fitted.
25|The lowest error improved on the mean baseline. Subgroup uncertainty limits fairness conclusions.|[RESULTS.md](RESULTS.md)|DONE
26|Selection, mask dependence and limited scanner diversity constrain generalisation.|[RESULTS.md](RESULTS.md)|DONE
27a|Reject incomplete or failed quality checks and seek manual review.|[METHODS.md](METHODS.md)|DONE
27b|Users would need to supply a suitable slice or masks and check landmark visibility.|[METHODS.md](METHODS.md)|DONE
27c|External validation against independent readers and mask-free slice selection are needed.|[RESULTS.md](RESULTS.md)|DONE

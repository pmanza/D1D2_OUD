# Reproducible regularized CCA example

This code documents the canonical correlation analysis (CCA) workflow used in the study. It includes covariate adjustment, rank-based normalization, dimensionality reduction, ridge-penalty selection by repeated holdout validation, permutation inference, loadings, and leave-one-out stability.

## Inputs

To perform analysis you will need to supply three comma-separated files. Every file must contain one row per participant and the same unique ID field (called `subject_id` in the example):

- `brain_features.csv`: numeric imaging summaries, such as regional binding values or subject-level imaging components.
- `behavior_factor_scores.csv`: numeric clinical/behavioral factor scores. Factor estimation needs to be completed before this (the Supporting Data file in the manuscript includes the factor scores from this study).
- `covariates.csv`: age and any other prespecified nuisance variables. Numeric and categorical covariates are supported.


## Run the analysis

From this directory:

```bash
python -m pip install -r requirements.txt
cp config.example.json config.json
# Edit config.json to identify your input files, columns, and output directory.
python run_cca.py config.json
```

## Study-matched analytic choices

This configuration reflects the study workflow: brain features were adjusted for age while behavioral factor scores were not. Behavior scores receive an inverse-normal rank transform. Both sets are standardized. Two brain PCs are retained while the five behavioral factor scores enter without further PCA; ridge penalties are selected from `{0, .01, .03, .1}` using 100 repeated random 80/20 splits; LV1 is tested against 5,000 row permutations; and leave-one-participant-out refits are saved as a stability diagnostic.

You may wish to edit these settings when applying the method to a different study design. 

## Important interpretation details

- The full-sample canonical correlation is an association estimate. The CV table is used to select ridge penalties.
- Scaling, outlier screening, and PCA are performed once before repeated holdout penalty selection. 
- Permutations shuffle the behavioral score matrix after preprocessing and PCA and refit CCA using the selected penalties. They do not repeat penalty selection for each permutation.
- Jackknife values keep the full-sample preprocessing/PCA representation and selected penalties fixed, then refit CCA after leaving out each participant. They assess local stability.

## Outputs

The output directory contains an analysis summary, CV grid, canonical scores, brain and behavior structure coefficients/cross-loadings, permutation null distribution and histogram, removed-outlier audit, and jackknife LV1 correlations. Randomness is controlled by `random_seed`.

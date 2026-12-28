# Single-image extensions

| Directory | Contents |
|---|---|
| preparation | Dataset pairing, feature views, score extraction, GPU graph capture and the local 6.2 rerun |
| model | Single-image classifier, continuous scores and optional batch-only diagnostics |
| training | Development grid, selection, candidate ranking, least-squares and discriminant trials, frozen plan and addendum |
| evaluation | Per-image predictions, direct checks, logs, paired score summaries and offline scoring |

Use [the launcher](../run.py) from the repository root. Its module search path spans these four directories. The original experiment scripts are preserved separately for source comparison. No training operation is performed by the single-image classifier.

## Prediction columns

Each method has five output columns, numbered 1 through 5, in descending score order. Class IDs range from 0 to 999. See [the English class list](../6.3/evaluation/classes.csv).

| Prefix | Interpretation |
|---|---|
| original63, resnet18 | Frozen predictions from the first experiment |
| archive62, fresh62 | Published and locally recomputed auxiliary rankings |
| float63 | Remove descriptor rounding but retain clipping |
| sal_single | Only the 72% salient crop and the final 6.3 head |
| views_single | Three views and the final 6.3 head |
| views_both | Three views, two 6.3 heads and enhanced correction strengths |
| base62 | Add local 6.2 rank bonuses to float63 |
| independent | Fixed rule adding local 6.2 rank bonuses to views_both |
| independent_archive | Substitute published 6.2 ranks for the local ranks |
| dense | Add the standardized 6.2 response for every class with coefficient 0.4 |
| two_views | Original and salient views with weights 0.67 and 0.33 plus alternative corrections |
| balanced_soft, balanced_ipf | Fixed rule with a uniform batch prior and temperature factors 0.70 or 0.45 |
| two_balanced_ipf, dense_balanced_ipf | Apply batch balancing to the two-view and continuous rules |
| rank_prior_independent, rank_prior_resnet18 | Same five-rank representation and batch calibration for both controls |

## Restored arrays

The row order is the corresponding predictions CSV order. Columns are zero-based ImageNet class IDs. Files ending in -done.npy are completion masks. Fresh 6.2 responses have shape N by 1000. Raw 6.3 responses have shape N by 2 by 1000. The four channels of each packed array are the standardized response and density correction for each of two discriminants. The two head frequency vectors supply the penalties. Files with other base modes belong to development-only transformations. See [heads.py](preparation/heads.py) for the exact arithmetic.

The ground truth and previous comparator predictions are joined only for evaluation. The rank-only controls use the two arms separately. Per-image results contain filenames and digests so the pairing can be checked without transporting the image archives.


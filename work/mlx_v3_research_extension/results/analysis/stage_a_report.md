# v3 Extension — Stage A Offline Report

Dataset: 349 official WiCE Dev parent claims; labels: {'not_supported': 43, 'partially_supported': 191, 'supported': 115}.

## Reproduced conditions

| Condition | N | Accuracy | Macro-F1 | Coverage | Invalid |
|---|---:|---:|---:|---:|---:|
| P1 | 349 | 0.639 | 0.572 | 1.000 | 0 |
| P2 | 349 | 0.648 | 0.587 | 1.000 | 0 |
| P3 | 349 | 0.642 | 0.574 | 1.000 | 0 |
| P4 | 349 | 0.645 | 0.575 | 1.000 | 0 |
| L1 | 349 | 0.748 | 0.719 | 1.000 | 0 |
| L2 | 349 | 0.670 | 0.617 | 1.000 | 0 |
| L3 | 349 | 0.713 | 0.681 | 1.000 | 0 |
| L4 | 349 | 0.544 | 0.488 | 1.000 | 0 |
| L5 | 349 | 0.734 | 0.701 | 1.000 | 0 |
| H1 | 349 | 0.662 | 0.606 | 1.000 | 0 |
| H2 | 349 | 0.659 | 0.599 | 1.000 | 0 |
| H3 | 349 | 0.716 | 0.687 | 1.000 | 0 |
| H4 | 349 | 0.447 | 0.531 | 0.639 | 126 |
| H5 | 349 | 0.258 | 0.360 | 0.407 | 207 |
| D2H | 349 | 0.433 | 0.519 | 0.622 | 132 |

Best complete saved condition by Macro-F1: **L1 (0.719)**.

H4, H5, and D2H are **completed selective experiments** with intentional safety-gate abstentions. Their valid-subset results and coverage are reported separately from full-denominator failure-policy metrics. The P1/L2 audit is limited where canonical rows do not preserve the fully rendered prompt and request body. New API inference was not started.

## Paired findings

The L2→L1 Macro-F1 difference is +0.102 (paired bootstrap 95% CI [+0.042, +0.159]); exact McNemar p=0.0045 for paired correctness. P1→L1 is +0.147 (95% CI [+0.092, +0.201]; p<0.001). P1→P2 is +0.015 with a CI crossing zero ([-0.016, +0.047]; p=0.664). L1→L5 is -0.019 (95% CI [-0.072, +0.035]; p=0.630), so L5 is not an empirical upper bound.

The P1/L2 audit found 19 prediction disagreements but no evidence-order mismatches across 349 aligned parents. Provider metadata differs on saved requests, and the fully rendered prompt/request body is not preserved, so provider drift or other request differences remain unresolved rather than being attributed to randomness.

Gold-evidence diagnostic recall averaged 0.928 for L1, 0.583 for L2, 0.738 for L3, 0.452 for L4, and 0.679 for L5 among 319 parents with positive gold evidence annotations. This is diagnostic only and does not prove causal sufficiency.

The offline ensembles were: v2 five-model plurality Macro-F1 0.485; P1/P2/P3 multi-prompt 0.579; P2/P3/P4 multi-prompt 0.590; and L1/L2/L3 multi-evidence 0.681. None exceeded the strongest complete constituent L1 at 0.719.

# LLM Parent Aggregation Results

| Condition | N | Accuracy | Macro-F1 | Coverage | Invalid |
|---|---:|---:|---:|---:|---:|
| J1 | 349 | 0.648 | 0.585 | 1.000 | 0 |
| J2 | 349 | 0.639 | 0.576 | 1.000 | 0 |
| J3 | 349 | 0.650 | 0.584 | 1.000 | 0 |
| J4 | 223 | 0.691 | 0.653 | 1.000 | 0 |
| J5 | 223 | 0.686 | 0.653 | 1.000 | 0 |
| J6 | 223 | 0.717 | 0.693 | 1.000 | 0 |
| J7 | 349 | 0.636 | 0.576 | 1.000 | 0 |
| J8 | 349 | 0.685 | 0.641 | 1.000 | 0 |

Accuracy and macro-F1 use valid predictions. Coverage uses the eligible cohort. Archived token, cost, and latency totals exclude missing raw responses.

J1–J3 use gold H1 subclaims and shared parent Top-5 evidence. J4–J6 use accepted H4 subclaims with per-child Top-5 retrieval. J7–J8 retain those records for accepted parents and use shared parent Top-5 evidence for reconstructed rejected decompositions. Differences between accepted and rejected cohorts therefore also reflect different child retrieval policies. Each base evidence-aware judge sees the sentences supplied to each child, including repeats.

## Paired comparisons

| Comparison | Common valid parents | Macro-F1 change | Paired 95% CI | Exact McNemar p |
|---|---:|---:|---:|---:|
| H1_vs_J1 | 349 | -0.020 | [-0.043, -0.001] | 0.180 |
| J1_vs_J2 | 349 | -0.009 | [-0.042, +0.024] | 0.664 |
| J2_vs_J3 | 349 | +0.008 | [-0.017, +0.033] | 0.344 |
| H4_vs_J5 | 223 | -0.017 | [-0.063, +0.028] | 0.648 |
| J4_vs_J5 | 223 | +0.000 | [-0.043, +0.044] | 1.000 |
| J5_vs_J6 | 223 | +0.040 | [+0.008, +0.074] | 0.065 |
| H4_vs_J6 | 223 | +0.023 | [-0.022, +0.068] | 0.481 |
| J5_vs_J7 | 223 | +0.000 | [+0.000, +0.000] | 1.000 |
| J7_vs_J8 | 349 | +0.066 | [+0.031, +0.103] | 0.002 |
| L1_vs_J8 | 349 | -0.078 | [-0.135, -0.021] | 0.023 |
| L1_vs_L1+J5+v2_plurality | 223 | -0.041 | [-0.092, +0.010] | 0.122 |
| L1_vs_L1+J6+D2H_L1_fallback | 223 | -0.029 | [-0.080, +0.022] | 0.362 |
| L1_vs_L1+P2+J8 | 349 | -0.085 | [-0.135, -0.036] | 0.009 |

## Coverage and recovery

The gated automated conditions cover 223 of 349 development parents. The remaining 126 were intentionally rejected by the original H4 gate. Some earlier judge verdicts were recovered by parent ID from a paired-results export. Their raw judge responses and token usage are unavailable.

An accepted parent can reuse its gated verdict when the gate is removed. Agreement on that subset partly follows from the design. The rejected subset measures the additional coverage.

- J7 includes 6 recovered verdicts on rejected decompositions whose original child inputs cannot be verified. This condition reused 210 accepted-parent verdicts from its gated counterpart. Excluding the unverifiable rejected cases leaves 343 predictions with macro-F1 0.591.
- J8 includes 2 recovered verdicts on rejected decompositions whose original child inputs cannot be verified. This condition reused 217 accepted-parent verdicts from its gated counterpart. Excluding the unverifiable rejected cases leaves 347 predictions with macro-F1 0.640.

## Cross-strategy votes

| Members | Common parents | Macro-F1 | Strongest constituent | Difference |
|---|---:|---:|---|---:|
| L1+J5+v2_plurality | 223 | 0.702 | L1 | -0.041 |
| L1+J6+D2H_L1_fallback | 223 | 0.714 | L1 | -0.029 |
| L1+P2+J8 | 349 | 0.634 | L1 | -0.085 |

## Reviewed H4 and J5 disagreements

On dev00219 the decomposition retained only the commercial success of *Contagion*. J5 explicitly identified the omitted assertion about David Denby praising Winslet. Its partially supported verdict matched the parent annotation. H4 predicted supported.

On dev00504 a child verifier gave partial credit for identifying one of two named rowers. H4 predicted partially supported, matching the annotation. J5 discounted this detail and predicted not supported. The saved rationale documents the override. Attributing the original error to retrieval would require a separate source review.

On dev03128, child verifier and J5 both inferred governance by Haryana from sentence 7, which locates the village in Karnal district, Haryana. Sentence 15 describes the elected Sarpanch. The same jurisdiction inference appears in both rationales, and the final supported verdict exceeds the partially supported annotation. The text verifies propagation of the inference. It does not establish that the inference alone caused the error.

On dev00288, J7 accepted partial support for a claim about Jehad’s death. J8 inspected sentence 32 and explained that its account of police firing during anti-Ershad protests does not identify Jehad, the date, or the alleged intersection. Its not-supported verdict matched the annotation.

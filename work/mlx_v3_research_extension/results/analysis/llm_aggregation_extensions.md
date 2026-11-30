# Additional parent evidence and voting results

Scores use the common parents with valid predictions. J3 uses gold subclaims. J6 is restricted to H4-accepted parents. J8 includes previously rejected decompositions.

| Condition | Evidence or voting comparison | Paired parents | Own coverage | Accuracy | Macro-F1 |
|---|---|---:|---:|---:|---:|
| J3 | union_child_inputs | 349 | 349/349 | 0.650 | 0.584 |
| J3_union_child_inputs_flat | union_child_inputs_flat | 349 | 349/349 | 0.639 | 0.575 |
| J3_union_child_citations | union_child_citations | 345 | 345/349 | 0.655 | 0.591 |
| J3_parent_top5 | parent_top5 | 349 | 349/349 | 0.639 | 0.575 |
| J3_L3 | L3 | 349 | 349/349 | 0.708 | 0.670 |
| J3_L1 | L1 | 345 | 345/349 | 0.762 | 0.734 |
| J6 | union_child_inputs | 223 | 223/223 | 0.717 | 0.693 |
| J6_union_child_inputs_flat | union_child_inputs_flat | 223 | 223/223 | 0.726 | 0.703 |
| J6_union_child_citations | union_child_citations | 221 | 221/223 | 0.697 | 0.666 |
| J6_parent_top5 | parent_top5 | 223 | 223/223 | 0.650 | 0.601 |
| J6_L3 | L3 | 223 | 223/223 | 0.722 | 0.698 |
| J6_L1 | L1 | 221 | 221/223 | 0.769 | 0.748 |
| J8 | union_child_inputs | 349 | 349/349 | 0.685 | 0.641 |
| J8_union_child_inputs_flat | union_child_inputs_flat | 349 | 349/349 | 0.688 | 0.647 |
| J8_union_child_citations | union_child_citations | 344 | 344/349 | 0.660 | 0.607 |
| J8_parent_top5 | parent_top5 | 349 | 349/349 | 0.639 | 0.578 |
| J8_L3 | L3 | 349 | 349/349 | 0.696 | 0.658 |
| J8_L1 | L1 | 347 | 347/349 | 0.744 | 0.715 |
| J5 | multi_model | 173 | 223/223 | 0.671 | 0.636 |
| J5_judge_qwen | multi_model | 173 | 223/223 | 0.688 | 0.647 |
| J5_judge_mistral | multi_model | 173 | 173/223 | 0.630 | 0.602 |
| J5 | multi_prompt | 223 | 223/223 | 0.686 | 0.653 |
| J5_prompt_coverage | multi_prompt | 223 | 223/223 | 0.691 | 0.659 |
| J5_prompt_scope | multi_prompt | 223 | 223/223 | 0.686 | 0.653 |
| J5 | single_child_model | 223 | 223/223 | 0.686 | 0.653 |
| J5_child_qwen | single_child_model | 223 | 223/223 | 0.614 | 0.553 |
| J5_child_mistral | single_child_model | 223 | 223/223 | 0.619 | 0.594 |

## Voting

| Level | Rule | Valid parents | Macro-F1 | Strongest member | Difference |
|---|---|---:|---:|---|---:|
| multi_model | equal | 173 | 0.648 | J5_judge_qwen | +0.000 |
| multi_model | five_fold_macro_f1 | 173 | 0.648 | J5_judge_qwen | +0.000 |
| multi_prompt | equal | 223 | 0.655 | J5_prompt_coverage | -0.004 |
| multi_prompt | five_fold_macro_f1 | 223 | 0.655 | J5_prompt_coverage | -0.004 |
| child_multi_model | equal | 223 | 0.647 | J5 | -0.007 |
| cross_strategy | equal | 347 | 0.709 | L1 | -0.011 |

GPT-4.1-mini and Gemini 2.5 Flash returned provider HTTP 403 on the first parent. Their full runs were skipped. Equal plurality resolves ties in the order not supported, partially supported, supported. Performance weights use macro-F1 on the other four parent-ID folds. The strongest constituent is selected descriptively on Dev.

The base evidence condition groups sentences by child. The additional policies append one evidence list after the child records. Differences relative to the base also include this presentation change. The flat input union deduplicates in first-presentation order. The cited union uses ascending sentence ID. Parent Top-5, L3 and L1 use their frozen presentation order.

Unadjusted paired statistical intervals and tests are in the companion CSVs.

## Direct large-context comparisons

| Judge | Common parents | L1 macro-F1 | Judge macro-F1 | Difference and paired 95% CI |
|---|---:|---:|---:|---|
| J3_L1 | 345 | 0.730 | 0.734 | +0.004 [-0.031, +0.039] |
| J6_L1 | 221 | 0.751 | 0.748 | -0.003 [-0.045, +0.039] |
| J8_L1 | 347 | 0.720 | 0.715 | -0.005 [-0.043, +0.032] |

Archived OpenRouter usage across J parent and child caches totals USD 10.1976. This is a lower bound because some earlier raw responses and overwritten failed attempts are unavailable. The usage CSV gives observed token counts, reasoning tokens, and summed request latency by experiment and model.

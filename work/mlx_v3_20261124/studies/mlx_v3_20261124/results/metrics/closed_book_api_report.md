# API zero-evidence baseline (B0)

B0 asks DeepSeek V4.1 Flash to predict the WiCE source-relative parent label from the claim alone. It sees no cited source, retrieval result, evidence ID, child assessment, or gold label. It uses the API study's default reasoning policy, structured response validation, retry policy and eight-worker runner. The prompt states that the cited source is unavailable. This baseline was added after the evidence-based results were known, so its comparisons are exploratory.

| Cohort | B0 valid / attempted | B0 accuracy / macro-F1 (all attempted) | L2 minus B0 macro-F1, matched IDs | L1 minus B0 macro-F1, matched IDs |
|---|---:|---:|---:|---:|
| Dev | 345 / 349 | 0.372 / 0.243 | +0.372 [0.301, 0.439], n=345 | +0.474 [0.412, 0.533], n=345 |
| Reserved Train | 197 / 200 | 0.380 / 0.256 | +0.357 [0.254, 0.453], n=197 | +0.429 [0.331, 0.519], n=197 |

The brackets are paired 95% bootstrap intervals for the macro-F1 difference. On matched Dev IDs, B0/L1 macro-F1 was 0.244/0.718, and B0/L2 was 0.244/0.616. On matched Train IDs, B0/L1 was 0.258/0.687, and B0/L2 was 0.258/0.616. For L1, the evidence-based arm corrected 168 B0 errors and introduced 40 on Dev; it corrected 92 and introduced 29 on Train. Exact paired McNemar p-values were 7.43e-20 and 7.98e-9. L2 corrected 181 and introduced 80 on Dev; it corrected 91 and introduced 41 on Train. Exact p-values were 3.66e-10 and 1.61e-5.

Four Dev responses and three Train responses exhausted the output/reasoning allowance without a parsed JSON verdict. They have null predictions. B0 predicted supported for 298 Dev and 172 Train parents; it was strongly biased toward that class. The observed gain from evidence is a gain in source-relative WiCE labels, not a measurement of unrestricted factual truth or a guarantee that the model followed the evidence faithfully.

Archived B0 requests, including retries, used 368 API calls, 82,580 prompt tokens, 1,464,391 completion tokens (1,438,001 reported reasoning tokens), and a provider-reported $0.953 on Dev. The reserved Train run used 214 calls, 46,976 prompt tokens, 785,550 completion tokens (770,280 reasoning tokens), and $0.525. Total reported incremental cost was $1.478. Token and cost figures derive from archived response metadata and may omit any unrecorded network failure. L1/L2 comparison costs are already archived in their original study reports.

The same study directory contains the prompt, runner, evaluator, canonical prediction files, response caches, JSON metrics and paired CSV.

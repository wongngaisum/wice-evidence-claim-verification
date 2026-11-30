# v3 Implementation Audit (pre-modification baseline)

**Audited:** 2026-11-24  
**v2 lineage (read-only):** see `docs/v2_lineage.txt`  
**v3 study root:** `work/mlx_v3_20261124/studies/mlx_v3_20261124`

This audit answers the research-plan §1 checklist against the **completed** MLX v2 study and shared `src/` code. v3 must not describe unexecuted conditions as completed.

## Dataset: claim-side metadata

| Field | In raw WiCE JSONL? | Dev coverage |
|-------|-------------------|--------------|
| `meta.claim_title` | Yes (`claim_*.jsonl`, `subclaim_*.jsonl`) | 349/349 parents |
| `meta.claim_section` | Yes | 349/349 |
| `meta.claim_context` | Yes | 310/349 (39 empty) |

Inference tables (`common_dev.jsonl`) expose only `claim`, evidence pool, and `gold_label` — **no** `meta.*` fields.

## Prompts (v2 A1–A4, D2 decomposition)

User messages include: condition prompt, `CLAIM:` + text, `EVIDENCE:` (Top-5 IDs), output contract (`studies/mlx_v2_20261109/src/backend.py` `make_body()`).

**Not included:** `claim_title`, `claim_section`, `claim_context`, gold labels, or decomposition units at verification time (D2 uses decomposition only for retrieval queries).

## Evidence presentation

| Topic | v2 status |
|-------|-----------|
| Top-5 selection | Hybrid BM25 + dense RRF, `k=5` (`02_evidence.py`) |
| Adjacent sentences (L3) | **Not implemented** |
| Chunk retrieval (L4/L5) | **Not implemented** — sentence-index units only |
| Oracle evidence (H3) | **Not in MLX v2**; `oracle_ids()` exists in `src/common.py` for legacy CPU only |
| Sentence char cap | 900 default (`protocol.json` `retrieval.sentence_chars`) |

## Parent vs hierarchical verification

| Path | v2 |
|------|-----|
| Parent prediction | **Direct** single call per parent (`04_run.py` `verify()`) |
| Gold-child classification + aggregation | **Not executed** in MLX v2 |
| D2 pipeline | Decomposition → RRF retrieval → **joint parent** verification (D2-R semantics; not hierarchical) |
| `aggregate()` (`src/verification.py`) | Implemented but **not called** from MLX v2 study scripts |
| Ensemble `elect()` | Parent-level vote over five MLX families only |

## Structured output / constrained decoding

| Backend | Runtime constraint |
|---------|-------------------|
| MLX v2 | Greedy generation; **post-hoc** `jsonschema` + one repair turn |
| Legacy llama.cpp | `LlamaGrammar.from_json_schema` at generation time |
| OpenRouter (v3) | Planned: `response_format` + `json_schema.strict` (`src/openrouter_client.py`) |

## A3/A4 invalid-output drivers (v2 Dev, n=349)

From `outputs/.../studies/mlx_v2_20261109/results/metrics/structured_output_failures_by_experiment.json`:

1. **DeepSeek:** dominant `JSONDecodeError` (markdown/prose instead of JSON).
2. **All families on A3/A4:** `audit[]` entries missing required `evidence_ids`.
3. **Smaller:** hallucinated evidence IDs, truncated JSON, schema field mismatches.

Instruction deviations (valid JSON but wrong audit/rationale policy) are tracked separately from parse failures.

## v3 pre-run safeguards (2026-11-24 update)

| Check | Implementation |
|-------|----------------|
| No gold in verifier prompts | `src/verifier_input.py`; only `child_id` + `text` sent; `assert_no_gold_in_prompt` |
| Aggregation inputs | `wice_aggregate()` accepts **predicted** child labels only; gold in `gold_label_eval_only` fields |
| H1/H2 parity | Shared `data/pilot_parent_ids_v25.json` (seed 44, label-stratified); `configs/hierarchical_run_config.json` |
| D2-R vs D2-H | v2 D2 = **D2-R** (retrieval only); `05_run_d2_h.py` separate; not aliased |
| Oracle H3/L5 | `src/oracle_eligibility.py`; positive annotations only; NS ineligible |
| Structured output | OpenRouter `require_parameters` + `json_schema.strict`; `validation_status` on each response |
| Few-shot 6+6 | `docs/few_shot_selection.md`; excludes 200 confirmation Train parents |
| Raw outputs preserved | Prior `pilot_structured_output.jsonl` retained; new appends use `pilot_structured_output_stratified.jsonl` |

## v3 scope boundary (honest status at scaffold time)

| Experiment block | v3 scaffold | Execution status |
|------------------|-------------|------------------|
| Preserve v2 five-family / 349 Dev / D1-D2 | Symlink + lineage doc | **Complete (v2 only)** |
| P1–P4 parent baseline (API) | Prompts + runner stub | **Not run** |
| H1–H2 pilot v25 | `04_run_hierarchical.py` + pilot manifest | **Ready; not batch-run** |
| H3–H5 | Oracle/Ctx gates documented | **Not run** |
| D2-R | v2 results only (`D2-R` label) | **Complete in v2** |
| D2-H / H4 | `05_run_d2_h.py` stub | **Not run** |
| Ctx C1/C2 | Decomposition prompts + audit fields | **Not run** |
| L1–L5 evidence access | `src/evidence_access.py` | **Not run** |
| Aggregation ablations | `wice_aggregate.py` + tests | **Unit-tested only** |
| Few-shot from Train | `01_prepare_v3.py` | **Built, not consumed in full Dev run** |

## Acknowledgement (preserve in final report)

During the preparation of this work, the author used AI-assisted tools for code drafting. All generated code was critically evaluated and manually verified for correctness.
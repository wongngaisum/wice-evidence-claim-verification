# Hierarchical H1/H2 recovery (child cache v1)

## Artifacts

| Path | Role |
|------|------|
| `results/cache/hierarchical_children/<hash>.json` | Child cache; key `(experiment_id, condition, model, parent_id, child_id)` |
| `results/raw/{H1,H2}_openrouter_pilot_v25_canonical.jsonl` | **One row per parent** (rewritten in place) |
| `results/raw/{H1,H2}_openrouter_pilot_v25_parent_attempts.jsonl` | Append-only reassemble history |
| `results/raw/{H1,H2}_openrouter_pilot_v25.jsonl` | **Legacy** pilot (preserved, not modified) |

## Retry policy

1. Use cached child if `success` and valid WiCE label — **no API call**.
2. Else `chat_json_hierarchical`: **`max_tokens=16384`**, no `reasoning.effort`; on truncation one retry at **`32768`**, still no reasoning field (`protocol.json` → `hierarchical_deepseek`).
3. Never overwrite a successful cache entry.

## Parent row

- `parent_prediction` from `wice_aggregate()` only if all children have labels.
- Else `parent_prediction=null` and `aggregation_skipped_reason` explains missing children.

## Verify token caps

`scripts/06_verify_hierarchical_max_tokens.py` writes `results/metrics/hierarchical_max_tokens_verify.json`.
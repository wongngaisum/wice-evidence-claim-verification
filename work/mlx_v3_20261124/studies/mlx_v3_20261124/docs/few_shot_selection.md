# Few-shot selection (v3)

## Structure: 6 parent + 6 child (2 per WiCE class each)

| Pool | Count | Level | Labels |
|------|-------|--------|--------|
| `parent_examples` | 6 | Parent claim | 2× S, 2× PS, 2× NS |
| `child_examples` | 6 | Subclaim | 2× S, 2× PS, 2× NS |

Parent and child demonstrations are **separate** (parent aggregation examples are not mixed into child verifier few-shots in H1/H2, which use `few_shot_in_prompt: false` in `hierarchical_run_config.json`).

## Exclusions

- **Source split:** `claim_train.jsonl` / `subclaim_train.jsonl` only.
- **Never used:** Dev (349), confirmation (200), smoke ids from v2 split manifest.
- **Confirmation holdout:** all `parent_id` values in `data/split_manifest.json` → `confirmation_ids` (200 parents) are excluded before sampling.
- Runtime check in `01_prepare_v3.py` raises if any demo parent overlaps confirmation.

## Partially Supported child emphasis

For the PS child slot, at least one demonstration is drawn from qualifier/date/quantity heuristics when available (`ps_qualifier_example: true`). Latest regenerate: **`ps_qualifier_child_n: 2`** (e.g. dated subclaims such as “died on 8 April 2018”, award year 1978).

## Artifacts

- `data/few_shot_train.json` — compact pools for P2/P4 runners
- `data/few_shot_selection_manifest.json` — same + `class_distribution`
- Regenerate: `scripts/01_prepare_v3.py`
"""Reserve untouched parent-level confirmation IDs; preserve old data/results."""

import hashlib
import json
import sys
from pathlib import Path

STUDY = Path(__file__).resolve().parents[1]
ROOT = STUDY.parents[1]
sys.path.insert(0, str(ROOT))
from src.common import load, sample, digest, write_json, read_jsonl, LABELS

DEFINITIONS = """Verify the CLAIM only against the supplied EVIDENCE. Treat supplied passages as premises, including when they repeat a claim. Do not use prior world knowledge or require independent external confirmation.
WiCE labels:
- supported: the evidence establishes ALL factual components of the claim.
- partially_supported: the evidence establishes SOME but not all factual components.
- not_supported: the supplied evidence fails to establish any factual component of the claim. This does not necessarily mean the claim is false in the real world.
Mere mention of the same entity, date, topic, or word does not establish a claimed relationship. Unsupported details prevent full support. Judge the original compound claim as a whole."""
RULES = """NLI decision rules: premise P is the supplied evidence and hypothesis H is a factual component. Entailment means P together with not-H is impossible. Contradiction means P and H cannot both be true. Neutral means both can be true but P does not imply H. Neutral/contradiction are evidence relations, not additional WiCE labels. A contradicted or unestablished component is not supported. If another component is established, the whole compound claim can be partially_supported. Check entity identity, dates, quantities, negation and scope; combine passages only when their connection is established."""
SCHEMA = """Return only one JSON object with exactly these keys:
{"verdict":"supported|partially_supported|not_supported","evidence_ids":[],"audit":[],"rationale":""}
Use actual integer sentence IDs from the supplied evidence, never invent IDs. An audit entry, when requested, is {"component":"short factual component","status":"supported|partially_supported|not_supported","evidence_ids":[]}. Keep component text short. Do not reveal lengthy private reasoning."""
AUDIT = """Fill audit with a concise check of ONLY the factual components actually asserted in the original CLAIM, not unrelated facts found in evidence. Use the minimum necessary number of entries (at most 8), with each component at most 12 words. For each entry give its support status and the IDs that establish it; use [] if no passage establishes it. Do not mark the whole compound claim supported just because one component matches. Do not add explanatory prose inside audit entries."""
DECOMP = """Split the supplied claim into the minimum number of independently verifiable factual units. Preserve every detail, entities, dates, quantities, negation, attribution and logical relations. Resolve references only when their antecedent is identifiable in the original claim. Do not add knowledge. Never turn a conditional, causal, disjunctive or temporal statement into an unconditional assertion; retain those relations within a unit if splitting would lose them. Preserve an exact original source_span for each unit, which may be a complete original sentence. Return only JSON: {"subclaims":[{"id":"S1","text":"self-contained factual unit","source_span":"exact substring of original","logical_relation":"SINGLE|CONJUNCTION|CONDITIONAL|DISJUNCTION|TEMPORAL|CAUSAL|ATTRIBUTION"}]}. At most 8 units. These units are retrieval queries, not separately annotated verdicts."""


def strings(obj):
    if isinstance(obj, str):
        yield obj
    elif isinstance(obj, dict):
        for value in obj.values():
            yield from strings(value)
    elif isinstance(obj, list):
        for value in obj:
            yield from strings(value)


def main():
    if (STUDY / "configs/protocol.json").exists():
        print("Existing protocol retained")
        return
    # Audit actual prompts, never use historical Test scores for new choices.
    old_prompts = "\n".join(
        json.loads(p.read_text())["config"]["prompt"]
        for p in (ROOT / "results/raw/cache").glob("*.json")
    )
    donors = json.loads((ROOT / "data/manifests/boilerplate_noise.json").read_text())
    train = load("claim", "train")
    seen_child_parents = {
        child["meta"]["id"].rsplit("-", 1)[0]
        for child in load("subclaim", "train")
        if child["claim"] in old_prompts
        or json.dumps(child["claim"], ensure_ascii=False)[1:-1] in old_prompts
    }
    dev = load("claim", "dev")
    old_test = load("claim", "test")
    reasons = {}
    seen_pools = {digest(r["evidence"]) for r in dev + old_test}
    demo_ids = {
        next(r["meta"]["id"] for r in train if r["label"] == label) for label in LABELS
    }
    for row in train:
        rid = row["meta"]["id"]
        why = []
        if rid in seen_child_parents:
            why.append("linked child claim appeared in historical generation prompts")
        if (
            row["claim"] in old_prompts
            or json.dumps(row["claim"], ensure_ascii=False)[1:-1] in old_prompts
        ):
            why.append(
                "claim text present in historical generation prompts (plain or JSON-escaped)"
            )
        if rid in demo_ids:
            why.append(
                "historical balanced few-shot demonstration selected explicitly by code"
            )
        if rid in {d["source_id"] for d in donors if d["source_split"] == "train"}:
            why.append("historical noise donor")
        if digest(row["evidence"]) in seen_pools:
            why.append(
                "exact evidence-pool overlap with Dev or previously examined Test"
            )
        if why:
            reasons[rid] = why
    eligible = [r for r in train if r["meta"]["id"] not in reasons]
    holdout = sample(eligible, 200, 42)
    holdout_ids = {r["meta"]["id"] for r in holdout}
    remaining = [r for r in train if r["meta"]["id"] not in holdout_ids]
    smoke = sample(remaining, 6, 42)
    assert len(dev) == 349 and {
        l: sum(r["label"] == l for r in dev) for l in LABELS
    } == {"supported": 115, "partially_supported": 191, "not_supported": 43}
    manifest = {
        "seed": 42,
        "unit": "parent claim",
        "confirmation_size": 200,
        "confirmation_ids": sorted(holdout_ids),
        "remaining_train_ids": sorted(r["meta"]["id"] for r in remaining),
        "smoke_ids": [r["meta"]["id"] for r in smoke],
        "excluded_from_confirmation": reasons,
        "confirmation_class_counts": {
            l: sum(r["label"] == l for r in holdout) for l in LABELS
        },
        "audit_scope": "Exact historical prompt scan, all recorded Train noise donors, exact Dev/old-Test pool collisions. Dataset schema/count inspection is not prompt use. No gold-child rows are independently sampled.",
    }
    write_json(STUDY / "data/split_manifest.json", manifest)
    prompts = {
        "A1": DEFINITIONS + "\nKeep audit empty and rationale empty.\n" + SCHEMA,
        "A2": DEFINITIONS
        + "\n"
        + RULES
        + "\nKeep audit empty and rationale empty.\n"
        + SCHEMA,
        "A3": DEFINITIONS
        + "\n"
        + RULES
        + "\n"
        + AUDIT
        + "\nKeep rationale empty.\n"
        + SCHEMA,
        "A4": DEFINITIONS
        + "\n"
        + RULES
        + "\n"
        + AUDIT
        + "\nGive a concise evidence-grounded rationale of at most 35 words, identifying decisive supported or missing content. Do not provide lengthy chain-of-thought.\n"
        + SCHEMA,
    }
    for name, text in prompts.items():
        (STUDY / f"prompts/{name}.txt").write_text(text + "\n")
    (STUDY / "prompts/decomposition.txt").write_text(DECOMP + "\n")
    (STUDY / "prompts/closed.txt").write_text(
        "Predict the WiCE source-support label without its external evidence, using prior knowledge only. "
        + DEFINITIONS.split("WiCE labels:")[1]
        + "\nKeep audit and evidence_ids empty and rationale empty.\n"
        + SCHEMA
        + "\n"
    )
    schema = {
        "type": "object",
        "required": ["verdict", "evidence_ids", "audit", "rationale"],
        "additionalProperties": False,
        "properties": {
            "verdict": {"enum": LABELS},
            "evidence_ids": {"type": "array", "items": {"type": "integer"}},
            "audit": {
                "type": "array",
                "maxItems": 8,
                "items": {
                    "type": "object",
                    "required": ["component", "status", "evidence_ids"],
                    "additionalProperties": False,
                    "properties": {
                        "component": {"type": "string"},
                        "status": {"enum": LABELS},
                        "evidence_ids": {"type": "array", "items": {"type": "integer"}},
                    },
                },
            },
            "rationale": {"type": "string"},
        },
    }
    write_json(STUDY / "configs/output_schema.json", schema)
    protocol = {
        "version": "mlx-v2-20261109",
        "title": "From Claims to Verdicts: An Empirical Study of Decomposition, Retrieval, and Evidence Reasoning in LLM-Based Fact Verification",
        "models": ["qwen", "llama", "mistral", "deepseek", "gemma"],
        "conditions": ["A1", "A2", "A3", "A4"],
        "primary_metric": "parent-level Macro-F1",
        "split_selection": "all 349 official Dev parents",
        "confirmation": "200 screened Train parents; freeze before confirmation inference",
        "prompt_selection": "maximum unweighted mean Dev Macro-F1 across all five families; exact ties A1,A2,A3,A4",
        "model_selection": "maximum selected-common-prompt Dev Macro-F1; exact ties alphabetical alias",
        "voting_tie_priority": sorted(LABELS),
        "voting_tie_rule": "highest vote total; exact ties use fixed lexicographic label priority, not example errors",
        "weighted_rule": "nonnegative Dev Macro-F1 normalized to sum1; fixed label priority for ties within1e-12; no class-specific weights",
        "invalid_vote_policy": "any invalid constituent makes the full ensemble prediction invalid/incorrect; never silently vote with fewer models",
        "generation": {
            "temperature": 0.0,
            "seed": 42,
            "max_output_tokens": 512,
            "max_input_tokens": 3072,
            "retries": 1,
            "thinking": "disabled for Qwen3; original DeepSeek has no reasoning-mode distinction",
            "max_batch_size": 16,
            "execution": "native MLX continuous batching up to16, greedy; single-request JSON repair",
            "validation_version": "schema-and-membership-v3; explicit schema repair; instruction deviations reported separately",
        },
        "retrieval": {
            "backend": "hybrid RRF",
            "rrf_constant": 60,
            "bm25_k1": 1.5,
            "bm25_b": 0.75,
            "k": 5,
            "sentence_chars": 900,
            "budget": "same evidence IDs and presented text across all models/conditions; validate all tokenizers before inference",
        },
        "decomposition": {
            "model": "qwen",
            "max_output_tokens": 768,
            "query_ranking": "RRF over per-unit hybrid rankings, constant60; take union-fused top5 distinct IDs",
            "verifier": "Dev-selected best individual under common best prompt",
            "unit": "parent",
            "fallback": "original query only if decomposition parse/span validation fails; record failures and costs",
        },
        "additional_course_baseline": "selected single-model closed-book Dev and confirmation; distinct new MLX IDs",
        "confirmation_systems": [
            "five individuals under frozen common prompt",
            "plurality",
            "Dev-weighted",
            "selected-single closed book",
            "D2 generated-query retrieval with selected verifier",
        ],
        "test_policy": "old public Test is historical only; never used in new prompt/model/weight selection",
        "appendix_policy": "course only explicitly excludes references; main PDF6–8pages plus references, detailed appendix separate and not assumed exempt",
    }
    write_json(STUDY / "configs/protocol.json", protocol)
    ranks = read_jsonl(ROOT / "results/raw/retrieval_claim_dev.jsonl")
    assert {r["example_id"] for r in ranks} == {r["meta"]["id"] for r in dev}
    frozen = json.loads((ROOT / "configs/frozen_stage2.json").read_text())
    assert all(
        digest((ROOT / p).read_text()) == h for p, h in frozen["source_hashes"].items()
    )
    write_json(
        STUDY / "docs/legacy_audit.json",
        {
            "old_frozen_hashes_unchanged": len(frozen["source_hashes"]),
            "old_backend": "CPU llama.cpp GGUF Q4_K_M; not interchangeable with MLX affine4",
            "retained_retrieval_sha256": hashlib.sha256(
                (ROOT / "results/raw/retrieval_claim_dev.jsonl").read_bytes()
            ).hexdigest(),
            "old_test_status": "already examined; historical only",
            "course_appendix_exemption": False,
        },
    )
    print(
        "Prepared Dev349 and confirmation200; excluded",
        len(reasons),
        "Train parents; smoke6 separate",
    )


if __name__ == "__main__":
    main()

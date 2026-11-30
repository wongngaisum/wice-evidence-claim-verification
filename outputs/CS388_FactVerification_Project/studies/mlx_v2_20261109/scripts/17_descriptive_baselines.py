"""Train-only class-prior baseline and Supported-claim regressions; no LLM calls."""
import importlib.util
import json
import sys
from collections import Counter
from pathlib import Path
S = Path(__file__).resolve().parents[1]
R = S.parents[1]
sys.path.insert(0, str(R))
from src.common import load, read_jsonl, write_json
spec = importlib.util.spec_from_file_location('analysis', S / 'scripts/05_analyze.py')
a = importlib.util.module_from_spec(spec)
spec.loader.exec_module(a)
manifest = json.loads((S / 'data/split_manifest.json').read_text())
fit_ids = set(manifest['remaining_train_ids']) - set(manifest['smoke_ids'])
assert not fit_ids.intersection(manifest['confirmation_ids'])
train = [r for r in load('claim', 'train') if r['meta']['id'] in fit_ids]
assert len(train) == len(fit_ids)
counts = Counter(r['label'] for r in train)
label = sorted(counts, key=lambda x: (-counts[x], x))[0]
result = {'fit_split': 'remaining Train excluding confirmation and smoke', 'fit_n': len(train), 'fit_counts': dict(counts), 'selected_constant_label': label, 'posthoc_diagnostic': True, 'model_calls': 0, 'cohorts': {}}
sel = json.loads((S / 'configs/selection_lock.json').read_text())
for sp in ['dev', 'confirmation']:
    parents = read_jsonl(S / f'data/common_{sp}.jsonl')
    pred = [{'parent_id': r['parent_id'], 'example_id': r['parent_id'], 'gold_label': r['gold_label'], 'prediction': label, 'split': sp, 'model_calls': 0, 'input_tokens': 0, 'output_tokens': 0, 'cache_keys': []} for r in parents]
    result['cohorts'][sp] = a.metric(pred)
    direct = {r['parent_id']: r for r in read_jsonl(S / f'results/raw/D1_{sel["common_condition"]}_{sel["best_individual"]}_{sp}.jsonl')}
    base = [r for r in direct.values() if r['gold_label'] == 'supported' and r['prediction'] == 'supported']
    regress = {}
    for name in [f'C_plurality_{sp}', f'D2_{sel["common_condition"]}_{sel["best_individual"]}_{sp}']:
        other = {r['parent_id']: r for r in read_jsonl(S / f'results/raw/{name}.jsonl')}
        ids = [r['parent_id'] for r in base if other[r['parent_id']]['prediction'] != 'supported']
        regress[name] = {'baseline_correct_supported': len(base), 'all_regressions': len(ids), 'valid_label_downgrades': sum(other[i]['prediction'] is not None for i in ids), 'invalid_outputs': sum(other[i]['prediction'] is None for i in ids), 'rate': len(ids)/len(base) if base else None, 'parent_ids': ids}
    result['cohorts'][sp]['supported_claim_regressions'] = regress
write_json(S / 'results/metrics/descriptive_baselines.json', result)
print(json.dumps(result, indent=2))

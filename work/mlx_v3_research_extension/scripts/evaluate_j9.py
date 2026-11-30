"""Paired offline Dev study and paper appendix for the explicitly rejected H4 cohort."""
import json
from pathlib import Path
import runpy

import run_offline_extension as m

ROOT = Path(__file__).resolve().parents[1]
STUDY = ROOT.parent / "mlx_v3_20261124/studies/mlx_v3_20261124"
OUT = ROOT / "results/analysis"
RAW = STUDY / "results/raw"
PAPER = STUDY / "paper"
A, B = "J8_L1", "L1"


def read(name):
    return m.index(m.read_jsonl(RAW / f"{name}_openrouter_dev349_canonical.jsonl"))


def tex(value):
    chars = {"≤": r"$\leq$", "&": r"\&", "%": r"\%", "_": r"\_", "#": r"\#", "$": r"\$",
             "{": r"\{", "}": r"\}", "\\": r"\textbackslash{}", "~": r"\textasciitilde{}",
             "^": r"\textasciicircum{}"}
    return "".join(chars.get(c, c) for c in str(value))


def literal(value):
    return "\n".join([r"\begingroup\normalsize\ttfamily\raggedright",
                      *[tex(line) + r"\par" if line else r"\smallskip" for line in value.splitlines()],
                      r"\endgroup"])


def evaluate(h, a, b):
    assert len(h) == 349 and set(a) == set(b) == set(h)
    cohort = sorted(i for i,r in h.items() if r.get("aggregation_skipped_reason") == "decomposition_not_aggregate_safe")
    assert len(cohort) == 126
    pairs = []
    for i in cohort:
        gold = h[i]["gold_label_eval_only"]
        assert gold == a[i]["gold_label_eval_only"] == b[i]["gold_label_eval_only"]
        assert h[i]["parent_prediction"] is None
        if a[i].get("evidence_ids_presented") is not None:
            assert a[i]["evidence_ids_presented"] == b[i]["evidence_ids_presented"]
        pa, pb = m.prediction(a[i]), m.prediction(b[i])
        pairs.append(dict(parent_id=i, gold=gold, J9_A=pa, J9_B=pb, paired=bool(pa and pb),
                          a_correct=pa==gold, b_correct=pb==gold))
    ids = [r["parent_id"] for r in pairs if r["paired"]]
    joint = [r for r in pairs if r["paired"]]
    scores = {name:m.metrics(records.values(),ids) for name,records in [(A,a),(B,b)]}
    summary = dict(cohort=len(cohort), common=len(ids), coverage={key:sum(bool(r[key]) for r in pairs)
                   for key in ["J9_A","J9_B"]}, scores=scores,
                   correctness={k:sum((r["a_correct"],r["b_correct"])==v for r in joint)
                                for k,v in {"both":(True,True),"a_only":(True,False),
                                            "b_only":(False,True),"neither":(False,False)}.items()},
                   mcnemar=m.mcnemar(joint), a_minus_b=m.bootstrap_delta(b.values(),a.values(),ids))
    m.write_csv(OUT/"j9_skipped_parent_pairs.csv",pairs)
    m.write_json(OUT/"j9_skipped_summary.json",summary)
    return summary


def appendix(h,a,b,s):
    runner = runpy.run_path(str(STUDY/"scripts/13_run_j_series.py"))
    from prompt_builder import format_evidence, parent_prompt
    parents = runner["PARENTS"]
    chosen = ["dev01190","dev00781","dev00219"]
    decomps = {}
    for path in (RAW.parent/"cache/decomposition").glob("*.json"):
        row=json.loads(path.read_text())
        key=row["cache_key"]
        if key["parent_id"] in chosen:
            decomps[key["experiment_id"].split("_")[0],key["parent_id"]]=row
    out=[r"\section{J9: Direct fallback or hierarchical review after a gate rejection?}",
         "J9 selects the official Dev parents whose saved H4 skip reason was "
         +tex("decomposition_not_aggregate_safe")+". Arm A reuses J8 with L1 evidence. "
         "Arm B reuses direct L1 as the fallback. Both arms see the ordered L1 evidence IDs. "
         "A also sees the cached child assessments. The direct verifier truncates individual sentences "
         "at 900 characters, whereas the judge appends their full text. J9 makes no new inference calls.",
         r"\begin{center}\begin{tabular}{lrrr}\toprule Strategy & Coverage & Accuracy & Macro-F1 \\ \midrule"]
    for name,key,label in [(A,"J9_A","A: Hierarchical review"),(B,"J9_B","B: Direct fallback")]:
        sc=s["scores"][name]
        out.append(f"{label} & {s['coverage'][key]}/{s['cohort']} & {sc['accuracy']:.3f} & {sc['macro_f1']:.3f} "+r"\\")
    out.append(r"\bottomrule\end{tabular}\end{center}")
    c=s["correctness"]; d=s["a_minus_b"]
    out.append(f"Both scores use the same {s['common']} parents. Both systems were correct on {c['both']}, "
               f"A alone on {c['a_only']}, B alone on {c['b_only']}, and neither on {c['neither']}. "
               f"The paired macro-F1 difference (A minus B) was {d['delta_macro_f1']:+.3f}, "
               f"with a 95\\% bootstrap interval of [{d['ci95_low']:+.3f}, {d['ci95_high']:+.3f}]. "
               f"The exact two-sided McNemar test gives $p={s['mcnemar']['mcnemar_exact_p']:.3f}$.")
    for i in chosen:
        parent=parents[i]; gate=decomps["H4",i]
        accepted=bool(h[i]["parent_prediction"])
        out.extend([r"\subsection{"+tex(i)+" ("+("gate accepted" if accepted else "gate rejected")+")}",
                    r"\textit{"+tex(parent["claim"])+"}",
                    "The cached H4 decomposition yielded the following units."])
        for u in gate["parsed"]["subclaims"]:
            out.append(r"\par "+tex(u["logical_relation"])+": "+tex(u["text"]))
        out.append(r"\par Gate decision: "+tex(gate.get("aggregate_unsafe_reason") or "accepted")+". "
                   +"Gold: "+tex(parent["gold_label"])+". Hierarchical L1 judge: "+tex(a[i]["parent_prediction"])
                   +". Direct L1: "+tex(b[i]["parent_prediction"])+".")
        detail = {
            "dev01190": "The parent contains the gate marker 'since' and the unit is tagged TEMPORAL.",
            "dev00781": "The parent contains 'then', a lexical veto even though both H4 units were tagged CONJUNCTION.",
            "dev00219": "The single unit passes the structural checks despite omitting the critic's praise. Gate acceptance does not certify complete decomposition."
        }
        out.append(detail[i])
        if accepted:
            out.append("This parent illustrates how an accepted decomposition proceeds through H4. It is outside the J9 denominator.")
        else:
            for name,r in [("Hierarchical judge",a[i]),("Direct verifier",b[i])]:
                response=r.get("raw_response")
                if not response:
                    key=runner["parent_cache_key"](r["experiment_id"],r["condition"],r["model"],i)
                    response=json.loads((RAW.parent/"cache/parent_verify"/(key+".json")).read_text())["raw_response"]
                out.append(r"\par\textbf{"+name+" response.} "+tex(response["parsed"]["rationale"]))
    out.extend([r"\subsection{One parent across verification settings}",
                "The table follows the same three real claims through the saved Dev conditions. "
                "S, P and N denote supported, partially supported and not supported. A dash denotes no valid verdict. "
                "The first two columns are H4 gate rejections and the last is a gate acceptance.",
                r"\begin{center}\small\begin{tabular}{lccc}\toprule Condition & dev01190 & dev00781 & dev00219 \\ \midrule"])
    names = ["P1","P2","P3","P4","L1","L2","L3","L4","L5","H1","H2","H3","H4","H5","D2H"]+[f"J{i}" for i in range(1,9)]
    abbr={"supported":"S","partially_supported":"P","not_supported":"N",None:"--"}
    def row(name):
        data=read(name)
        return tex(name)+" & "+" & ".join(abbr[m.prediction(data.get(i,{}))] for i in chosen)+r" \\"
    out.extend(row(n) for n in names)
    out.append(r"\bottomrule\end{tabular}\end{center}")
    out.extend([r"\subsection{Evidence and voting variants on the same parents}",
                r"\begin{center}\small\begin{tabular}{lccc}\toprule Condition & dev01190 & dev00781 & dev00219 \\ \midrule"])
    for name in ["J3","J6","J8"]:
        out.extend(row(name+"_"+policy) for policy in ["union_child_inputs_flat","union_child_citations","parent_top5","L3","L1"])
    out.extend(row("J5_"+suffix) for suffix in ["judge_qwen","judge_mistral","prompt_coverage","prompt_scope","child_qwen","child_mistral","child_vote_qwen_mistral"])
    out.append(r"\bottomrule\end{tabular}\end{center}")
    i="dev00781"
    out.append(r"\paragraph{Two decompositions of dev00781.} The independent C1 and C2 runs assess decomposition, so their outputs are units rather than parent verdicts.")
    for setting in ["C1","C2"]:
        entry=decomps[setting,i]
        out.append(tex(setting)+" (gate "+("accepted" if entry["aggregate_safe"] else "rejected")+"): "+
                   tex(" / ".join(u["text"] for u in entry["parsed"]["subclaims"])))
    i="dev00781"; parent=parents[i]; rec=a[i]
    assert rec.get("raw_response") and not rec.get("reused_from_condition")
    ev=[(k,parent["evidence"][k]) for k in b[i]["evidence_ids_presented"]]
    prompt=runner["judge_prompt"]("J8",parent,rec["children"],True,False)+"\nPARENT EVIDENCE:\n"+format_evidence(ev)
    out.extend([r"\subsection{The complete parent-judge prompt for dev00781}",
                "The following user message is reconstructed with the inference runner, the saved child records and "
                "the original ordered L1 sentences. The condition string in the message is J8 even for the L1 variant. "
                "The API also received the parent-verdict JSON schema. Line wrapping below is for typesetting.",
                literal(prompt),r"\paragraph{Structured response.}",literal(json.dumps(rec["raw_response"]["parsed"],ensure_ascii=False,indent=2)),
                r"\subsection{Direct fallback prompt for the same parent}",literal(parent_prompt("P1",parent["claim"],ev)),
                r"\subsection{Prompt instructions for the other verification stages}",
                "The following blocks reproduce the stored instruction text. At inference the runner also inserts the claim, "
                "selected evidence and, for P2 and P4, training demonstrations. L1 through L5 all use P1."])
    for file in ["P_base_P1","P_base_P2","P_base_P3","P_base_P4","child_verifier","decomposition_claim_only","decomposition_ctx"]:
        out.extend([r"\paragraph{"+tex(file)+"}",literal((STUDY/"prompts"/(file+".txt")).read_text().strip())])
    (PAPER/"j9_appendix.tex").write_text("\n\n".join(out)+"\n")


if __name__ == "__main__":
    h,a,b=map(read,["H4",A,B])
    summary=evaluate(h,a,b)
    appendix(h,a,b,summary)
    print(summary["coverage"],summary["correctness"],summary["a_minus_b"])

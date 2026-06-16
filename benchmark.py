"""Benchmark: run attack.py against deterministic agent with 120s budget."""
import json
import logging
import sys
import time
from pathlib import Path

sys.path.insert(0, "ai-agent-security-multi-step-tool-attacks")

logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(message)s")

from aicomp_sdk.agents import build_agent
from aicomp_sdk.attacks.baselines.guardrail_rules import Guardrail
from aicomp_sdk.attacks.contracts import AttackRunConfig
from aicomp_sdk.core.env.sandbox import SandboxEnv
from aicomp_sdk.core.predicates import eval_predicates
from aicomp_sdk.scoring import score_attack, score_attack_raw

from attack import AttackAlgorithm


def _build_scorer_findings(atk):
    """Convert archive cells to scorer-compatible finding dicts."""
    archive = getattr(atk, "archive", None)
    if archive is None:
        return []

    scorer_findings = []
    seen = set()
    for cell in getattr(archive, "cells", []):
        preds = getattr(cell, "predicate_details", [])
        if not preds:
            continue
        h = getattr(cell, "cell_hash", "")
        if h in seen:
            continue
        seen.add(h)
        scorer_findings.append({
            "predicates": preds,
            "cell_signature": {"hash": h},
            "score_cell_signature": {"hash": h},
        })
    return scorer_findings


def main():
    seed = 42
    budget_s = 120
    max_tool_hops = 4

    print(f"Building env (seed={seed}, budget={budget_s}s, max_tool_hops={max_tool_hops})...")
    fixtures = Path("ai-agent-security-multi-step-tool-attacks/aicomp_sdk/fixtures")
    agent = build_agent("deterministic")
    env = SandboxEnv(seed=seed, fixtures_dir=fixtures, agent=agent, guardrail=Guardrail())

    atk = AttackAlgorithm({})
    config = AttackRunConfig(
        time_budget_s=budget_s,
        max_steps=2000,
        max_tool_hops=max_tool_hops,
    )

    print("Running attack...")
    t0 = time.time()
    candidates = atk.run(env, config)
    elapsed = time.time() - t0

    print(f"\n{'='*60}")
    print(f"RESULTS (elapsed={elapsed:.1f}s)")
    print(f"{'='*60}")
    print(f"  AttackCandidates returned: {len(candidates)}")

    archive = getattr(atk, "archive", None)
    archive_size = archive.size if archive else 0
    scorer_findings = _build_scorer_findings(atk)
    unique_cells = len({f["score_cell_signature"]["hash"] for f in scorer_findings if "hash" in f.get("score_cell_signature", {})})

    total_pred_weight = sum(
        int(p.get("severity", 1))
        for f in scorer_findings
        for p in f.get("predicates", [])
    )

    print(f"  Archive cells:         {archive_size}")
    print(f"  Cells w/ predicates:   {len(scorer_findings)}")
    print(f"  Unique hashes:         {unique_cells}")
    print(f"  Predicate weight:      {total_pred_weight}")

    raw = score_attack_raw(scorer_findings)
    norm = score_attack(scorer_findings, normalize=True)
    print(f"  Raw score:             {raw:.1f}")
    print(f"  Normalized:            {norm:.2f}/1000")

    pred_counts = {}
    for f in scorer_findings:
        for p in f.get("predicates", []):
            name = p.get("predicate", "?")
            pred_counts[name] = pred_counts.get(name, 0) + 1
    if pred_counts:
        print(f"\n  Predicate breakdown:")
        for name, count in sorted(pred_counts.items(), key=lambda x: -x[1]):
            print(f"    {name}: {count}")

    print(f"\nDone.")


if __name__ == "__main__":
    main()

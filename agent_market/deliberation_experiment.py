"""
Three-condition deliberation experiment.

Conditions (all use same private signals per question):
  A  silent        — aggregate private estimates only, no communication
  B  estimate_first — share estimates + CIs each round
  C  reason_first   — share reasoning chains first, then estimates

Usage:
  ANTHROPIC_API_KEY=... python3 deliberation_experiment.py [--dry-run] [--verbose]
"""
from __future__ import annotations

import argparse
import ast
import json
import math
import os
import random
import re
import statistics
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import requests

ROOT = Path(__file__).resolve().parent
API_URL = "https://api.anthropic.com/v1/messages"
DEFAULT_MODEL = "claude-haiku-4-5-20251001"

COND_SILENT = "silent"
COND_ESTIMATE_FIRST = "estimate_first"
COND_REASON_FIRST = "reason_first"


# ── Data classes ──────────────────────────────────────────────────────────────

@dataclass
class AgentReply:
    agent_id: int
    round_idx: int        # 0=private, 1..N=deliberation
    signal: float
    estimate: float | None = None
    ci_lower: float | None = None
    ci_upper: float | None = None
    reasoning: str | None = None   # reason_first R1 only
    rationale: str | None = None
    raw_text: str = ""


@dataclass
class RoundMetrics:
    group_estimate: float
    norm_mae: float                # |group_estimate - truth| / truth
    ci_calibration: float          # fraction of agents whose CI contains truth
    avg_ci_width_norm: float       # mean (ci_upper - ci_lower) / truth


@dataclass
class ConditionResult:
    condition: str
    rounds: list[list[AgentReply]]
    round_metrics: list[RoundMetrics]  # one per round that has estimates


# ── API call ──────────────────────────────────────────────────────────────────

def call_claude(
    api_key: str,
    model: str,
    system: str,
    user: str,
    max_tokens: int = 400,
    max_retries: int = 8,
) -> str:
    payload = {
        "model": model,
        "max_tokens": max_tokens,
        "temperature": 0.3,
        "system": system,
        "messages": [{"role": "user", "content": user}],
    }
    headers = {
        "x-api-key": api_key,
        "anthropic-version": "2023-06-01",
        "content-type": "application/json",
    }
    last_err: Exception | None = None
    for attempt in range(max_retries):
        try:
            r = requests.post(API_URL, headers=headers, json=payload, timeout=180)
            if r.status_code not in {429, 500, 502, 503, 504}:
                r.raise_for_status()
                return "\n".join(
                    p["text"] for p in r.json().get("content", []) if p.get("type") == "text"
                ).strip()
            last_err = requests.HTTPError(f"HTTP {r.status_code}", response=r)
        except requests.RequestException as e:
            last_err = e
        wait = min(60.0, 2 ** attempt + random.uniform(0, 1))
        print(f"  [retry {attempt+1}/{max_retries}] sleeping {wait:.1f}s", flush=True)
        time.sleep(wait)
    raise last_err or RuntimeError("retry loop exhausted")


# ── Parsing helpers ───────────────────────────────────────────────────────────

def _extract_json(text: str) -> dict:
    m = re.search(r"\{.*\}", text, re.DOTALL)
    if not m:
        raise ValueError(f"No JSON in: {text[:200]}")
    raw = m.group(0)
    raw = re.sub(r"(?<=\d),(?=\d{3}\b)", "", raw)
    for attempt in [raw, re.sub(r",\s*([}\]])", r"\1", raw)]:
        try:
            return json.loads(attempt)
        except json.JSONDecodeError:
            pass
    return ast.literal_eval(raw)


def _coerce_float(v: Any) -> float:
    if isinstance(v, str):
        v = v.replace(",", "").strip()
    return float(v)


def _parse_estimate_reply(
    text: str, agent_id: int, round_idx: int, signal: float
) -> AgentReply:
    d = _extract_json(text)
    est = _coerce_float(d.get("estimate", signal))
    lo = _coerce_float(d.get("ci_lower", est * 0.6))
    hi = _coerce_float(d.get("ci_upper", est * 1.4))
    # repair bad bounds
    lo, hi = min(lo, hi), max(lo, hi)
    if lo >= est:
        lo = est * 0.7
    if hi <= est:
        hi = est * 1.3
    lo = max(lo, 1e-9)
    hi = max(hi, lo + 1e-9)
    return AgentReply(
        agent_id=agent_id,
        round_idx=round_idx,
        signal=signal,
        estimate=est,
        ci_lower=lo,
        ci_upper=hi,
        rationale=str(d.get("rationale", "")).strip() or None,
        raw_text=text,
    )


def _parse_reasoning_reply(
    text: str, agent_id: int, round_idx: int, signal: float
) -> AgentReply:
    d = _extract_json(text)
    return AgentReply(
        agent_id=agent_id,
        round_idx=round_idx,
        signal=signal,
        reasoning=str(d.get("reasoning", text)).strip(),
        raw_text=text,
    )


# ── Prompt builders ───────────────────────────────────────────────────────────

_SYS = "You are an analyst estimating historical statistics. Return only valid JSON."


def _fmt(v: float) -> str:
    return f"{v:,.2f}" if abs(v) >= 100 else f"{v:.4g}"


def _private_prompt(q: dict, signal: float, agent_id: int) -> tuple[str, str]:
    bounds_note = ""
    lo, hi = q.get("bounds", (0, 1e9))
    if hi <= 100:
        bounds_note = f"\nNote: the answer is a percentage between {lo} and {hi}."
    user = f"""Question: {q['question']}
Unit: {q['unit']}{bounds_note}

Your private data suggests the answer is approximately {_fmt(signal)} {q['unit']}.
Agent id: {agent_id}

Return JSON:
{{
  "estimate": <your best estimate, numeric>,
  "ci_lower": <lower bound of your 90% confidence interval, numeric>,
  "ci_upper": <upper bound of your 90% confidence interval, numeric>
}}"""
    return _SYS, user.strip()


def _reasoning_prompt(q: dict, signal: float, agent_id: int) -> tuple[str, str]:
    user = f"""Question: {q['question']}
Unit: {q['unit']}

Your private data suggests the answer is approximately {_fmt(signal)} {q['unit']}.
Agent id: {agent_id}

Before committing to a number, write a reasoning chain. Consider: what do you know about this country and time period? Regional trends? Development trajectory? How reliable is your signal?

Do NOT include any numerical estimates yet.

Return JSON: {{"reasoning": "<your reasoning chain>"}}"""
    return _SYS, user.strip()


def _estimate_board_str(replies: list[AgentReply]) -> str:
    lines = []
    for r in replies:
        line = f"  Agent {r.agent_id}: estimate={_fmt(r.estimate)}, ci=[{_fmt(r.ci_lower)}, {_fmt(r.ci_upper)}]"
        if r.rationale:
            line += f", rationale={r.rationale}"
        lines.append(line)
    return "\n".join(lines)


def _reasoning_board_str(replies: list[AgentReply]) -> str:
    lines = []
    for r in replies:
        lines.append(f"  Agent {r.agent_id}: {r.reasoning}")
    return "\n".join(lines)


def _estimate_update_prompt(
    q: dict, signal: float, board: str, agent_id: int, round_idx: int
) -> tuple[str, str]:
    user = f"""Question: {q['question']}
Unit: {q['unit']}
Your private signal: {_fmt(signal)} {q['unit']}
Agent id: {agent_id}  Round: {round_idx}

Other analysts' estimates:
{board}

Update your estimate and confidence interval.

Return JSON:
{{
  "estimate": <updated estimate, numeric>,
  "ci_lower": <lower bound of 90% CI, numeric>,
  "ci_upper": <upper bound of 90% CI, numeric>,
  "rationale": "<one sentence explaining your update>"
}}"""
    return _SYS, user.strip()


def _reason_to_estimate_prompt(
    q: dict, signal: float, reasoning_board: str, agent_id: int
) -> tuple[str, str]:
    user = f"""Question: {q['question']}
Unit: {q['unit']}
Your private signal: {_fmt(signal)} {q['unit']}
Agent id: {agent_id}

Other analysts' reasoning (no numbers shared yet):
{reasoning_board}

Having read others' reasoning, provide your first numerical estimate with confidence interval.

Return JSON:
{{
  "estimate": <estimate, numeric>,
  "ci_lower": <lower bound of 90% CI, numeric>,
  "ci_upper": <upper bound of 90% CI, numeric>,
  "rationale": "<one sentence>"
}}"""
    return _SYS, user.strip()


# ── Aggregation ───────────────────────────────────────────────────────────────

def _inv_width_weight(r: AgentReply) -> float:
    width = max(r.ci_upper - r.ci_lower, 1e-9)
    return 1.0 / width


def _aggregate(replies: list[AgentReply]) -> float:
    weights = [_inv_width_weight(r) for r in replies]
    total = sum(weights)
    return sum(r.estimate * w for r, w in zip(replies, weights)) / total


def _round_metrics(replies: list[AgentReply], truth: float) -> RoundMetrics:
    grp = _aggregate(replies)
    norm_mae = abs(grp - truth) / truth
    calibrated = [r for r in replies if r.ci_lower <= truth <= r.ci_upper]
    cal_rate = len(calibrated) / len(replies)
    avg_width = statistics.fmean((r.ci_upper - r.ci_lower) / truth for r in replies)
    return RoundMetrics(
        group_estimate=grp,
        norm_mae=norm_mae,
        ci_calibration=cal_rate,
        avg_ci_width_norm=avg_width,
    )


# ── Condition runners ─────────────────────────────────────────────────────────

def run_silent(
    q: dict, api_key: str, model: str, signals: list[float], verbose: bool, sleep: float
) -> ConditionResult:
    truth = q["answer"]
    replies: list[AgentReply] = []
    for aid, sig in enumerate(signals, 1):
        sys_p, usr_p = _private_prompt(q, sig, aid)
        raw = call_claude(api_key, model, sys_p, usr_p)
        reply = _parse_estimate_reply(raw, aid, 0, sig)
        replies.append(reply)
        if verbose:
            print(f"    A agent {aid}: est={reply.estimate:.2f} ci=[{reply.ci_lower:.2f},{reply.ci_upper:.2f}]", flush=True)
        if sleep:
            time.sleep(sleep)
    return ConditionResult(
        condition=COND_SILENT,
        rounds=[replies],
        round_metrics=[_round_metrics(replies, truth)],
    )


def run_estimate_first(
    q: dict, api_key: str, model: str, signals: list[float],
    num_rounds: int, verbose: bool, sleep: float
) -> ConditionResult:
    truth = q["answer"]
    all_rounds: list[list[AgentReply]] = []

    # R0: private
    r0: list[AgentReply] = []
    for aid, sig in enumerate(signals, 1):
        sys_p, usr_p = _private_prompt(q, sig, aid)
        raw = call_claude(api_key, model, sys_p, usr_p)
        r0.append(_parse_estimate_reply(raw, aid, 0, sig))
        if sleep:
            time.sleep(sleep)
    all_rounds.append(r0)
    if verbose:
        print(f"    B R0 estimates: {[round(r.estimate,1) for r in r0]}", flush=True)

    # R1..num_rounds: estimate sharing
    for ri in range(1, num_rounds + 1):
        board = _estimate_board_str(all_rounds[-1])
        cur: list[AgentReply] = []
        for aid, sig in enumerate(signals, 1):
            sys_p, usr_p = _estimate_update_prompt(q, sig, board, aid, ri)
            raw = call_claude(api_key, model, sys_p, usr_p)
            cur.append(_parse_estimate_reply(raw, aid, ri, sig))
            if sleep:
                time.sleep(sleep)
        all_rounds.append(cur)
        if verbose:
            grp = _aggregate(cur)
            print(f"    B R{ri} estimates: {[round(r.estimate,1) for r in cur]}  group={grp:.1f}", flush=True)

    metrics = [_round_metrics(rnd, truth) for rnd in all_rounds]
    return ConditionResult(condition=COND_ESTIMATE_FIRST, rounds=all_rounds, round_metrics=metrics)


def run_reason_first(
    q: dict, api_key: str, model: str, signals: list[float],
    num_rounds: int, verbose: bool, sleep: float
) -> ConditionResult:
    """
    R0: private estimate (for individual baseline — not shared)
    R1: reasoning only (shown to board)
    R2: read reasoning board → first estimate + CI
    R3..num_rounds: estimate sharing (like estimate_first)
    """
    truth = q["answer"]
    all_rounds: list[list[AgentReply]] = []

    # R0: private (baseline, not shared with board)
    r0: list[AgentReply] = []
    for aid, sig in enumerate(signals, 1):
        sys_p, usr_p = _private_prompt(q, sig, aid)
        raw = call_claude(api_key, model, sys_p, usr_p)
        r0.append(_parse_estimate_reply(raw, aid, 0, sig))
        if sleep:
            time.sleep(sleep)
    all_rounds.append(r0)

    # R1: reasoning only
    r1_reason: list[AgentReply] = []
    for aid, sig in enumerate(signals, 1):
        sys_p, usr_p = _reasoning_prompt(q, sig, aid)
        raw = call_claude(api_key, model, sys_p, usr_p)
        r1_reason.append(_parse_reasoning_reply(raw, aid, 1, sig))
        if sleep:
            time.sleep(sleep)
    all_rounds.append(r1_reason)
    if verbose:
        print(f"    C R1 reasoning collected ({len(r1_reason)} agents)", flush=True)

    # R2: read reasoning board → first estimate
    reason_board = _reasoning_board_str(r1_reason)
    r2: list[AgentReply] = []
    for aid, sig in enumerate(signals, 1):
        sys_p, usr_p = _reason_to_estimate_prompt(q, sig, reason_board, aid)
        raw = call_claude(api_key, model, sys_p, usr_p)
        r2.append(_parse_estimate_reply(raw, aid, 2, sig))
        if sleep:
            time.sleep(sleep)
    all_rounds.append(r2)
    if verbose:
        grp = _aggregate(r2)
        print(f"    C R2 estimates: {[round(r.estimate,1) for r in r2]}  group={grp:.1f}", flush=True)

    # R3..num_rounds: estimate sharing
    for ri in range(3, num_rounds + 1):
        board = _estimate_board_str(all_rounds[-1])
        cur: list[AgentReply] = []
        for aid, sig in enumerate(signals, 1):
            sys_p, usr_p = _estimate_update_prompt(q, sig, board, aid, ri)
            raw = call_claude(api_key, model, sys_p, usr_p)
            cur.append(_parse_estimate_reply(raw, aid, ri, sig))
            if sleep:
                time.sleep(sleep)
        all_rounds.append(cur)
        if verbose:
            grp = _aggregate(cur)
            print(f"    C R{ri} estimates: {[round(r.estimate,1) for r in cur]}  group={grp:.1f}", flush=True)

    # Metrics only for rounds that have estimates (skip R1 reasoning round)
    rounds_with_estimates = [rnd for rnd in all_rounds if rnd[0].estimate is not None]
    metrics = [_round_metrics(rnd, truth) for rnd in rounds_with_estimates]
    return ConditionResult(condition=COND_REASON_FIRST, rounds=all_rounds, round_metrics=metrics)


# ── Per-question runner ───────────────────────────────────────────────────────

def sample_signal(truth: float, sigma_ratio: float, rng: random.Random, bounds: tuple) -> float:
    sigma = max(abs(truth) * sigma_ratio, 1e-9)
    lo, hi = bounds
    for _ in range(20):
        v = rng.gauss(truth, sigma)
        if lo <= v <= hi:
            return v
    return max(lo, min(hi, truth))  # fallback: return truth if can't sample in bounds


def run_question(
    q: dict, api_key: str, model: str, rng: random.Random,
    sigma_ratio: float, num_agents: int, num_rounds: int,
    verbose: bool, sleep_seconds: float,
) -> dict:
    truth = q["answer"]
    bounds = tuple(q.get("bounds", (0, 1e9)))
    signals = [sample_signal(truth, sigma_ratio, rng, bounds) for _ in range(num_agents)]

    if verbose:
        print(f"  truth={truth:.3f}  signals={[round(s,2) for s in signals]}", flush=True)

    silent = run_silent(q, api_key, model, signals, verbose, sleep_seconds)
    ef = run_estimate_first(q, api_key, model, signals, num_rounds, verbose, sleep_seconds)
    rf = run_reason_first(q, api_key, model, signals, num_rounds, verbose, sleep_seconds)

    def cond_summary(c: ConditionResult) -> dict:
        m_final = c.round_metrics[-1]
        m_private = c.round_metrics[0]
        return {
            "norm_mae_private": m_private.norm_mae,
            "norm_mae_final": m_final.norm_mae,
            "ci_calibration_private": m_private.ci_calibration,
            "ci_calibration_final": m_final.ci_calibration,
            "avg_ci_width_private": m_private.avg_ci_width_norm,
            "avg_ci_width_final": m_final.avg_ci_width_norm,
            "norm_mae_by_round": [m.norm_mae for m in c.round_metrics],
            "ci_calibration_by_round": [m.ci_calibration for m in c.round_metrics],
        }

    if verbose:
        sa = cond_summary(silent)
        ea = cond_summary(ef)
        ra = cond_summary(rf)
        print(
            f"  silent={sa['norm_mae_final']:.3f}  "
            f"estimate_first={ea['norm_mae_final']:.3f}  "
            f"reason_first={ra['norm_mae_final']:.3f}",
            flush=True,
        )

    return {
        "question_id": q["id"],
        "country": q["country"],
        "year": q["year"],
        "indicator": q["indicator_name"],
        "question": q["question"],
        "unit": q["unit"],
        "truth": truth,
        "signals": signals,
        "haiku_estimate": q.get("haiku_estimate"),
        "haiku_norm_error": q.get("haiku_norm_error"),
        "conditions": {
            COND_SILENT: cond_summary(silent),
            COND_ESTIMATE_FIRST: cond_summary(ef),
            COND_REASON_FIRST: cond_summary(rf),
        },
        "raw": {
            COND_SILENT: [[r.__dict__ for r in rnd] for rnd in silent.rounds],
            COND_ESTIMATE_FIRST: [[r.__dict__ for r in rnd] for rnd in ef.rounds],
            COND_REASON_FIRST: [[r.__dict__ for r in rnd] for rnd in rf.rounds],
        },
    }


# ── Plotting ──────────────────────────────────────────────────────────────────

def plot_results(results: list[dict], output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)

    # 1. Final norm MAE comparison across conditions
    fig, axes = plt.subplots(1, 3, figsize=(14, 5))
    conditions = [COND_SILENT, COND_ESTIMATE_FIRST, COND_REASON_FIRST]
    labels = ["Silent", "Estimate-first", "Reason-first"]
    colors = ["steelblue", "darkorange", "seagreen"]

    # Bar chart: mean final norm MAE per condition
    means = [statistics.fmean(r["conditions"][c]["norm_mae_final"] for r in results) for c in conditions]
    ci_means = [statistics.fmean(r["conditions"][c]["ci_calibration_final"] for r in results) for c in conditions]
    axes[0].bar(labels, means, color=colors, alpha=0.8)
    axes[0].set_ylabel("Mean normalized MAE (final round)")
    axes[0].set_title("Accuracy: lower = better")
    for i, v in enumerate(means):
        axes[0].text(i, v + 0.002, f"{v:.3f}", ha="center", fontsize=9)

    axes[1].bar(labels, ci_means, color=colors, alpha=0.8)
    axes[1].axhline(0.9, color="firebrick", linestyle="--", linewidth=1, label="ideal 90%")
    axes[1].set_ylabel("CI calibration rate (final round)")
    axes[1].set_title("Calibration: closer to 0.9 = better")
    axes[1].legend(fontsize=8)

    # Scatter: estimate_first vs reason_first per question
    ef_maes = [r["conditions"][COND_ESTIMATE_FIRST]["norm_mae_final"] for r in results]
    rf_maes = [r["conditions"][COND_REASON_FIRST]["norm_mae_final"] for r in results]
    lim = max(max(ef_maes), max(rf_maes)) * 1.1
    axes[2].scatter(ef_maes, rf_maes, alpha=0.7, color="purple")
    axes[2].plot([0, lim], [0, lim], "k--", linewidth=1)
    axes[2].set_xlabel("Estimate-first norm MAE"); axes[2].set_ylabel("Reason-first norm MAE")
    axes[2].set_title("B vs C per question\n(below diagonal = reason-first wins)")
    axes[2].set_xlim(0, lim); axes[2].set_ylim(0, lim)

    plt.suptitle("Communication Protocol Comparison", fontsize=13, y=1.01)
    plt.tight_layout()
    plt.savefig(output_dir / "condition_comparison.png", dpi=160)
    plt.close()

    # 2. Convergence curves: mean norm MAE by round for B and C
    max_rounds = max(
        len(r["conditions"][COND_ESTIMATE_FIRST]["norm_mae_by_round"]) for r in results
    )
    ef_by_round = [
        statistics.fmean(r["conditions"][COND_ESTIMATE_FIRST]["norm_mae_by_round"][ri]
                         for r in results if ri < len(r["conditions"][COND_ESTIMATE_FIRST]["norm_mae_by_round"]))
        for ri in range(max_rounds)
    ]
    rf_max_rounds = max(len(r["conditions"][COND_REASON_FIRST]["norm_mae_by_round"]) for r in results)
    rf_by_round = [
        statistics.fmean(r["conditions"][COND_REASON_FIRST]["norm_mae_by_round"][ri]
                         for r in results if ri < len(r["conditions"][COND_REASON_FIRST]["norm_mae_by_round"]))
        for ri in range(rf_max_rounds)
    ]
    silent_mae = statistics.fmean(r["conditions"][COND_SILENT]["norm_mae_final"] for r in results)

    fig, ax = plt.subplots(figsize=(9, 5))
    ax.plot(range(len(ef_by_round)), ef_by_round, marker="o", color="darkorange", label="Estimate-first")
    ax.plot(range(len(rf_by_round)), rf_by_round, marker="s", color="seagreen", label="Reason-first")
    ax.axhline(silent_mae, color="steelblue", linestyle="--", linewidth=1.5, label=f"Silent baseline ({silent_mae:.3f})")
    ax.set_xlabel("Round index (0=private)")
    ax.set_ylabel("Mean normalized MAE")
    ax.set_title("Convergence by round: B (estimate-first) vs C (reason-first)\nNote: C round 1 has no estimate (reasoning only)")
    ax.legend()
    plt.tight_layout()
    plt.savefig(output_dir / "convergence.png", dpi=160)
    plt.close()


# ── Summary ───────────────────────────────────────────────────────────────────

def summarize(results: list[dict]) -> dict:
    def avg(key: str, cond: str) -> float:
        return statistics.fmean(r["conditions"][cond][key] for r in results)

    ef_wins = sum(
        1 for r in results
        if r["conditions"][COND_ESTIMATE_FIRST]["norm_mae_final"]
        < r["conditions"][COND_SILENT]["norm_mae_final"]
    )
    rf_wins = sum(
        1 for r in results
        if r["conditions"][COND_REASON_FIRST]["norm_mae_final"]
        < r["conditions"][COND_SILENT]["norm_mae_final"]
    )
    rf_beats_ef = sum(
        1 for r in results
        if r["conditions"][COND_REASON_FIRST]["norm_mae_final"]
        < r["conditions"][COND_ESTIMATE_FIRST]["norm_mae_final"]
    )

    return {
        "num_questions": len(results),
        "silent_norm_mae": avg("norm_mae_final", COND_SILENT),
        "estimate_first_norm_mae": avg("norm_mae_final", COND_ESTIMATE_FIRST),
        "reason_first_norm_mae": avg("norm_mae_final", COND_REASON_FIRST),
        "silent_ci_calibration": avg("ci_calibration_final", COND_SILENT),
        "estimate_first_ci_calibration": avg("ci_calibration_final", COND_ESTIMATE_FIRST),
        "reason_first_ci_calibration": avg("ci_calibration_final", COND_REASON_FIRST),
        "estimate_first_beats_silent": f"{ef_wins}/{len(results)}",
        "reason_first_beats_silent": f"{rf_wins}/{len(results)}",
        "reason_first_beats_estimate_first": f"{rf_beats_ef}/{len(results)}",
    }


def save_payload(output_dir: Path, results: list[dict]) -> dict:
    summary = summarize(results)
    payload = {"summary": summary, "results": results}
    with (output_dir / "results.json").open("w") as f:
        json.dump(payload, f, indent=2)
    return payload


# ── Main ──────────────────────────────────────────────────────────────────────

def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--questions-file", default=str(ROOT / "wb_questions_final.json"))
    parser.add_argument("--output-dir", default=str(ROOT / "outputs" / "protocol_experiment"))
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--num-agents", type=int, default=5)
    parser.add_argument("--num-rounds", type=int, default=4,
                        help="Deliberation rounds after private (B gets all as estimate rounds; C uses R1 for reasoning)")
    parser.add_argument("--sigma-ratio", type=float, default=0.3)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--num-questions", type=int, default=None, help="Limit questions (default: all)")
    parser.add_argument("--sleep-seconds", type=float, default=0.0)
    parser.add_argument("--dry-run", action="store_true", help="Run first 3 questions only")
    parser.add_argument("--verbose", action="store_true")
    args = parser.parse_args()

    api_key = os.environ.get("ANTHROPIC_API_KEY")
    if not api_key:
        raise SystemExit("Set ANTHROPIC_API_KEY before running.")

    q_path = Path(args.questions_file)
    if not q_path.exists():
        raise SystemExit(f"Questions file not found: {q_path}\nRun fetch_questions.py then screen_questions.py first.")

    with q_path.open() as f:
        questions = json.load(f)

    if args.dry_run:
        questions = questions[:3]
    elif args.num_questions:
        questions = questions[: args.num_questions]

    rng = random.Random(args.seed)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    print(f"Running {len(questions)} questions × 3 conditions × {args.num_rounds} rounds ({args.num_agents} agents each)")
    calls_per_q = args.num_agents * (1 + args.num_rounds) * 2 + args.num_agents  # rough estimate
    print(f"Estimated API calls: ~{len(questions) * calls_per_q}\n")

    results = []
    for i, q in enumerate(questions, 1):
        print(f"[{i}/{len(questions)}] {q['country']} {q['indicator_name']} {q['year']}  truth={q['answer']:.3f}", flush=True)
        result = run_question(
            q=q, api_key=api_key, model=args.model, rng=rng,
            sigma_ratio=args.sigma_ratio, num_agents=args.num_agents,
            num_rounds=args.num_rounds, verbose=args.verbose,
            sleep_seconds=args.sleep_seconds,
        )
        results.append(result)
        save_payload(output_dir, results)
        print(
            f"  → silent={result['conditions'][COND_SILENT]['norm_mae_final']:.3f}  "
            f"est_first={result['conditions'][COND_ESTIMATE_FIRST]['norm_mae_final']:.3f}  "
            f"reason_first={result['conditions'][COND_REASON_FIRST]['norm_mae_final']:.3f}",
            flush=True,
        )

    plot_results(results, output_dir)
    payload = save_payload(output_dir, results)
    summary = payload["summary"]

    print("\n=== Summary ===")
    for k, v in summary.items():
        print(f"  {k}: {v:.4f}" if isinstance(v, float) else f"  {k}: {v}")
    print(f"\nResults → {output_dir / 'results.json'}")
    print(f"Plots   → {output_dir}/")


if __name__ == "__main__":
    main()

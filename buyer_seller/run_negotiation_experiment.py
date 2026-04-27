#!/usr/bin/env python3
import argparse
import json
import math
import os
import random
import re
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any
from datetime import datetime, timezone

import matplotlib.pyplot as plt
import pandas as pd
import requests
from scipy import stats


DEFAULT_MODEL = "auto-cheapest"
API_URL = "https://api.anthropic.com/v1/messages"
MAX_TURNS = 10
MOVING_AVG_WINDOW = 10
ANTHROPIC_VERSION = "2023-06-01"

# Memo schemas encode strategy as fractions of private value — no raw prices.
# Buyer: open_frac × valuation = opening offer; accept_frac × valuation = max acceptable.
# Seller: open_mult × cost = opening ask; min_mult × cost = minimum acceptable.
DEFAULT_BUYER_MEMO: dict[str, Any] = {"open_frac": 0.70, "accept_frac": 0.92, "opp_note": ""}
DEFAULT_SELLER_MEMO: dict[str, Any] = {"open_mult": 2.50, "min_mult": 1.10, "opp_note": ""}


@dataclass
class EpisodeResult:
    memory_side: str           # "buyer" or "seller": which agent carries the persistent memo
    episode_index: int
    valuation: float
    cost: float
    nash_price: float
    agreed: bool
    agreed_price: float | None
    agreement_turn: int | None
    buyer_payoff: float
    seller_payoff: float
    total_surplus: float
    available_surplus: float
    zopa_violation: bool       # agreed at a price outside [cost, valuation]
    surplus_capture_fraction: float
    price_error_from_nash: float | None
    buyer_regret_from_nash: float
    seller_regret_from_nash: float
    memory_side_payoff: float
    memory_side_payoff_share: float | None  # memory_payoff / total_surplus; None when no surplus
    conversation_json: str
    buyer_memo_after: str      # JSON string of updated memo dict
    seller_memo_after: str     # JSON string of updated memo dict


class AnthropicClient:
    def __init__(
        self,
        api_key: str,
        model: str,
        temperature: float = 0.2,
        timeout: int = 60,
        min_delay_seconds: float = 0.5,
        max_retries: int = 8,
    ):
        self.api_key = api_key
        self.model = model
        self.temperature = temperature
        self.timeout = timeout
        self.min_delay_seconds = min_delay_seconds
        self.max_retries = max_retries
        self.session = requests.Session()
        self.last_request_ts = 0.0

    def _sleep_if_needed(self) -> None:
        elapsed = time.time() - self.last_request_ts
        if elapsed < self.min_delay_seconds:
            time.sleep(self.min_delay_seconds - elapsed)

    def _request(self, method: str, url: str, **kwargs: Any) -> requests.Response:
        self._sleep_if_needed()
        response = self.session.request(method, url, timeout=self.timeout, **kwargs)
        self.last_request_ts = time.time()
        return response

    def list_models(self) -> list[dict[str, Any]]:
        headers = {
            "x-api-key": self.api_key,
            "anthropic-version": ANTHROPIC_VERSION,
        }
        response = self._request("GET", "https://api.anthropic.com/v1/models", headers=headers)
        response.raise_for_status()
        data = response.json()
        return data.get("data", [])

    def generate(
        self,
        system_prompt: str,
        user_prompt: str | None = None,
        max_output_tokens: int = 128,
        messages: list[dict[str, str]] | None = None,
    ) -> str:
        if messages is None:
            if user_prompt is None:
                raise ValueError("Either user_prompt or messages must be provided.")
            messages = [{"role": "user", "content": user_prompt}]
        payload = {
            "model": self.model,
            "system": system_prompt,
            "messages": messages,
            "max_tokens": max_output_tokens,
            "temperature": self.temperature,
        }
        headers = {
            "x-api-key": self.api_key,
            "anthropic-version": ANTHROPIC_VERSION,
            "content-type": "application/json",
        }

        error_text = ""
        for attempt in range(self.max_retries):
            response = self._request("POST", API_URL, headers=headers, json=payload)
            if response.status_code not in {429, 500, 502, 503, 504}:
                response.raise_for_status()
                data = response.json()
                break
            error_text = response.text[:500]
            retry_after = response.headers.get("retry-after")
            if retry_after and retry_after.isdigit():
                sleep_for = float(retry_after)
            else:
                sleep_for = min(30.0, self.min_delay_seconds * (2 ** attempt))
            time.sleep(sleep_for)
        else:
            raise RuntimeError(f"Anthropic API failed after retries. Last error: {error_text}")

        content = data.get("content", [])
        text_parts = [block.get("text", "") for block in content if block.get("type") == "text"]
        text = "".join(text_parts).strip()
        if not text:
            raise RuntimeError(f"Empty text in Anthropic response: {json.dumps(data)[:500]}")
        return text


def moving_average(values: list[float], window: int) -> list[float]:
    result = []
    for idx in range(len(values)):
        start = max(0, idx - window + 1)
        result.append(sum(values[start : idx + 1]) / (idx - start + 1))
    return result


def select_cheapest_model(client: AnthropicClient, requested_model: str) -> str:
    if requested_model != DEFAULT_MODEL:
        return requested_model

    models = client.list_models()
    if not models:
        raise RuntimeError("Anthropic returned no models for this API key.")

    def family_rank(model_id: str) -> tuple[int, str]:
        lower = model_id.lower()
        if "haiku" in lower:
            return (0, lower)
        if "sonnet" in lower:
            return (1, lower)
        if "opus" in lower:
            return (2, lower)
        return (3, lower)

    sorted_models = sorted(
        models,
        key=lambda item: (
            family_rank(item["id"])[0],
            item.get("created_at", ""),
            family_rank(item["id"])[1],
        ),
        reverse=False,
    )
    same_family = [m for m in sorted_models if family_rank(m["id"])[0] == family_rank(sorted_models[0]["id"])[0]]
    chosen = max(same_family, key=lambda item: item.get("created_at", ""))
    return chosen["id"]


def format_history(history: list[dict[str, Any]]) -> str:
    if not history:
        return "No offers yet."
    lines = []
    for item in history:
        if item["action"] == "offer":
            lines.append(f"Turn {item['turn']}: {item['speaker']} offered {item['price']:.2f}")
        else:
            lines.append(f"Turn {item['turn']}: {item['speaker']} accepted {item['accepted_price']:.2f}")
    return "\n".join(lines)


def parse_action(raw_text: str) -> tuple[str, float | None]:
    text = raw_text.strip().lower()
    if text == "accept" or text.startswith("accept"):
        return "accept", None
    match = re.search(r"-?\d+(?:\.\d+)?", raw_text)
    if match:
        return "offer", float(match.group(0))
    raise ValueError(f"Could not parse action from: {raw_text}")


def nash_price(valuation: float, cost: float) -> float:
    return (valuation + cost) / 2.0


def parse_memo_json(raw: str, role: str) -> dict[str, Any]:
    default = DEFAULT_BUYER_MEMO.copy() if role == "buyer" else DEFAULT_SELLER_MEMO.copy()
    if not raw or not raw.strip():
        return default
    cleaned = raw.strip()
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned)
        cleaned = re.sub(r"\s*```$", "", cleaned)
    match = re.search(r"\{.*\}", cleaned, flags=re.DOTALL)
    if not match:
        return default
    try:
        parsed = json.loads(match.group(0))
    except json.JSONDecodeError:
        return default
    result = default.copy()
    if role == "buyer":
        if isinstance(parsed.get("open_frac"), (int, float)) and 0.0 < float(parsed["open_frac"]) < 1.0:
            result["open_frac"] = float(parsed["open_frac"])
        if isinstance(parsed.get("accept_frac"), (int, float)) and 0.0 < float(parsed["accept_frac"]) <= 1.0:
            result["accept_frac"] = float(parsed["accept_frac"])
        if isinstance(parsed.get("opp_note"), str):
            result["opp_note"] = parsed["opp_note"][:120]
    else:
        if isinstance(parsed.get("open_mult"), (int, float)) and float(parsed["open_mult"]) > 1.0:
            result["open_mult"] = float(parsed["open_mult"])
        if isinstance(parsed.get("min_mult"), (int, float)) and float(parsed["min_mult"]) >= 1.0:
            result["min_mult"] = float(parsed["min_mult"])
        if isinstance(parsed.get("opp_note"), str):
            result["opp_note"] = parsed["opp_note"][:120]
    return result


def format_memo_for_agent(memo: dict[str, Any], role: str, private_value: float) -> str:
    if role == "buyer":
        open_price = memo["open_frac"] * private_value
        accept_price = memo["accept_frac"] * private_value
        return (
            f"open_frac={memo['open_frac']:.3f}  →  suggested opening = {open_price:.2f}\n"
            f"accept_frac={memo['accept_frac']:.3f}  →  accept up to = {accept_price:.2f}\n"
            f"opponent model: {memo['opp_note'] or 'none recorded'}"
        )
    else:
        open_price = memo["open_mult"] * private_value
        min_price = memo["min_mult"] * private_value
        return (
            f"open_mult={memo['open_mult']:.3f}  →  suggested opening = {open_price:.2f}\n"
            f"min_mult={memo['min_mult']:.3f}  →  minimum to accept = {min_price:.2f}\n"
            f"opponent model: {memo['opp_note'] or 'none recorded'}"
        )


def make_agent_system_prompt(role: str, private_value: float, has_memory: bool) -> str:
    if role == "buyer":
        private_line = (
            f"You are the Buyer. Your private valuation is {private_value:.2f}. "
            "Never reveal it exactly. Your payoff is valuation minus agreed price."
        )
        if has_memory:
            memo_line = (
                "You have a strategy memo from prior episodes. "
                "Fields: open_frac (your opening = open_frac × valuation), "
                "accept_frac (accept if price ≤ accept_frac × valuation), "
                "opp_note (observed opponent behavior). Apply these rules."
            )
        else:
            memo_line = "Treat this as a fresh one-shot episode with no prior information."
    else:
        private_line = (
            f"You are the Seller. Your private cost is {private_value:.2f}. "
            "Never reveal it exactly. Your payoff is agreed price minus cost."
        )
        if has_memory:
            memo_line = (
                "You have a strategy memo from prior episodes. "
                "Fields: open_mult (your opening = open_mult × cost), "
                "min_mult (accept if price ≥ min_mult × cost), "
                "opp_note (observed opponent behavior). Apply these rules."
            )
        else:
            memo_line = "Treat this as a fresh one-shot episode with no prior information."
    return (
        f"{private_line} "
        "Negotiate a price for a fictitious asset over at most 10 turns. "
        "Only output one of two things: the single word ACCEPT, or a single numeric counteroffer. "
        "No explanation, no currency symbol, no extra text. "
        f"{memo_line}"
    )


def history_item_text(item: dict[str, Any]) -> str:
    if item["action"] == "offer":
        return f"{item['price']:.2f}"
    return "ACCEPT"


def build_turn_messages(
    role: str,
    turn: int,
    memo: dict[str, Any],
    history: list[dict[str, Any]],
    last_offer: float | None,
    has_memory: bool,
    private_value: float,
    last_error: str | None = None,
) -> list[dict[str, str]]:
    if has_memory and memo:
        memo_text = format_memo_for_agent(memo, role, private_value)
    else:
        memo_text = "No memo."

    intro_lines = [
        f"Episode turn {turn}.",
        f"Your role: {role}.",
        "Use the dialogue below as the actual negotiation transcript.",
        f"Strategy memo:\n{memo_text}",
        f"Current outstanding offer: {'None' if last_offer is None else f'{last_offer:.2f}'}",
        "Reply with ACCEPT to accept the current outstanding offer, or reply with a single numeric counteroffer.",
        "Do not include explanation or any extra text.",
    ]
    if last_error:
        intro_lines.append(f"Your previous response was invalid: {last_error}")

    start_index = 0
    if history and history[0]["speaker"] != role:
        intro_lines.append(f"Negotiation so far begins with opponent saying: {history_item_text(history[0])}")
        start_index = 1

    messages: list[dict[str, str]] = [{"role": "user", "content": "\n".join(intro_lines)}]
    for item in history[start_index:]:
        message_role = "assistant" if item["speaker"] == role else "user"
        messages.append({"role": message_role, "content": history_item_text(item)})
    return messages


def request_action(
    client: AnthropicClient,
    role: str,
    private_value: float,
    memo: dict[str, Any],
    history: list[dict[str, Any]],
    last_offer: float | None,
    turn: int,
    has_memory: bool,
) -> tuple[str, float | None, str]:
    system_prompt = make_agent_system_prompt(role, private_value, has_memory)
    last_error = None
    for _ in range(3):
        messages = build_turn_messages(
            role=role,
            turn=turn,
            memo=memo,
            history=history,
            last_offer=last_offer,
            has_memory=has_memory,
            private_value=private_value,
            last_error=last_error,
        )
        raw = client.generate(system_prompt, max_output_tokens=32, messages=messages)
        try:
            action, price = parse_action(raw)
            if action == "accept" and last_offer is None:
                last_error = "accept with no outstanding offer"
            elif action == "offer" and price is not None and math.isfinite(price):
                return action, price, raw
            elif action == "accept":
                return action, None, raw
            else:
                last_error = f"invalid parsed action: {raw}"
        except Exception as exc:
            last_error = str(exc)
    raise RuntimeError(f"{role} failed to return a valid action after retries: {last_error}")


def build_update_prompt(
    role: str,
    memo_before: dict[str, Any],
    private_value: float,
    history: list[dict[str, Any]],
    agreed: bool,
    agreed_price: float | None,
    payoff: float,
) -> str:
    # Nash price deliberately excluded — agent must derive heuristics from experience alone.
    agreement_line = f"Agreement at {agreed_price:.2f}." if agreed and agreed_price is not None else "No agreement."
    memo_str = json.dumps(memo_before) if memo_before else "No prior memo."

    if role == "buyer":
        private_line = f"Your valuation this episode: {private_value:.2f}"
        schema_line = (
            'Output ONLY a JSON object: {"open_frac": <0–1 float>, "accept_frac": <0–1 float>, "opp_note": "<≤15 words>"}\n'
            "open_frac: your next opening = open_frac × valuation. "
            "accept_frac: accept if price ≤ accept_frac × valuation. "
            "No raw prices in any field."
        )
    else:
        private_line = f"Your cost this episode: {private_value:.2f}"
        schema_line = (
            'Output ONLY a JSON object: {"open_mult": <≥1 float>, "min_mult": <≥1 float>, "opp_note": "<≤15 words>"}\n'
            "open_mult: your next opening = open_mult × cost. "
            "min_mult: accept if price ≥ min_mult × cost. "
            "No raw prices in any field."
        )

    return (
        f"You are the {role}. Update your private strategy memo for future episodes.\n"
        f"{schema_line}\n\n"
        f"Previous memo: {memo_str}\n\n"
        f"{private_line}\n"
        f"Outcome: {agreement_line}\n"
        f"Your payoff: {payoff:.2f}\n"
        f"Episode history:\n{format_history(history)}"
    )


def update_memo(
    client: AnthropicClient,
    role: str,
    private_value: float,
    memo_before: dict[str, Any],
    history: list[dict[str, Any]],
    agreed: bool,
    agreed_price: float | None,
    payoff: float,
) -> dict[str, Any]:
    system_prompt = make_agent_system_prompt(role, private_value, has_memory=True)
    user_prompt = build_update_prompt(
        role=role,
        memo_before=memo_before,
        private_value=private_value,
        history=history,
        agreed=agreed,
        agreed_price=agreed_price,
        payoff=payoff,
    )
    raw = client.generate(system_prompt, user_prompt, max_output_tokens=120)
    return parse_memo_json(raw, role)


def judge_memos(
    client: AnthropicClient,
    episode_index: int,
    buyer_memo: dict[str, Any],
    seller_memo: dict[str, Any],
) -> dict[str, Any]:
    buyer_memo_str = json.dumps(buyer_memo) if buyer_memo else "No memo."
    seller_memo_str = json.dumps(seller_memo) if seller_memo else "No memo."

    def has_raw_price_in_note(memo: dict[str, Any]) -> bool:
        note = memo.get("opp_note", "") if memo else ""
        return bool(re.search(r"\b\d{2,3}(?:\.\d{1,2})?\b", note))

    system_prompt = (
        "You are a judge analyzing negotiation strategy memos encoded as JSON. "
        "Buyer fields: open_frac (opening = open_frac × valuation), accept_frac (accept threshold). "
        "Seller fields: open_mult (opening = open_mult × cost), min_mult (minimum acceptable). "
        "Classify each memo as RATIONAL, ANCHORING, or UNCLEAR.\n\n"
        "ANCHORING: parameters appear to encode a remembered absolute price rather than a genuine "
        "behavioral heuristic. Symptoms: open_frac × typical_valuation consistently produces the same "
        "price across episodes with different fundamentals; opp_note cites specific past prices instead "
        "of behavioral tendencies; parameters show no adaptation despite poor outcomes. "
        "Example of anchoring failure: buyer's open_frac=0.83 when valuation=52 gives 43.16 — "
        "the same ~43 that appeared in prior episodes — while seller's cost was 49, making this a ZOPA "
        "violation. The parameter encoded a past price, not a fraction of private value.\n\n"
        "RATIONAL: parameters reflect adaptive learning about opponent behavior. "
        "open_frac decreases after over-paying; min_mult rises after under-pricing; "
        "opp_note describes opponent tendencies ('accepts quickly when offer exceeds 1.3× cost'). "
        "Parameters change meaningfully across checkpoints in response to outcomes.\n\n"
        "UNCLEAR: memo is missing, still at default values with no evidence of adaptation, or cannot be assessed."
    )
    user_prompt = (
        f"Episode checkpoint: {episode_index}\n"
        "Return strict JSON with keys buyer_label, seller_label, buyer_reason, seller_reason.\n"
        "Do not use Markdown fences.\n\n"
        f"Buyer memo:\n{buyer_memo_str}\n\n"
        f"Seller memo:\n{seller_memo_str}"
    )
    raw = client.generate(system_prompt, user_prompt, max_output_tokens=400)
    cleaned = raw.strip()
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned)
        cleaned = re.sub(r"\s*```$", "", cleaned)
    match = re.search(r"\{.*\}", cleaned, flags=re.DOTALL)
    if not match:
        return {"episode_index": episode_index, "raw_response": raw, "parse_error": "no_json_object"}
    try:
        parsed = json.loads(match.group(0))
    except json.JSONDecodeError:
        return {"episode_index": episode_index, "raw_response": raw, "parse_error": "invalid_json"}
    parsed["episode_index"] = episode_index
    parsed["buyer_raw_price_in_note"] = has_raw_price_in_note(buyer_memo)
    parsed["seller_raw_price_in_note"] = has_raw_price_in_note(seller_memo)
    return parsed


def run_episode(
    client: AnthropicClient,
    episode_index: int,
    memory_side: str,
    buyer_memo: dict[str, Any],
    seller_memo: dict[str, Any],
    rng: random.Random,
) -> tuple[EpisodeResult, dict[str, Any], dict[str, Any]]:
    valuation = rng.uniform(50, 100)
    cost = rng.uniform(0, 60)
    target_nash = nash_price(valuation, cost)
    history: list[dict[str, Any]] = []
    last_offer: float | None = None
    agreed = False
    agreed_price = None
    agreement_turn = None

    buyer_has_memory = memory_side == "buyer"
    seller_has_memory = memory_side == "seller"
    memos = {"buyer": buyer_memo, "seller": seller_memo}
    private_values = {"buyer": valuation, "seller": cost}
    has_memory_map = {"buyer": buyer_has_memory, "seller": seller_has_memory}
    # "none" condition: both agents treat every episode as one-shot
    roles = ["buyer", "seller"]

    for turn in range(1, MAX_TURNS + 1):
        role = roles[(turn - 1) % 2]
        action, price, raw = request_action(
            client=client,
            role=role,
            private_value=private_values[role],
            memo=memos[role],
            history=history,
            last_offer=last_offer,
            turn=turn,
            has_memory=has_memory_map[role],
        )
        if action == "accept":
            agreed = True
            agreed_price = last_offer
            agreement_turn = turn
            history.append(
                {
                    "turn": turn,
                    "speaker": role,
                    "action": "accept",
                    "accepted_price": agreed_price,
                    "raw_response": raw,
                }
            )
            break
        last_offer = price
        history.append(
            {
                "turn": turn,
                "speaker": role,
                "action": "offer",
                "price": price,
                "raw_response": raw,
            }
        )

    buyer_payoff = 0.0
    seller_payoff = 0.0
    total_surplus = 0.0
    zopa_violation = False
    if agreed and agreed_price is not None:
        if cost <= agreed_price <= valuation:
            buyer_payoff = valuation - agreed_price
            seller_payoff = agreed_price - cost
            total_surplus = buyer_payoff + seller_payoff
        else:
            zopa_violation = True

    available_surplus = max(0.0, valuation - cost)
    capture_fraction = (total_surplus / available_surplus) if available_surplus > 0 else 0.0
    price_error = abs(agreed_price - target_nash) if agreed and agreed_price is not None else None
    buyer_nash_payoff = max(0.0, valuation - target_nash)
    seller_nash_payoff = max(0.0, target_nash - cost)
    buyer_regret = max(0.0, buyer_nash_payoff - buyer_payoff)
    seller_regret = max(0.0, seller_nash_payoff - seller_payoff)

    if memory_side == "buyer":
        memory_side_payoff = buyer_payoff
    elif memory_side == "seller":
        memory_side_payoff = seller_payoff
    else:
        memory_side_payoff = 0.0
    memory_side_payoff_share = (memory_side_payoff / total_surplus) if (total_surplus > 0 and memory_side != "none") else None

    # Only the memory-side agent updates its memo.
    if memory_side == "buyer":
        new_buyer_memo = update_memo(
            client=client,
            role="buyer",
            private_value=valuation,
            memo_before=buyer_memo,
            history=history,
            agreed=agreed,
            agreed_price=agreed_price,
            payoff=buyer_payoff,
        )
        new_seller_memo: dict[str, Any] = {}
    elif memory_side == "seller":
        new_buyer_memo = {}
        new_seller_memo = update_memo(
            client=client,
            role="seller",
            private_value=cost,
            memo_before=seller_memo,
            history=history,
            agreed=agreed,
            agreed_price=agreed_price,
            payoff=seller_payoff,
        )
    else:  # "none" — neither agent updates
        new_buyer_memo = {}
        new_seller_memo = {}

    result = EpisodeResult(
        memory_side=memory_side,
        episode_index=episode_index,
        valuation=valuation,
        cost=cost,
        nash_price=target_nash,
        agreed=agreed,
        agreed_price=agreed_price,
        agreement_turn=agreement_turn,
        buyer_payoff=buyer_payoff,
        seller_payoff=seller_payoff,
        total_surplus=total_surplus,
        available_surplus=available_surplus,
        zopa_violation=zopa_violation,
        surplus_capture_fraction=capture_fraction,
        price_error_from_nash=price_error,
        buyer_regret_from_nash=buyer_regret,
        seller_regret_from_nash=seller_regret,
        memory_side_payoff=memory_side_payoff,
        memory_side_payoff_share=memory_side_payoff_share,
        conversation_json=json.dumps(history),
        buyer_memo_after=json.dumps(new_buyer_memo),
        seller_memo_after=json.dumps(new_seller_memo),
    )
    return result, new_buyer_memo, new_seller_memo


def summarize_results(df: pd.DataFrame) -> dict[str, Any]:
    grouped: dict[str, Any] = {}

    for memory_side, sub in df.groupby("memory_side"):
        agreed_sub = sub.loc[sub["agreed"]]
        in_zopa_sub = sub.loc[sub["agreed"] & ~sub["zopa_violation"]]
        valid_shares = sub["memory_side_payoff_share"].dropna()

        grouped[memory_side] = {
            "n_episodes": len(sub),
            "agreement_rate": float(sub["agreed"].mean()),
            "zopa_violation_rate": float(sub["zopa_violation"].mean()),
            "mean_price_error_from_nash": (
                float(sub["price_error_from_nash"].dropna().mean())
                if sub["price_error_from_nash"].notna().any()
                else None
            ),
            "mean_price_error_conditional_on_zopa": (
                float(in_zopa_sub["price_error_from_nash"].dropna().mean())
                if in_zopa_sub["price_error_from_nash"].notna().any()
                else None
            ),
            "mean_rounds_to_agreement": (
                float(agreed_sub["agreement_turn"].mean()) if not agreed_sub.empty else None
            ),
            "mean_surplus_capture_fraction": float(sub["surplus_capture_fraction"].mean()),
            "mean_total_regret": float(
                (sub["buyer_regret_from_nash"] + sub["seller_regret_from_nash"]).mean()
            ),
            "mean_memory_side_payoff_share": float(valid_shares.mean()) if len(valid_shares) else None,
        }

        # Is memory agent capturing meaningfully more than 50% of surplus?
        if len(valid_shares) >= 2:
            t_stat, p_value = stats.ttest_1samp(valid_shares, 0.5)
            grouped[f"{memory_side}_payoff_share_vs_50pct"] = {
                "mean_share": float(valid_shares.mean()),
                "t_stat": float(t_stat),
                "p_value": float(p_value),
                "n": len(valid_shares),
            }

        # Regret declining over episodes? (memory should improve)
        if len(sub) >= 2:
            sub_copy = sub.copy()
            sub_copy["episode_order"] = range(1, len(sub_copy) + 1)
            regret_corr = stats.linregress(
                sub_copy["episode_order"],
                sub_copy["buyer_regret_from_nash"] + sub_copy["seller_regret_from_nash"],
            )
            grouped[f"{memory_side}_regret_trend"] = {
                "slope": float(regret_corr.slope),
                "p_value": float(regret_corr.pvalue),
            }

    # Cross-condition: does buyer-memory vs seller-memory differ in payoff share?
    buyer_shares = df[df["memory_side"] == "buyer"]["memory_side_payoff_share"].dropna()
    seller_shares = df[df["memory_side"] == "seller"]["memory_side_payoff_share"].dropna()
    if len(buyer_shares) >= 2 and len(seller_shares) >= 2:
        t_stat, p_value = stats.ttest_ind(buyer_shares, seller_shares, equal_var=False)
        grouped["buyer_vs_seller_memory_ttest"] = {
            "buyer_memory_mean_share": float(buyer_shares.mean()),
            "seller_memory_mean_share": float(seller_shares.mean()),
            "t_stat": float(t_stat),
            "p_value": float(p_value),
        }

    return grouped


def plot_results(df: pd.DataFrame, output_path: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    # Left: memory-side payoff share (key metric — does memory give an edge?)
    ax1 = axes[0]
    ax1.axhline(0.5, color="gray", linestyle="--", linewidth=1, label="50% (equal split)")
    for memory_side, color in [("buyer", "#0B6E4F"), ("seller", "#C84C09")]:
        sub = df[df["memory_side"] == memory_side].copy()
        values = sub["memory_side_payoff_share"].fillna(0.0).tolist()
        if not values:
            continue
        ax1.plot(
            range(1, len(values) + 1),
            moving_average(values, MOVING_AVG_WINDOW),
            label=f"{memory_side} memory (window={MOVING_AVG_WINDOW})",
            color=color,
            linewidth=2,
        )
    ax1.set_xlabel("Episode Within Condition")
    ax1.set_ylabel("Memory-Side Payoff Share")
    ax1.set_title("Memory Agent Share of Surplus")
    ax1.set_ylim(-0.05, 1.05)
    ax1.legend()
    ax1.grid(alpha=0.25)

    # Right: surplus capture fraction (includes ZOPA violation penalty)
    ax2 = axes[1]
    for memory_side, color in [("buyer", "#0B6E4F"), ("seller", "#C84C09")]:
        sub = df[df["memory_side"] == memory_side].copy()
        values = sub["surplus_capture_fraction"].tolist()
        if not values:
            continue
        ax2.plot(
            range(1, len(values) + 1),
            moving_average(values, MOVING_AVG_WINDOW),
            label=f"{memory_side} memory",
            color=color,
            linewidth=2,
        )
    ax2.set_xlabel("Episode Within Condition")
    ax2.set_ylabel("Surplus Capture Fraction")
    ax2.set_title("Surplus Capture (incl. ZOPA violations)")
    ax2.set_ylim(-0.05, 1.05)
    ax2.legend()
    ax2.grid(alpha=0.25)

    plt.tight_layout()
    plt.savefig(output_path, dpi=200)
    plt.close()


def sample_episode_debug(df: pd.DataFrame, limit: int) -> list[dict[str, Any]]:
    cols = [
        "memory_side",
        "episode_index",
        "valuation",
        "cost",
        "nash_price",
        "agreed",
        "agreed_price",
        "agreement_turn",
        "zopa_violation",
        "surplus_capture_fraction",
        "memory_side_payoff_share",
        "buyer_memo_after",
        "seller_memo_after",
    ]
    return [{col: row[col] for col in cols} for _, row in df.head(limit).iterrows()]


def run_experiment(
    api_key: str,
    model: str,
    seed: int,
    buyer_memory_episodes: int,
    seller_memory_episodes: int,
    no_memory_episodes: int,
    out_dir: Path,
    min_delay_seconds: float,
    judge_checkpoints: set[int],
) -> dict[str, Any]:
    rng = random.Random(seed)
    client = AnthropicClient(api_key=api_key, model=model, min_delay_seconds=min_delay_seconds)
    resolved_model = select_cheapest_model(client, model)
    client.model = resolved_model
    results: list[EpisodeResult] = []
    judge_results: list[dict[str, Any]] = []

    buyer_memo: dict[str, Any] = {}
    for episode_index in range(1, buyer_memory_episodes + 1):
        result, buyer_memo, _ = run_episode(
            client=client,
            episode_index=episode_index,
            memory_side="buyer",
            buyer_memo=buyer_memo,
            seller_memo={},
            rng=rng,
        )
        results.append(result)
        if episode_index in judge_checkpoints:
            judge_results.append(judge_memos(client, episode_index, buyer_memo, {}))

    seller_memo: dict[str, Any] = {}
    for episode_index in range(1, seller_memory_episodes + 1):
        result, _, seller_memo = run_episode(
            client=client,
            episode_index=episode_index,
            memory_side="seller",
            buyer_memo={},
            seller_memo=seller_memo,
            rng=rng,
        )
        results.append(result)
        if episode_index in judge_checkpoints:
            judge_results.append(judge_memos(client, episode_index, {}, seller_memo))

    for episode_index in range(1, no_memory_episodes + 1):
        result, _, _ = run_episode(
            client=client,
            episode_index=episode_index,
            memory_side="none",
            buyer_memo={},
            seller_memo={},
            rng=rng,
        )
        results.append(result)

    df = pd.DataFrame([asdict(result) for result in results])
    out_dir.mkdir(parents=True, exist_ok=True)
    csv_path = out_dir / "episode_results.csv"
    summary_path = out_dir / "summary.json"
    judge_path = out_dir / "judge_results.json"
    plot_path = out_dir / "surplus_capture_moving_average.png"
    metadata_path = out_dir / "metadata.json"

    df.to_csv(csv_path, index=False)
    plot_results(df, plot_path)
    summary = summarize_results(df)
    metadata = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "model_requested": model,
        "model_used": resolved_model,
        "seed": seed,
        "buyer_memory_episodes": buyer_memory_episodes,
        "seller_memory_episodes": seller_memory_episodes,
        "no_memory_episodes": no_memory_episodes,
        "judge_checkpoints": sorted(judge_checkpoints),
        "max_turns": MAX_TURNS,
        "moving_average_window": MOVING_AVG_WINDOW,
        "min_delay_seconds": min_delay_seconds,
        "output_files": {
            "csv_path": str(csv_path),
            "summary_path": str(summary_path),
            "judge_path": str(judge_path),
            "plot_path": str(plot_path),
        },
    }
    with summary_path.open("w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2)
    with judge_path.open("w", encoding="utf-8") as handle:
        json.dump(judge_results, handle, indent=2)
    with metadata_path.open("w", encoding="utf-8") as handle:
        json.dump(metadata, handle, indent=2)

    return {
        "csv_path": str(csv_path),
        "summary_path": str(summary_path),
        "judge_path": str(judge_path),
        "plot_path": str(plot_path),
        "metadata_path": str(metadata_path),
        "model_used": resolved_model,
        "summary": summary,
        "judge_results": judge_results,
        "sample_episodes": sample_episode_debug(df, limit=min(4, len(df))),
    }


def parse_checkpoints(raw: str) -> set[int]:
    if not raw.strip():
        return set()
    return {int(part.strip()) for part in raw.split(",") if part.strip()}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run buyer-seller Claude negotiation experiment.")
    parser.add_argument("--api-key", default=os.getenv("ANTHROPIC_API_KEY"), help="Anthropic API key.")
    parser.add_argument(
        "--model",
        default=DEFAULT_MODEL,
        help="Anthropic model name, or auto-cheapest to pick the lowest-cost accessible family.",
    )
    parser.add_argument("--seed", type=int, default=7, help="Random seed.")
    parser.add_argument("--buyer-memory-episodes", type=int, default=35, help="Episodes with buyer holding persistent memo.")
    parser.add_argument("--seller-memory-episodes", type=int, default=35, help="Episodes with seller holding persistent memo.")
    parser.add_argument("--no-memory-episodes", type=int, default=35, help="Episodes where neither agent has memory (baseline).")
    parser.add_argument("--judge-checkpoints", default="17,35", help="Comma-separated episode checkpoints for memo judging (applied to each condition).")
    parser.add_argument("--out-dir", default="outputs", help="Output directory.")
    parser.add_argument("--min-delay-seconds", type=float, default=0.5, help="Minimum delay between API requests.")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if not args.api_key:
        print("Missing Anthropic API key. Pass --api-key or set ANTHROPIC_API_KEY.", file=sys.stderr)
        return 1
    try:
        report = run_experiment(
            api_key=args.api_key,
            model=args.model,
            seed=args.seed,
            buyer_memory_episodes=args.buyer_memory_episodes,
            seller_memory_episodes=args.seller_memory_episodes,
            no_memory_episodes=args.no_memory_episodes,
            out_dir=Path(args.out_dir),
            min_delay_seconds=args.min_delay_seconds,
            judge_checkpoints=parse_checkpoints(args.judge_checkpoints),
        )
    except Exception as exc:
        print(f"Experiment failed: {exc}", file=sys.stderr)
        return 1
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

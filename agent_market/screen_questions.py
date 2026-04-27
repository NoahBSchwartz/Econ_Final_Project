"""
Screen raw WB questions by asking Haiku directly (no signal).
Questions where Haiku is >THRESHOLD off are "hard" — keep those.
Run after fetch_questions.py.

Usage: ANTHROPIC_API_KEY=... python3 screen_questions.py
Output: wb_questions_screened.json
"""
from __future__ import annotations
import json, os, re, time
import requests
from pathlib import Path

ROOT = Path(__file__).resolve().parent
API_URL = "https://api.anthropic.com/v1/messages"
MODEL = "claude-haiku-4-5-20251001"
HARD_THRESHOLD = 0.25  # keep questions where Haiku is >25% off truth
MAX_RETRIES = 4


def ask_haiku(api_key: str, question: str, unit: str) -> float | None:
    payload = {
        "model": MODEL,
        "max_tokens": 80,
        "temperature": 0.0,
        "messages": [{
            "role": "user",
            "content": (
                f"{question}\n\n"
                f"Return only JSON with one key: {{\"estimate\": <number in {unit}>}}"
            ),
        }],
    }
    headers = {
        "x-api-key": api_key,
        "anthropic-version": "2023-06-01",
        "content-type": "application/json",
    }
    for attempt in range(MAX_RETRIES):
        try:
            r = requests.post(API_URL, headers=headers, json=payload, timeout=30)
            if r.status_code in {429, 500, 502, 503, 504}:
                time.sleep(2 ** attempt)
                continue
            r.raise_for_status()
            text = r.json()["content"][0]["text"]
            m = re.search(r'"estimate"\s*:\s*([0-9.eE+\-]+)', text)
            return float(m.group(1)) if m else None
        except Exception:
            time.sleep(2 ** attempt)
    return None


def main() -> None:
    api_key = os.environ.get("ANTHROPIC_API_KEY")
    if not api_key:
        raise SystemExit("Set ANTHROPIC_API_KEY before running.")

    raw_path = ROOT / "wb_questions_raw.json"
    if not raw_path.exists():
        raise SystemExit(f"Not found: {raw_path}\nRun fetch_questions.py first.")

    with raw_path.open() as f:
        questions = json.load(f)

    print(f"Screening {len(questions)} questions (threshold: Haiku error > {HARD_THRESHOLD:.0%})...\n")

    screened: list[dict] = []
    for i, q in enumerate(questions, 1):
        est = ask_haiku(api_key, q["question"], q["unit"])
        if est is None:
            print(f"[{i:3}/{len(questions)}] PARSE FAIL — {q['country']} {q['indicator_name']} {q['year']}")
            continue

        truth = q["answer"]
        norm_err = abs(est - truth) / max(truth, 1e-9)
        q["haiku_estimate"] = round(est, 4)
        q["haiku_norm_error"] = round(norm_err, 4)
        hard = norm_err > HARD_THRESHOLD

        tag = "HARD" if hard else "easy"
        print(
            f"[{i:3}/{len(questions)}] {q['country']:12} {q['indicator_name']:35} {q['year']}"
            f"  truth={truth:10.3f}  haiku={est:10.3f}  err={norm_err:.2f}  {tag}"
        )

        if hard:
            screened.append(q)
        time.sleep(0.05)

    out = ROOT / "wb_questions_screened.json"
    with out.open("w") as f:
        json.dump(screened, f, indent=2)

    print(f"\nKept {len(screened)}/{len(questions)} hard questions → {out}")
    # breakdown by indicator
    from collections import Counter
    counts = Counter(q["indicator_name"] for q in screened)
    for name, n in counts.most_common():
        print(f"  {n:3}  {name}")


if __name__ == "__main__":
    main()

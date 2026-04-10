"""
inference.py  (repo root — required by openenv validate)
---------------------------------------------------------
Baseline inference script.  Runs an LLM agent (via OpenAI-compatible API)
against all three tasks and prints reproducible scores.

Credentials from environment variables:
  OPENAI_API_KEY   – required
  OPENAI_BASE_URL  – optional (default: https://api.openai.com/v1)
  MODEL_NAME       – optional (default: gpt-4o-mini)

Usage:
  export OPENAI_API_KEY=sk-...
  python inference.py
"""

from __future__ import annotations

import json
import os
import sys
import pathlib

# Allow importing from the project root
sys.path.insert(0, str(pathlib.Path(__file__).parent))

from env.email_env import EmailTriageEnv, EmailAction
from tasks.graders import grade

# ── Config ─────────────────────────────────────────────────────────────────────
API_KEY  = os.environ.get("OPENAI_API_KEY", "")
BASE_URL = os.environ.get("OPENAI_BASE_URL", "https://api.openai.com/v1")
MODEL    = os.environ.get("MODEL_NAME", "gpt-4o-mini")
SEED     = 42
TASKS    = ["easy_triage", "medium_triage", "hard_triage"]

SYSTEM_PROMPT = """You are an expert email triage assistant.
Given an email, classify it into exactly one priority level:
  - urgent  : requires immediate action (outages, security, executive requests)
  - normal  : standard work items, meetings, PRs, routine updates
  - low     : newsletters, FYI messages, social notifications

Respond ONLY with a JSON object like: {"priority": "urgent"}
"""


def classify_email(client, subject: str, sender: str, body: str) -> str:
    """Call the LLM and return a priority string."""
    user_msg = f"Subject: {subject}\nFrom: {sender}\n\n{body}"
    resp = client.chat.completions.create(
        model=MODEL,
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user",   "content": user_msg},
        ],
        temperature=0,
        response_format={"type": "json_object"},
    )
    content  = resp.choices[0].message.content or "{}"
    data     = json.loads(content)
    priority = data.get("priority", "normal").lower()
    return priority if priority in ("urgent", "normal", "low") else "normal"


def run_task(client, task_id: str) -> dict:
    """Run the full episode for one task and return the grade."""
    print(f"\n── Task: {task_id} ──")
    env = EmailTriageEnv(task_id=task_id, seed=SEED)
    obs = env.reset()

    while obs is not None:
        priority = classify_email(client, obs.subject, obs.sender, obs.body)
        result   = env.step(EmailAction(
            email_id=obs.email_id,
            priority=priority,
            mark_processed=True,
        ))
        print(f"  [{obs.email_id}] '{obs.subject[:45]}' → {priority} (reward={result.reward:.2f})")
        obs = result.observation

    grading = grade(task_id, env.state())
    print(f"  Score: {grading['score']:.3f}  Passed: {grading['passed']}")
    print(f"  {grading['reason']}")
    return grading


def main() -> None:
    if not API_KEY:
        print("ERROR: OPENAI_API_KEY is not set.")
        sys.exit(1)

    try:
        from openai import OpenAI
    except ImportError:
        print("openai package not installed.  Run: pip install openai")
        sys.exit(1)

    client = OpenAI(api_key=API_KEY, base_url=BASE_URL)
    print(f"Baseline — model={MODEL}  seed={SEED}")

    scores: dict[str, float] = {}
    for task_id in TASKS:
        scores[task_id] = run_task(client, task_id)["score"]

    print("\n══ Baseline Scores ══")
    for task_id, score in scores.items():
        print(f"  {task_id:20s}  {score:.3f}")
    print(f"  {'overall mean':20s}  {sum(scores.values()) / len(scores):.3f}")


if __name__ == "__main__":
    main()
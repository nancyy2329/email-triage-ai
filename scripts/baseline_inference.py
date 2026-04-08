"""
emailtriageenv/scripts/baseline_inference.py
---------------------------------------------
Baseline inference script.
Runs an LLM agent against all 3 tasks and prints reproducible scores.

Uses the OpenAI API client (compatible with any OpenAI-format endpoint).
Credentials read from env vars:
  OPENAI_API_KEY   – required
  OPENAI_BASE_URL  – optional, defaults to https://api.openai.com/v1
  MODEL_NAME       – optional, defaults to gpt-4o-mini

Usage:
  export OPENAI_API_KEY=sk-...
  python scripts/baseline_inference.py
"""

from __future__ import annotations

import json
import os
import sys
import pathlib

sys.path.insert(0, str(pathlib.Path(__file__).parent.parent))

from env.email_env import EmailTriageEnv, EmailAction
from tasks.graders import grade

try:
    from openai import OpenAI
except ImportError:
    print("openai package not installed. Run: pip install openai")
    sys.exit(1)

# ── Config ────────────────────────────────────────────────────────────────────
API_KEY = os.environ.get("OPENAI_API_KEY", "")
BASE_URL = os.environ.get("OPENAI_BASE_URL", "https://api.openai.com/v1")
MODEL = os.environ.get("MODEL_NAME", "gpt-4o-mini")
SEED = 42

TASKS = ["easy_triage", "medium_triage", "hard_triage"]

SYSTEM_PROMPT = """You are an expert email triage assistant.
Given an email, classify it into exactly one priority level:
  - urgent  : requires immediate action (outages, security, executive requests)
  - normal  : standard work items, meetings, PRs, routine updates
  - low     : newsletters, FYI messages, social notifications

Respond ONLY with a JSON object:
{"priority": "<urgent|normal|low>"}
"""


def classify_email(client: OpenAI, subject: str, sender: str, body: str) -> str:
    """Ask the LLM to classify the email and return the priority string."""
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
    content = resp.choices[0].message.content or "{}"
    data = json.loads(content)
    priority = data.get("priority", "normal").lower()
    if priority not in ("urgent", "normal", "low"):
        priority = "normal"
    return priority


def run_task(client: OpenAI, task_id: str) -> dict:
    """Run the agent on a single task and return the grade dict."""
    print(f"\n── Task: {task_id} ──")
    env = EmailTriageEnv(task_id=task_id, seed=SEED)
    obs = env.reset()

    while obs is not None:
        priority = classify_email(client, obs.subject, obs.sender, obs.body)
        action = EmailAction(email_id=obs.email_id, priority=priority, mark_processed=True)
        result = env.step(action)
        print(f"  [{obs.email_id}] '{obs.subject[:40]}' → {priority} (reward={result.reward:.2f})")
        obs = result.observation

    state = env.state()
    grading = grade(task_id, state)
    print(f"  Score: {grading['score']:.3f} | Passed: {grading['passed']}")
    print(f"  {grading['reason']}")
    return grading


def main():
    if not API_KEY:
        print("ERROR: OPENAI_API_KEY not set.")
        sys.exit(1)

    client = OpenAI(api_key=API_KEY, base_url=BASE_URL)
    print(f"Running baseline with model={MODEL}, seed={SEED}")

    all_scores = {}
    for task_id in TASKS:
        result = run_task(client, task_id)
        all_scores[task_id] = result["score"]

    print("\n══ Baseline Scores ══")
    for task_id, score in all_scores.items():
        print(f"  {task_id}: {score:.3f}")
    overall = sum(all_scores.values()) / len(all_scores)
    print(f"  Overall mean: {overall:.3f}")


if __name__ == "__main__":
    main()
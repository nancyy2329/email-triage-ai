
"""
emailtriageenv/env/email_env.py
--------------------------------
Core OpenEnv-compliant environment.

Implements the three required methods:
  step(action)  -> observation, reward, done, info
  reset()       -> observation
  state()       -> current full state dict

Observation, Action, and Reward are typed Pydantic models.
"""

from __future__ import annotations

import random
import uuid
from datetime import datetime, timedelta
from typing import List, Optional, Tuple

from pydantic import BaseModel

# ── Sample email corpus ──────────────────────────────────────────────────────

_EMAIL_CORPUS = [
    # Urgent
    {"subject": "URGENT: Server down in production", "sender": "ops@company.com",
     "body": "Production API is returning 500s. Need immediate fix.",
     "true_priority": "urgent"},
    {"subject": "Critical security vulnerability found", "sender": "security@company.com",
     "body": "CVE-2024-1234 affects our auth layer. Patch ASAP.",
     "true_priority": "urgent"},
    {"subject": "CEO asking for Q4 numbers NOW", "sender": "pa@company.com",
     "body": "The board meeting starts in 20 min. Please send the deck.",
     "true_priority": "urgent"},
    {"subject": "Payment gateway failure – revenue blocked", "sender": "payments@company.com",
     "body": "Stripe webhook errors since 14:00 UTC. Customers can't checkout.",
     "true_priority": "urgent"},
    {"subject": "Data breach alert – customer PII exposed", "sender": "infosec@company.com",
     "body": "Suspicious exfil detected. Incident response needed immediately.",
     "true_priority": "urgent"},
    # Normal
    {"subject": "Sprint planning tomorrow at 10 AM", "sender": "pm@company.com",
     "body": "Please come prepared with your estimates for the backlog items.",
     "true_priority": "normal"},
    {"subject": "PR review requested: feature/user-onboarding", "sender": "dev@company.com",
     "body": "Could you review my PR when you get a chance? No rush.",
     "true_priority": "normal"},
    {"subject": "Monthly expenses report due Friday", "sender": "finance@company.com",
     "body": "Please submit your expense reports by end of Friday.",
     "true_priority": "normal"},
    {"subject": "Team lunch next Wednesday", "sender": "hr@company.com",
     "body": "We're booking a restaurant for 12:30. Please RSVP.",
     "true_priority": "normal"},
    {"subject": "Updated vacation policy – please read", "sender": "hr@company.com",
     "body": "The new PTO policy is attached. Effective from next month.",
     "true_priority": "normal"},
    {"subject": "Quarterly OKR check-in", "sender": "manager@company.com",
     "body": "Let's sync on your OKR progress. How are we tracking?",
     "true_priority": "normal"},
    # Low priority
    {"subject": "Company newsletter – April 2024", "sender": "newsletter@company.com",
     "body": "Read about what's happening across the organisation this month.",
     "true_priority": "low"},
    {"subject": "Your weekly digest is ready", "sender": "noreply@saas.io",
     "body": "Here's your activity summary for the past 7 days.",
     "true_priority": "low"},
    {"subject": "Webinar: Future of Remote Work", "sender": "events@conference.com",
     "body": "Join us for a free webinar on May 5th.",
     "true_priority": "low"},
    {"subject": "You've been mentioned in a comment", "sender": "notify@github.com",
     "body": "Someone mentioned you in issue #42.",
     "true_priority": "low"},
    {"subject": "Discount offer: upgrade your plan", "sender": "sales@toolvendor.com",
     "body": "Get 30 % off if you upgrade before month end.",
     "true_priority": "low"},
    {"subject": "Happy birthday from the team! 🎂", "sender": "team@company.com",
     "body": "Wishing you a wonderful birthday!",
     "true_priority": "low"},
    {"subject": "Blog post: Best practices in async Python",
     "sender": "content@devblog.com",
     "body": "We published a new article you might enjoy.",
     "true_priority": "low"},
    {"subject": "Survey: Rate your onboarding experience",
     "sender": "feedback@company.com",
     "body": "Takes only 2 minutes. Your feedback helps us improve.",
     "true_priority": "low"},
    {"subject": "Follow-up: coffee chat last week", "sender": "networking@linkedin.com",
     "body": "It was great meeting you. Let's stay in touch!",
     "true_priority": "low"},
]


# ── Pydantic models ───────────────────────────────────────────────────────────

class EmailObservation(BaseModel):
    email_id: str
    subject: str
    sender: str
    body: str
    timestamp: str
    inbox_size: int
    processed_count: int
    current_priority_queue: List[str]


class EmailAction(BaseModel):
    email_id: str
    priority: str           # "urgent" | "normal" | "low"
    mark_processed: bool = True


class StepResult(BaseModel):
    observation: Optional[EmailObservation]
    reward: float
    done: bool
    info: dict


# ── Environment ───────────────────────────────────────────────────────────────

class EmailTriageEnv:
    """
    OpenEnv-compliant Email Triage Environment.

    The agent receives one email at a time and must assign it a priority
    (urgent / normal / low) and optionally mark it as processed.
    Reward = 1.0 for correct priority, 0.5 for adjacent priority,
             0.0 for opposite priority. A 0.1 bonus for marking processed.
    """

    PRIORITY_ORDER = ["urgent", "normal", "low"]

    def __init__(self, task_id: str = "medium_triage", seed: int = 42):
        self.task_id = task_id
        self.seed = seed
        self._rng = random.Random(seed)

        # Task config
        self._task_configs = {
            "easy_triage":   {"n_emails": 5,  "shuffle": False},
            "medium_triage": {"n_emails": 10, "shuffle": True},
            "hard_triage":   {"n_emails": 20, "shuffle": True},
        }
        cfg = self._task_configs.get(task_id, self._task_configs["medium_triage"])
        self._n_emails: int = cfg["n_emails"]
        self._shuffle: bool = cfg["shuffle"]

        self._emails: List[dict] = []
        self._current_idx: int = 0
        self._processed_ids: List[str] = []
        self._start_time = datetime.utcnow()
        self._results: List[dict] = []

    # ── private helpers ───────────────────────────────────────────────────────

    def _sample_emails(self) -> List[dict]:
        pool = _EMAIL_CORPUS.copy()
        if self._shuffle:
            self._rng.shuffle(pool)
        chosen = pool[: self._n_emails]
        # Attach unique ids and synthetic timestamps
        base_time = self._start_time - timedelta(hours=self._n_emails)
        result = []
        for i, raw in enumerate(chosen):
            result.append({
                **raw,
                "email_id": str(uuid.uuid4())[:8],
                "timestamp": (base_time + timedelta(minutes=i * 7)).isoformat() + "Z",
            })
        return result

    def _make_observation(self) -> Optional[EmailObservation]:
        if self._current_idx >= len(self._emails):
            return None
        email = self._emails[self._current_idx]
        return EmailObservation(
            email_id=email["email_id"],
            subject=email["subject"],
            sender=email["sender"],
            body=email["body"],
            timestamp=email["timestamp"],
            inbox_size=len(self._emails),
            processed_count=len(self._processed_ids),
            current_priority_queue=self.PRIORITY_ORDER,
        )

    def _score_priority(self, predicted: str, true_priority: str) -> float:
        """Partial credit: distance-based scoring on the PRIORITY_ORDER list."""
        try:
            pred_idx = self.PRIORITY_ORDER.index(predicted.lower())
            true_idx = self.PRIORITY_ORDER.index(true_priority.lower())
        except ValueError:
            return 0.0
        dist = abs(pred_idx - true_idx)
        return max(0.0, 1.0 - 0.5 * dist)

    # ── OpenEnv interface ─────────────────────────────────────────────────────

    def reset(self) -> EmailObservation:
        """Reset the environment and return the first observation."""
        self._emails = self._sample_emails()
        self._current_idx = 0
        self._processed_ids = []
        self._results = []
        obs = self._make_observation()
        return obs  # type: ignore[return-value]

    def step(self, action: EmailAction) -> StepResult:
        """
        Process one agent action.

        Returns StepResult with:
          - observation: next email (None if episode done)
          - reward: 0.0–1.1
          - done: True when all emails processed
          - info: dict with correctness details
        """
        if self._current_idx >= len(self._emails):
            return StepResult(observation=None, reward=0.0, done=True, info={"error": "Episode already done"})

        email = self._emails[self._current_idx]

        # Validate action email_id matches current email
        if action.email_id != email["email_id"]:
            return StepResult(
                observation=self._make_observation(),
                reward=0.0,
                done=False,
                info={"error": f"Wrong email_id. Expected {email['email_id']}."},
            )

        priority_score = self._score_priority(action.priority, email["true_priority"])
        processed_bonus = 0.1 if action.mark_processed else 0.0
        reward = min(1.0, priority_score + processed_bonus)

        if action.mark_processed:
            self._processed_ids.append(email["email_id"])

        self._results.append({
            "email_id": email["email_id"],
            "subject": email["subject"],
            "true_priority": email["true_priority"],
            "predicted_priority": action.priority,
            "reward": reward,
            "correct": action.priority.lower() == email["true_priority"],
        })

        self._current_idx += 1
        done = self._current_idx >= len(self._emails)
        next_obs = None if done else self._make_observation()

        return StepResult(
            observation=next_obs,
            reward=reward,
            done=done,
            info={
                "true_priority": email["true_priority"],
                "priority_score": priority_score,
                "processed_bonus": processed_bonus,
                "emails_remaining": len(self._emails) - self._current_idx,
            },
        )

    def state(self) -> dict:
        """Return the full current environment state (for debugging / logging)."""
        return {
            "task_id": self.task_id,
            "total_emails": len(self._emails),
            "current_index": self._current_idx,
            "processed_count": len(self._processed_ids),
            "results_so_far": self._results,
            "accuracy": (
                sum(1 for r in self._results if r["correct"]) / len(self._results)
                if self._results else 0.0
            ),
            "mean_reward": (
                sum(r["reward"] for r in self._results) / len(self._results)
                if self._results else 0.0
            ),
        }
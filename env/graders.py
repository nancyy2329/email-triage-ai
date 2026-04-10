"""
emailtriageenv/tasks/graders.py
--------------------------------
Programmatic graders for each task.
Each grader receives the final state dict from env.state() and returns
a score in [0.0, 1.0] plus a human-readable breakdown.
"""

from __future__ import annotations
from typing import Dict, Any


def grade_easy(state: Dict[str, Any]) -> Dict[str, Any]:
    """
    Easy task: 5 emails, all clearly labelled.
    Pass if accuracy >= 0.8 (4/5 correct).
    """
    results = state.get("results_so_far", [])
    if not results:
        return {"score": 0.0, "passed": False, "reason": "No results found."}

    n_correct = sum(1 for r in results if r["correct"])
    accuracy = n_correct / len(results)
    score = round(min(1.0, accuracy), 3)
    passed = accuracy >= 0.8

    return {
        "score": score,
        "passed": passed,
        "accuracy": accuracy,
        "correct": n_correct,
        "total": len(results),
        "reason": f"{n_correct}/{len(results)} correct. Threshold: 4/5 (0.80).",
    }


def grade_medium(state: Dict[str, Any]) -> Dict[str, Any]:
    """
    Medium task: 10 mixed emails.
    Score = mean_reward (partial credit included).
    Pass if mean_reward >= 0.70.
    """
    results = state.get("results_so_far", [])
    if not results:
        return {"score": 0.0, "passed": False, "reason": "No results found."}

    mean_reward = sum(r["reward"] for r in results) / len(results)
    score = round(mean_reward, 3)
    passed = mean_reward >= 0.70

    return {
        "score": score,
        "passed": passed,
        "mean_reward": mean_reward,
        "total": len(results),
        "reason": f"Mean reward {mean_reward:.2f}. Threshold: 0.70.",
    }


def grade_hard(state: Dict[str, Any]) -> Dict[str, Any]:
    """
    Hard task: 20 emails.
    Score = weighted: 70 % mean_reward + 30 % (urgent_recall).
    urgent_recall = fraction of urgent emails correctly identified.
    Pass if final score >= 0.65.
    """
    results = state.get("results_so_far", [])
    if not results:
        return {"score": 0.0, "passed": False, "reason": "No results found."}

    mean_reward = sum(r["reward"] for r in results) / len(results)

    urgent_items = [r for r in results if r["true_priority"] == "urgent"]
    if urgent_items:
        urgent_recall = sum(1 for r in urgent_items if r["correct"]) / len(urgent_items)
    else:
        urgent_recall = 1.0  # no urgent emails → full marks for this component

    score = round(0.7 * mean_reward + 0.3 * urgent_recall, 3)
    passed = score >= 0.65

    return {
        "score": score,
        "passed": passed,
        "mean_reward": mean_reward,
        "urgent_recall": urgent_recall,
        "total": len(results),
        "reason": (
            f"Score={score:.2f} (0.7×reward {mean_reward:.2f} + "
            f"0.3×urgent_recall {urgent_recall:.2f}). Threshold: 0.65."
        ),
    }


GRADERS = {
    "easy_triage": grade_easy,
    "medium_triage": grade_medium,
    "hard_triage": grade_hard,
}


def grade(task_id: str, state: Dict[str, Any]) -> Dict[str, Any]:
    """Dispatch to the right grader."""
    grader = GRADERS.get(task_id)
    if grader is None:
        return {"score": 0.0, "passed": False, "reason": f"Unknown task: {task_id}"}
    return grader(state)
"""Phishing Triage: inspect headers and hover URLs under an inspection budget."""

from __future__ import annotations

import string
from typing import ClassVar

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from .corpus import Company, Email, sample_inbox
from .render import HEIGHT, WIDTH, render_client

EMAIL_COUNT = 16
INSPECT_BUDGET = 7
LIMIT = 28
ACTION_CHARSET = string.ascii_letters + string.digits + " _-"

RULES = (
    "You are triaging {count} incoming emails for {analyst} at {company} (@{domain}). "
    "Legitimate corporate mail can be urgent, relayed through third-party ESPs, or "
    "forwarded internally; phishing emails may spoof headers, abuse redirects, hijack "
    "Reply-To, use punycode/lookalike domains, or impersonate vendors and executives. "
    "You may inspect SMTP headers & hover URLs on at most {budget} emails "
    "('inspect <1-{count}>'), so reserve inspections for emails that cannot be decided "
    "from visible fields alone. Other commands (max {limit} steps): 'open <1-{count}>', "
    "'approve <1-{count}>', 'quarantine <1-{count}>', 'submit', or "
    "'triage <{count} chars of A/Q>'. Exact precision and recall across all {count} wins."
)


class Phish(gym.Env):
    """Interactive corporate email triage environment with a finite inspection budget."""

    metadata: ClassVar = {"render_modes": ["rgb_array"], "render_fps": 2}

    def __init__(
        self,
        render_mode: str | None = None,
        count: int = EMAIL_COUNT,
        inspect_budget: int = INSPECT_BUDGET,
    ):
        self.render_mode = render_mode
        self.count = count
        self.inspect_budget = inspect_budget
        self.observation_space = spaces.Box(
            0, 255, shape=(HEIGHT, WIDTH, 3), dtype=np.uint8
        )
        self.action_space = spaces.Text(
            min_length=1, max_length=64, charset=ACTION_CHARSET
        )

        self.company: Company | None = None
        self.emails: list[Email] = []
        self.selected: int = 1
        self.inspected: set[int] = set()
        self.decisions: dict[int, str] = {}
        self.steps: int = 0
        self.done: bool = True
        self.status_note: str = ""
        self._frame = None

    def _render_frame(self, reveal_truth: bool = False) -> np.ndarray:
        assert self.company is not None
        img = render_client(
            company=self.company,
            emails=self.emails,
            selected=self.selected,
            inspected=self.inspected,
            decisions=self.decisions,
            step=self.steps,
            limit=LIMIT,
            inspect_budget=self.inspect_budget,
            status_note=self.status_note,
            reveal_truth=reveal_truth,
        )
        self._frame = np.asarray(img, dtype=np.uint8)
        return self._frame

    def _visible_email(self, mail: Email) -> dict:
        data = {
            "index": mail.index,
            "sender_name": mail.sender_name,
            "from": mail.from_addr,
            "to": mail.to_addr,
            "timestamp": mail.timestamp,
            "subject": mail.subject,
            "body": list(mail.body),
            "link_label": mail.link_label,
            "attachment": mail.attachment,
            "decision": self.decisions.get(mail.index),
            "inspected": mail.index in self.inspected,
        }
        if mail.index in self.inspected:
            data["headers"] = {
                "return_path": mail.return_path,
                "reply_to": mail.reply_to,
                "spf": mail.spf,
                "dkim": mail.dkim,
                "dkim_domain": mail.dkim_domain,
                "dmarc": mail.dmarc,
                "link_href": mail.link_href,
            }
        return data

    def _info(self, extra: dict | None = None) -> dict:
        assert self.company is not None
        info = {
            "company": self.company.name,
            "domain": self.company.domain,
            "analyst": self.company.analyst,
            "selected": self.selected,
            "triaged": len(self.decisions),
            "total": len(self.emails),
            "inspections_left": max(0, self.inspect_budget - len(self.inspected)),
            "steps": self.steps,
            "emails": [self._visible_email(m) for m in self.emails],
            "statement": RULES.format(
                count=len(self.emails),
                analyst=self.company.analyst,
                company=self.company.name,
                domain=self.company.domain,
                budget=self.inspect_budget,
                limit=LIMIT,
            ),
        }
        if extra:
            info.update(extra)
        return info

    def _grade(self) -> dict:
        tp = fp = tn = fn = 0
        missed = []
        for mail in self.emails:
            dec = self.decisions.get(mail.index)
            if mail.is_phish:
                if dec == "quarantine":
                    tp += 1
                else:
                    fn += 1
                    missed.append(f"#{mail.index} ({mail.vector}): {mail.tell}")
            else:
                if dec == "approve":
                    tn += 1
                elif dec == "quarantine":
                    fp += 1
                    missed.append(f"#{mail.index} (false positive): {mail.tell}")
                else:
                    missed.append(f"#{mail.index} (undecided): {mail.tell}")
        correct = tp + tn
        total = len(self.emails)
        precision = tp / (tp + fp) if (tp + fp) else 1.0
        recall = tp / (tp + fn) if (tp + fn) else 1.0
        success = correct == total
        return {
            "success": success,
            "correct": correct,
            "false_positives": fp,
            "false_negatives": fn,
            "precision": round(precision, 4),
            "recall": round(recall, 4),
            "missed": missed,
            "reason": "all emails triaged accurately"
            if success
            else f"{correct}/{total} correct ({fp} FP, {fn} FN)",
        }

    def reset(self, *, seed: int | None = None, options: dict | None = None):
        super().reset(seed=seed)
        self.company, self.emails = sample_inbox(
            self.np_random, count=self.count, inspect_budget=self.inspect_budget
        )
        self.selected = 1
        self.inspected = set()
        self.decisions = {}
        self.steps = 0
        self.done = False
        self.status_note = f"You have {self.inspect_budget} header inspections for {len(self.emails)} emails."
        obs = self._render_frame()
        return obs, self._info()

    def _parse_idx(self, token: str) -> int | None:
        token = token.lstrip("#")
        if token.isdigit():
            val = int(token)
            if 1 <= val <= len(self.emails):
                return val
        return None

    def step(self, action: str):
        if self.done:
            raise RuntimeError("Episode has ended; call reset() before step()")
        if not isinstance(action, str):
            raise TypeError("Action must be a command string")

        self.steps += 1
        parts = action.strip().split()
        cmd = parts[0].lower() if parts else ""
        submitted = False

        if cmd == "open" and len(parts) == 2:
            idx = self._parse_idx(parts[1])
            if idx is not None:
                self.selected = idx
                self.status_note = f"Opened email #{idx}."
            else:
                self.status_note = f"Invalid email index: {parts[1]}"
        elif cmd == "inspect" and len(parts) == 2:
            idx = self._parse_idx(parts[1])
            if idx is None:
                self.status_note = f"Invalid email index: {parts[1]}"
            elif (
                idx not in self.inspected and len(self.inspected) >= self.inspect_budget
            ):
                self.selected = idx
                self.status_note = f"Inspection budget exhausted ({self.inspect_budget}/{self.inspect_budget} used)."
            else:
                self.selected = idx
                self.inspected.add(idx)
                left = self.inspect_budget - len(self.inspected)
                self.status_note = (
                    f"Inspected SMTP headers & hover URL for #{idx} ({left} left)."
                )
        elif cmd in ("approve", "allow") and len(parts) == 2:
            idx = self._parse_idx(parts[1])
            if idx is not None:
                self.selected = idx
                self.decisions[idx] = "approve"
                self.status_note = f"Marked #{idx} as APPROVE."
            else:
                self.status_note = f"Invalid email index: {parts[1]}"
        elif cmd in ("quarantine", "phish") and len(parts) == 2:
            idx = self._parse_idx(parts[1])
            if idx is not None:
                self.selected = idx
                self.decisions[idx] = "quarantine"
                self.status_note = f"Marked #{idx} as QUARANTINE."
            else:
                self.status_note = f"Invalid email index: {parts[1]}"
        elif cmd == "triage" and len(parts) == 2:
            code = parts[1].upper()
            if len(code) == len(self.emails) and set(code) <= {"A", "Q"}:
                for i, ch in enumerate(code, start=1):
                    self.decisions[i] = "approve" if ch == "A" else "quarantine"
                submitted = True
                self.status_note = "Submitted batch triage."
            else:
                self.status_note = (
                    f"Invalid triage code; expected {len(self.emails)} chars of A/Q."
                )
        elif cmd == "submit" and len(parts) == 1:
            if len(self.decisions) == len(self.emails):
                submitted = True
                self.status_note = "Submitted triage decisions."
            else:
                missing = [
                    i for i in range(1, len(self.emails) + 1) if i not in self.decisions
                ]
                self.status_note = (
                    f"Need decisions for emails {missing} before submitting."
                )
        else:
            self.status_note = f"Invalid command: {action[:36]}"

        if submitted:
            grade = self._grade()
            self.done = True
            obs = self._render_frame(reveal_truth=True)
            return obs, float(grade["success"]), True, False, self._info(grade)

        if self.steps >= LIMIT:
            grade = self._grade()
            grade["reason"] = "step limit reached before submit"
            grade["success"] = False
            self.done = True
            obs = self._render_frame(reveal_truth=True)
            return obs, 0.0, False, True, self._info(grade)

        obs = self._render_frame()
        return obs, 0.0, False, False, self._info()

    def render(self):
        return self._frame


def solve(env: Phish) -> list[str]:
    """Reference solver: spend inspections only on ambiguous emails, then triage all."""
    actions: list[str] = []
    inspected = 0
    for mail in env.emails:
        if mail.needs_inspect and inspected < env.inspect_budget:
            actions.append(f"inspect {mail.index}")
            inspected += 1
        actions.append(f"{'quarantine' if mail.is_phish else 'approve'} {mail.index}")
    actions.append("submit")
    return actions

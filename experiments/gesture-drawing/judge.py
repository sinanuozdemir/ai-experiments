"""Claude Sonnet 5.6 vision judge for charcoal gesture drawings.

The post uses Claude Sonnet 5.6 as its judge but doesn't publish the rubric,
so this one scores what the post talks about: anatomy (missing limbs, head
shape, shapeless limbs), match to the pose, gesture/movement, and whether it
reads as a human-made charcoal study. Each is 1-10, returned as JSON through
structured output.
"""
from __future__ import annotations

import asyncio
import base64
import json
import os

import anthropic

JUDGE_MODEL = os.environ.get("GESTURE_JUDGE", "claude-sonnet-5-6")
_SEM = asyncio.Semaphore(int(os.environ.get("GESTURE_JUDGE_CONCURRENCY", "16")))
_client: anthropic.AsyncAnthropic | None = None

CRITERIA = ("anatomy", "pose_match", "gesture", "human_made")

SCHEMA = {
    "type": "object",
    "properties": {
        "figure_present": {"type": "boolean"},
        "missing_parts": {"type": "array", "items": {"type": "string"}},
        "anatomy": {"type": "integer"},
        "pose_match": {"type": "integer"},
        "gesture": {"type": "integer"},
        "human_made": {"type": "integer"},
        "note": {"type": "string"},
    },
    "required": ["figure_present", "missing_parts", "anatomy", "pose_match", "gesture", "human_made", "note"],
    "additionalProperties": False,
}

RUBRIC = """You are an experienced figure-drawing instructor grading a quick charcoal gesture drawing.

The intended pose: {pose}

Score each from 1 to 10 (integers):
- anatomy: plausible human proportions and structure. Penalize missing or extra limbs, a head that is just a
  perfect circle, shapeless limbs, joints bending the wrong way, torso and pelvis that don't connect.
  1 = no readable figure, 5 = a figure with clear anatomical errors, 10 = convincing anatomy.
- pose_match: how well the figure matches the intended pose above (limb positions, balance, orientation).
- gesture: sense of weight, movement and a line of action, as in a good 30-second-to-2-minute gesture study.
  Stiff stick figures score low.
- human_made: how likely an art teacher would believe a human drew this in charcoal, judged on mark-making
  and economy of line, not on whether it is a good drawing. Mechanical, uniform or algorithmic-looking marks
  score low.

figure_present: false if there is no recognizable human figure at all.
missing_parts: body parts that should be visible in this pose but are absent (e.g. "left lower leg"), else [].
note: one short sentence describing what the drawing shows."""


def _get_client() -> anthropic.AsyncAnthropic:
    global _client
    if _client is None:
        _client = anthropic.AsyncAnthropic(max_retries=6)
    return _client


async def judge(png: bytes, pose: str) -> dict:
    content = [
        {"type": "image", "source": {"type": "base64", "media_type": "image/png",
                                     "data": base64.standard_b64encode(png).decode("ascii")}},
        {"type": "text", "text": RUBRIC.format(pose=pose)},
    ]
    async with _SEM:
        resp = await _get_client().beta.messages.create(
            model=JUDGE_MODEL,
            max_tokens=4000,
            betas=["server-side-fallback-2026-07-01"],
            fallbacks="default",
            output_config={"effort": "low", "format": {"type": "json_schema", "schema": SCHEMA}},
            messages=[{"role": "user", "content": content}],
        )
    if resp.stop_reason != "end_turn":
        raise RuntimeError(f"judge stop_reason={resp.stop_reason}")
    text = next(b.text for b in resp.content if b.type == "text")
    out = json.loads(text)
    for k in CRITERIA:
        out[k] = max(1, min(10, int(out[k])))
    out["judge_model"] = resp.model
    return out

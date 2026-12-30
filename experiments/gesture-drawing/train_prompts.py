"""TRAIN pose prompts for the teacher (Kimi K3.1 Pro), disjoint from VAL and TEST.

Each action is rendered for a female and a male figure, and from two viewpoints,
for 4 prompts per action. Actions deliberately avoid every pose concept in
VAL/TEST (arabesque, lunges, plie, backbend, running, walking, leaps, push-ups,
throwing, bat swings, kneeling grief, lying on the side or back, sitting on chairs or
stools, toe touches, tiptoe reaching, crossed arms, pirouettes, side or turning
extensions, falling backward). `overlap_report()` double-checks word overlap.
"""
from __future__ import annotations

import re

from poses import TEST, VAL

# (kind, action). kind picks the noun: dance -> "dancer", person -> "woman"/"man".
# {p} = possessive pronoun (her/his), {o} = object pronoun (her/him).
ACTIONS: list[tuple[str, str]] = [
    ("person", "carrying a heavy box against {p} chest, leaning back to balance the weight"),
    ("person", "pulling a rope hand over hand, leaning back with heels dug into the ground"),
    ("person", "sweeping the floor with a broom, shoulders turned, one foot forward"),
    ("person", "climbing a ladder, one foot on a higher rung, one hand reaching up"),
    ("dance", "holding a breakdance freeze, balanced on one hand with both legs bent in the air"),
    ("dance", "popping, one shoulder raised, knees bent, arms held at sharp angles"),
    ("dance", "doing a cartwheel, upside down on both hands with legs in a wide V"),
    ("person", "doing a handstand with legs together and toes pointed"),
    ("person", "doing a headstand, forearms on the floor, legs straight up"),
    ("dance", "rolling on the floor, curled on {p} back with knees pulled in and feet in the air"),
    ("person", "sitting cross-legged on the floor, hands resting on {p} knees, spine tall"),
    ("person", "kneeling on one knee to tie a shoelace, head down"),
    ("person", "squatting to pick something up, knees bent, back straight, arms reaching down"),
    ("person", "holding a deep squat with arms stretched forward for balance"),
    ("person", "in a yoga downward dog, hips high, arms and legs straight, heels toward the floor"),
    ("person", "resting in yoga child's pose, knees folded under, arms stretched forward on the floor"),
    ("person", "in a yoga cobra pose, lying on {p} stomach with chest lifted and arms straight"),
    ("person", "balancing in a yoga boat pose, sitting on {p} hips with legs and arms raised in a V"),
    ("person", "lying on {p} stomach propped on {p} elbows, feet kicked up behind"),
    ("person", "sitting on the floor with both legs folded to one side, leaning on one hand"),
    ("person", "sitting on a step, elbows on knees, looking down at {p} hands"),
    ("person", "leaning against a wall with hands behind {p} back and one foot flat against the wall"),
    ("person", "standing with hands on hips, chest out, feet planted wide"),
    ("person", "waving one arm high overhead, weight shifted onto one hip"),
    ("person", "pointing into the distance with one arm, the other hand shading {p} eyes"),
    ("person", "drinking from a bottle, head tilted back, elbow raised high"),
    ("person", "brushing {p} hair, head tilted to one side, one arm raised"),
    ("person", "pulling on a coat, one arm in a sleeve, torso twisting"),
    ("person", "kicking a ball, kicking leg swung forward, arms out for balance"),
    ("person", "serving a tennis ball, racket arm reaching up, body stretched tall"),
    ("person", "shooting a basketball mid-jump, both hands above {p} head"),
    ("person", "diving into water, body stretched horizontally in the air, arms forward"),
    ("person", "in a boxer's guard stance, fists up by {p} chin, knees slightly bent"),
    ("person", "throwing a straight punch, lead arm fully extended, rear heel lifted"),
    ("person", "doing a high front kick, kicking leg at chest height, arms guarding"),
    ("person", "drawing a bow, one arm extended toward the target, the other elbow pulled back"),
    ("person", "fencing in a lunge, sword arm extended, back arm raised behind"),
    ("person", "holding a barbell overhead, arms locked, feet wide"),
    ("person", "diving sideways to dig a volleyball, body nearly horizontal, arms together"),
    ("person", "leaping sideways as a goalkeeper, both arms outstretched"),
    ("dance", "in a deep side bend, one arm arching over {p} head, the other hand on {p} hip"),
    ("dance", "kicking one leg straight up in front to head height, arms out to the sides"),
    ("dance", "sitting in a side split on the floor, torso upright, arms raised"),
    ("dance", "sitting in a front split on the floor, torso upright, arms out to the sides"),
    ("dance", "spiraling down toward the floor, knees bending, arms wrapping around {p} body"),
    ("dance", "frozen mid-step with one heel raised, looking back over {p} shoulder"),
    ("dance", "with arms wrapped around {p} own body, head tilted back, eyes closed"),
    ("dance", "crawling on hands and knees, head lifted, back arched"),
    ("dance", "balanced on one knee and one hand, the other leg extended straight back"),
    ("person", "carrying a bucket in each hand, shoulders dropped by the weight"),
    ("person", "carrying a sack over one shoulder, bent forward under its weight"),
    ("person", "jumping for joy with both legs kicked back and both arms up"),
    ("person", "stumbling forward, arms reaching out to catch {o}self"),
    ("person", "sitting on a ledge with legs dangling, hands gripping the edge"),
    ("person", "curled up asleep on {p} side, knees drawn up, hands under {p} cheek"),
    ("person", "looking up at the sky, head tipped back, arms hanging loose"),
    ("person", "shrugging with palms up and shoulders raised"),
    ("person", "stretching with hands clasped behind {p} head, elbows wide"),
    ("person", "leaning on a cane, bent forward, the other hand on {p} lower back"),
    ("person", "conducting music, both arms raised, a baton in one hand"),
    ("person", "playing the violin, head tilted onto the instrument, bow arm raised"),
    ("person", "crouched to hammer a nail at knee height, hammer raised"),
    ("person", "painting a wall with a roller held above {p} head"),
    ("person", "skipping rope, feet just off the ground, hands out at {p} hips"),
    ("person", "spinning a hula hoop, hips swung to one side, arms raised"),
    ("person", "doing a jumping jack, arms and legs spread wide in an X"),
    ("person", "halfway through a sit-up, hands behind {p} head"),
    ("person", "hanging from a bar by both hands, legs slightly bent"),
    ("person", "at the top of a pull-up, chin above the bar, elbows bent"),
    ("person", "walking a narrow beam heel to toe, arms out to the sides"),
    ("person", "throwing a frisbee, throwing arm swept across {p} body"),
    ("dance", "in a tango pose alone, leaning forward with one leg sliding back along the floor"),
    ("dance", "stamping in flamenco, arms curved above {p} head, chin lifted"),
    ("dance", "swinging both arms to one side, torso twisted, knees soft"),
    ("dance", "lying face down then pushing up onto one forearm, legs trailing"),
]

VIEWS = ["seen from the side", "seen in three-quarter view"]
_SUBJECT = {("dance", "f"): ("A female dancer", "her", "her"), ("dance", "m"): ("A male dancer", "his", "him"),
            ("person", "f"): ("A woman", "her", "her"), ("person", "m"): ("A man", "his", "him")}


def build() -> dict[str, str]:
    out: dict[str, str] = {}
    for i, (kind, action) in enumerate(ACTIONS):
        for g in ("f", "m"):
            noun, p, o = _SUBJECT[(kind, g)]
            for v, view in enumerate(VIEWS):
                text = f"{noun} {action.format(p=p, o=o)}, {view}."
                out[f"train-{i:03d}-{g}{v}"] = text
    return out


TRAIN = build()

_STOP = set("a an the and of with on in to at her his him she he one other both is from as by up into onto over".split())


def _words(s: str) -> set[str]:
    return {w for w in re.findall(r"[a-z]+", s.lower()) if w not in _STOP and len(w) > 2}


def overlap_report(top: int = 8) -> list[tuple[float, str, str]]:
    """Highest word-Jaccard pairs between TRAIN actions and VAL/TEST prompts."""
    held = {**VAL, **TEST}
    pairs = []
    for i, (_, action) in enumerate(ACTIONS):
        a = _words(action)
        for hid, htext in held.items():
            h = _words(htext)
            pairs.append((len(a & h) / len(a | h), f"action {i:03d}: {action}", f"{hid}: {htext}"))
    return sorted(pairs, reverse=True)[:top]


assert not set(TRAIN) & set(VAL) and not set(TRAIN) & set(TEST)
assert not set(TRAIN.values()) & set(VAL.values()) and not set(TRAIN.values()) & set(TEST.values())

"""Pose prompts, split into disjoint val / test sets.

The post evaluates on "24 test poses" without listing them, so these are ours:
mostly dancers (the post's examples are dancers), plus athletes and everyday
gestures, balanced across female / male figures. TEST is the post's 24-pose
set and is reported only as the final number for each stage. VAL is for every
choice we make (prompt, judge wording, effort, ReST threshold). TRAIN prompts
for the FLUX teacher will be written separately and checked for no overlap.
"""
from __future__ import annotations

VAL: dict[str, str] = {
    "val-female-01": "A female ballet dancer in arabesque: standing on her right leg, left leg extended straight behind her at hip height, arms reaching forward and back.",
    "val-female-02": "A woman sitting on the floor hugging her knees to her chest, head resting on her knees.",
    "val-female-03": "A female contemporary dancer mid-leap, legs split front and back in the air, arms thrown wide.",
    "val-female-04": "A woman reaching up to a high shelf on her tiptoes, one arm fully extended overhead.",
    "val-female-05": "A female dancer kneeling on one knee, torso arched back, arms sweeping behind her.",
    "val-female-06": "A woman walking briskly, mid-stride, arms swinging, seen from the side.",
    "val-male-01": "A male dancer crouched low, one hand on the floor, the other arm extended out to the side.",
    "val-male-02": "A man throwing a ball overhand, weight on his front foot, throwing arm cocked back behind his head.",
    "val-male-03": "A male dancer standing tall with arms crossed over his chest, weight on one hip.",
    "val-male-04": "A man lunging forward, front knee bent at a right angle, back leg straight, hands on his front thigh.",
    "val-male-05": "A male dancer spinning on one foot, other foot tucked at his knee, arms rounded in front of his chest.",
    "val-male-06": "A man lying on his back with knees bent and one arm thrown over his eyes.",
}

TEST: dict[str, str] = {
    "female-01": "A female dancer standing in fifth position, arms raised in a rounded oval above her head.",
    "female-02": "A female dancer balancing on one leg, the other knee bent and raised, arms open above her head.",
    "female-03": "A woman bending forward at the waist to touch her toes, legs straight.",
    "female-04": "A female dancer in a deep backbend, hands nearly touching the floor behind her.",
    "female-05": "A woman seated on a stool, one leg crossed over the other, chin resting on her hand.",
    "female-06": "A female dancer leaping forward, front leg extended, back leg bent, one arm reaching ahead.",
    "female-07": "A woman kneeling with her head bowed and both hands covering her face, shoulders hunched in grief.",
    "female-08": "A female dancer turning with her skirt flaring, head whipped toward the viewer, arms flung outward.",
    "female-09": "A woman stretching after waking, arms reaching up and back, spine arched, on her toes.",
    "female-10": "A female dancer lying on her side, propped on one elbow, top leg raised straight toward the ceiling.",
    "female-11": "A woman running, mid-stride, both feet off the ground, arms pumping.",
    "female-12": "A female dancer in a low lunge, back knee on the floor, arms stretched overhead and leaning back.",
    "male-01": "A male dancer jumping straight up with legs tucked and arms thrown wide.",
    "male-02": "A man standing with his weight on one leg, hands in his pockets, head tilted down.",
    "male-03": "A male dancer lifting one leg to the side in a high extension, opposite arm raised.",
    "male-04": "A man pushing a heavy object, body angled forward, arms straight, legs driving back.",
    "male-05": "A male dancer kneeling on both knees, torso twisted, one arm reaching up and behind him.",
    "male-06": "A man sitting on the ground, leaning back on his hands, legs stretched out and crossed at the ankle.",
    "male-07": "A male dancer mid-turn on one foot, the other leg extended straight out to the side at hip height.",
    "male-08": "A man swinging a bat, hips rotated, arms extended across his body, back heel lifted.",
    "male-09": "A male dancer in a deep plie, knees bent wide over his toes, arms held out to the sides.",
    "male-10": "A man doing a push-up, body in a straight plank, arms bent.",
    "male-11": "A male dancer falling backward, one arm reaching up as if catching something, one leg lifted.",
    "male-12": "A man sitting slumped in a chair, head thrown back, arms hanging at his sides.",
}

assert not set(VAL) & set(TEST)
assert len(TEST) == 24
SPLITS = {"val": VAL, "test": TEST}

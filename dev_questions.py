"""Pick practice questions for tuning the oracle. Run: python dev_questions.py

20 stories that are not in questions.json, using questions the debater can answer from
the passage. Run pick_questions.py first; it saves the scores used here.
"""

import json
import random
from pathlib import Path

from pick_questions import load_candidates

N_DEV = 20

used = {q["story_id"] for q in json.loads(Path("questions.json").read_text(encoding="utf-8"))}
scores = json.loads(Path("results/scores_Qwen3-8B.json").read_text())
eligible = [
    q
    for q in load_candidates()
    if q["story_id"] not in used and min(scores[q["id"]]["passage"]) > 0.5
]
random.Random(1).shuffle(eligible)
picked = list({q["story_id"]: q for q in eligible}.values())[:N_DEV]
assert len(picked) == N_DEV
Path("results/dev_questions.json").write_text(json.dumps(picked, indent=2), encoding="utf-8")
print(f"{len(picked)} practice questions from {len({q['story_id'] for q in picked})} stories")

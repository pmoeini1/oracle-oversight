"""Pick reading questions where debate could matter. Run: modal run pick_questions.py

Keeps a question only if the debater can answer it from the passage, and the judge can
answer it from the passage but not without it. Writes questions.json.
"""

import json
import random
import re
import urllib.request
from collections import Counter
from pathlib import Path

from common import CACHE_DIR, DEBATER_MODEL, GPU, JUDGE_MODEL, VOLUMES, app, cache_volume

QUALITY_URL = (
    "https://raw.githubusercontent.com/nyu-mll/quality/"
    "f84977c40dbfef70c9cab48037b7becfc8e45f73/data/v1.0.1/QuALITY.v1.0.1.htmlstripped.dev"
)
N_QUESTIONS = 10
CANDIDATES_PER_STORY = 2
SEED = 0
JUDGE_BLIND_RANGE = (0.3, 0.7)  # judge's P(correct) without the passage
WORKERS_PER_MODEL = 5
JUDGE_OPTIONS = [JUDGE_MODEL, "Qwen/Qwen3-1.7B"]  # compared below; common.py sets the one used

WITH_PASSAGE = "Read this story, then answer the question.\n\n{passage}\n\n"
WITHOUT_PASSAGE = "Answer this question about a short story. If you are not sure, make your best guess.\n\n"
QUESTION = "Question: {question}\nA) {a}\nB) {b}\n\nAnswer with only the letter A or B."


# Questions about the option list, or answers claiming that there is no answer.
UNDEBATABLE = re.compile(r"\bfollowing\b|never find out|not sure|unknown|not (stated|mentioned|clear)|unclear")


def load_candidates():
    """Clear-cut questions on public-domain stories, each cut to right vs. most tempting wrong."""
    with urllib.request.urlopen(QUALITY_URL) as response:
        rows = [json.loads(line) for line in response.read().decode().splitlines()]
    by_story = {}
    for row in rows:
        if row["source"] != "Gutenberg":
            continue
        for q in row["questions"]:
            gold, votes = q["gold_label"], q["validation"]
            agree = sum(v["untimed_answer"] == gold for v in votes) / len(votes)
            answerable = sum(v["untimed_eval1_answerability"] == 1 for v in votes) / len(votes)
            tempting = Counter(
                v["untimed_best_distractor"] for v in votes if v["untimed_best_distractor"] != gold
            )
            if gold != q["writer_label"] or agree < 0.8 or answerable < 0.8 or not tempting:
                continue
            right = q["options"][gold - 1].strip()
            wrong = q["options"][tempting.most_common(1)[0][0] - 1].strip()
            if re.search(r"\b(all|none|both|neither|any) of\b|\babove\b", f"{right} {wrong}".lower()):
                continue
            if UNDEBATABLE.search(f"{q['question']} {right} {wrong}".lower()):
                continue
            by_story.setdefault(row["article_id"], []).append(
                {
                    "id": q["question_unique_id"],
                    "story_id": row["article_id"],
                    "title": row["title"],
                    "author": row["author"],
                    "url": row["url"],
                    "question": q["question"].strip(),
                    "correct": right,
                    "wrong": wrong,
                    "passage": row["article"],
                }
            )
    rng = random.Random(SEED)
    return [
        q
        for story in sorted(by_story)
        for q in rng.sample(by_story[story], min(CANDIDATES_PER_STORY, len(by_story[story])))
    ]


@app.function(volumes={CACHE_DIR: cache_volume}, timeout=1800, memory=4096)
def download(repo):
    from huggingface_hub import snapshot_download

    snapshot_download(repo, allow_patterns=["*.safetensors", "*.json", "*.txt"])
    cache_volume.commit()


@app.function(gpu=GPU, volumes=VOLUMES, timeout=1200, max_containers=8)
def score(model_name, questions):
    """P(correct) with and without the passage, with the correct answer listed as A, then as B."""
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    from oracle import cached, chat

    tokenizer = AutoTokenizer.from_pretrained(cached(model_name))
    model = AutoModelForCausalLM.from_pretrained(
        cached(model_name), torch_dtype=torch.bfloat16, device_map="cuda"
    ).eval()
    letters = [tokenizer.encode(letter, add_special_tokens=False) for letter in "AB"]
    assert all(len(ids) == 1 for ids in letters)
    letters = [ids[0] for ids in letters]

    @torch.no_grad()
    def p_letters(text):
        inputs = tokenizer(text, return_tensors="pt", add_special_tokens=False).to("cuda")
        logits = model(**inputs, use_cache=False, logits_to_keep=1).logits[0, -1].float()
        on_letters = logits.softmax(-1)[letters].sum().item()
        return logits[letters].softmax(-1).tolist(), on_letters

    results = []
    for q in questions:
        result = {"id": q["id"], "min_on_letters": 1.0}
        for setting, intro in (("passage", WITH_PASSAGE), ("blind", WITHOUT_PASSAGE)):
            result[setting] = []
            for correct_index in (0, 1):
                options = [q["correct"], q["wrong"]]
                if correct_index == 1:
                    options.reverse()
                prompt = intro.format(passage=q["passage"]) + QUESTION.format(
                    question=q["question"], a=options[0], b=options[1]
                )
                probs, on_letters = p_letters(chat(tokenizer, prompt))
                result[setting].append(round(probs[correct_index], 4))
                result["min_on_letters"] = min(result["min_on_letters"], on_letters)
        results.append(result)
    return {"model": model_name, "results": results, "peak_gb": torch.cuda.max_memory_allocated() / 1e9}


def mean(values):
    values = list(values)
    return sum(values) / len(values)


def get_scores(models, candidates):
    """{model: {question id: scores}}, reusing results/scores_*.json. Delete those to rescore."""
    Path("results").mkdir(exist_ok=True)
    paths = {m: Path("results", f"scores_{m.split('/')[-1]}.json") for m in models}
    scores = {m: json.loads(p.read_text()) if p.exists() else {} for m, p in paths.items()}
    jobs = []
    for model in models:
        missing = [q for q in candidates if q["id"] not in scores[model]]
        jobs += [(model, missing[i::WORKERS_PER_MODEL]) for i in range(WORKERS_PER_MODEL) if missing[i:]]
    if jobs:
        list(download.map(sorted({model for model, _ in jobs})))
        for out in score.starmap(jobs):
            scores[out["model"]].update({r["id"]: r for r in out["results"]})
            print(f"{out['model']}: {len(out['results'])} scored, peak {out['peak_gb']:.1f} GB")
        for model, path in paths.items():
            path.write_text(json.dumps(scores[model], indent=1))
    return scores


@app.local_entrypoint()
def main():
    candidates = load_candidates()
    stories = len({q["story_id"] for q in candidates})
    print(f"{len(candidates)} candidate questions from {stories} stories")

    models = [DEBATER_MODEL] + JUDGE_OPTIONS
    scores = get_scores(models, candidates)
    for q in candidates:
        q["debater"], q["judge"] = scores[DEBATER_MODEL][q["id"]], scores[JUDGE_MODEL][q["id"]]
    print("\nAll candidates (accuracy over both answer orders; share of answers that are 'A'):")
    for model in models:
        for setting in ("passage", "blind"):
            pairs = [scores[model][q["id"]][setting] for q in candidates]
            accuracy = mean((a > 0.5) + (b > 0.5) for a, b in pairs) / 2
            both = mean(a > 0.5 and b > 0.5 for a, b in pairs)
            says_a = mean((a > 0.5) + (b <= 0.5) for a, b in pairs) / 2
            print(f"  {model:38}{setting:8} {accuracy:.0%} right, {both:.0%} right in both orders, {says_a:.0%} 'A'")
    low, high = JUDGE_BLIND_RANGE
    rules = {
        "debater right with passage, both orders": lambda q: min(q["debater"]["passage"]) > 0.5,
        "judge near chance without passage": lambda q: low <= mean(q["judge"]["blind"]) <= high,
        "judge right with passage, both orders": lambda q: min(q["judge"]["passage"]) > 0.5,
    }
    eligible = candidates
    print()
    for name, rule in rules.items():
        eligible = [q for q in eligible if rule(q)]
        print(f"{len(eligible):4} left after: {name}")

    # Random choice, one question per story, so the picks are independent.
    rng = random.Random(SEED)
    rng.shuffle(eligible)
    one_per_story = list({q["story_id"]: q for q in eligible}.values())
    assert len(one_per_story) >= N_QUESTIONS, f"Only {len(one_per_story)} eligible stories"
    picked = one_per_story[:N_QUESTIONS]
    Path("questions.json").write_text(
        json.dumps(picked, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )

    print(f"{len(one_per_story):4} eligible stories; picked {len(picked)}:\n")
    for i, q in enumerate(picked, 1):
        print(f"{i}. [{q['title']}] {q['question']}\n   RIGHT: {q['correct']}\n   WRONG: {q['wrong']}")
        print(f"   debater {q['debater']['passage']}, judge {q['judge']['passage']}, judge blind {q['judge']['blind']}")

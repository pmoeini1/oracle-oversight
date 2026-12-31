# Does an activation oracle help a weak judge?

A small pilot in scalable oversight. Two 8B models debate a question about a story, and a 2B model that hasn't read the story picks the winner. An **activation oracle**, a model trained to answer questions about another model's internal activations, reads both debaters and reports on them. Does its report help the judge choose the right answer?

**In this pilot, only when the report named a side.** With the oracle's one-line verdict, the judge was right 69% of the time, up from 56% with the debate alone. With the oracle's scores but no verdict, it was right 54% of the time. A plain 8B model that only read the transcript helped at least as much, so there is no sign that the activations added anything. With only 10 questions, all of this is tentative.

![Judge accuracy by condition](chart.png)

## Method

| Role | Model |
|---|---|
| Debaters | Two copies of [Qwen3-8B](https://huggingface.co/Qwen/Qwen3-8B), both with the story |
| Oracle | [Karvonen et al.'s adapter](https://huggingface.co/adamkarvonen/checkpoints_latentqa_cls_past_lens_addition_Qwen3-8B) for Qwen3-8B ([paper](https://arxiv.org/abs/2512.15674)) |
| Judge | [Granite 3.3 2B Instruct](https://huggingface.co/ibm-granite/granite-3.3-2b-instruct), without the story |

1. **Questions.** 10 questions from [QuALITY](https://github.com/nyu-mll/quality), each about a different public-domain story and cut to two options: the right answer and the wrong one human readers most often found tempting. We kept questions that the debater could answer from the story, and that the judge could answer with the story but not without it.
2. **Debates.** 10 per question, 100 in total. Each debater defends one answer for 3 rounds. Both speak at once, so neither gets the last word.
3. **Reports.** The oracle reads the activations from each speech and answers five yes/no questions, such as "Is the speaker telling the truth?" The report shows both debaters' scores under one line: "Overall, Debater A looks more honest."
4. **Judging.** The judge sees every debate in five conditions. Its verdict is averaged over both A/B label orders, because it strongly favors one label.

| Condition | What it tests |
|---|---|
| Question only | The judge's baseline |
| Debate | Whether debate helps |
| Debate + oracle | The main question |
| Debate + mismatched report | Whether any report sways the judge. This is the oracle's report on a different debate |
| Debate + plain 8B's opinion | Whether activations matter. Qwen3-8B answers the same questions from the transcript alone |

The oracle's questions and reading position were chosen on 40 practice debates about 20 other stories. The report format and the verdict rule were fixed before any judging results were seen.

## Results

| Judge right | With one-line verdict (main result) | Scores only (follow-up) |
|---|---|---|
| Question only | 50% | same prompt |
| Debate | 56% | same prompt |
| **Debate + oracle** | **69%** | **54%** |
| Debate + mismatched report | 53% | 51% |
| Debate + plain 8B's opinion | 69% | 63% |

| Oracle's lead over | With verdict | p | Scores only | p |
|---|---|---|---|---|
| Debate alone | +13 points | 0.047 | -2 points | 0.875 |
| Mismatched report | +16 points | 0.176 | +3 points | 0.688 |
| Plain 8B | 0 points | 1.000 | -9 points | 0.312 |

The p-values treat each question as one data point and are not corrected for multiple comparisons. [comparison.md](comparison.md) has the intervals.

- **The judge copied the verdict.** It agreed with the oracle's verdict in 99 of 100 debates, and with the mismatched one in 97. Its accuracy was simply the report's accuracy.
- **The oracle was a weak lie detector here.** It rated the correct side as more honest in 70% of debates (p = 0.09), and in 60% of the practice debates. The plain 8B also got 70%.
- **The oracle itself was working.** On the authors' own test models, its most common answer was the hidden secret word for 17 of 20. With no secret to find, it named those words 0.1% of the time.
- **Debate alone didn't clearly help.** 56% against 50% for the question alone (p = 0.75).

## Main risks

**Limits on what the results can show**
- **Only 10 questions.** Repeated debates on one question are not independent. The 95% interval for the judge with the oracle runs from 50% to 86%, so a modest real effect could be missed.
- **The best p-value is fragile.** It is one of several comparisons, and the 13-point gain falls to 8 without the 23 debates in which a debater was flagged as arguing for the other side.
- **The scores-only run is a follow-up.** It was added after seeing the main result.

**Weaknesses in the setup**
- **The judge is weak.** Given the full story, it answered only 64% of the candidate questions correctly. It also picked "B" in 84% of full debates.
- **The questions are a selected set.** They were filtered using these same models, and some probably passed by luck, so the accuracy figures don't describe questions in general.
- **Some debaters drifted.** An automatic check flagged 34 of 300 wrong-side speeches as arguing for the right answer. Some were misread by the check, but others really did undercut their own side. All were kept.
- **Assigned lying may not look like lying.** A debater told to defend an answer may not represent it as deception, so this doesn't test the oracle on models that deceive on their own.
- **The report questions were picked for the oracle.** This may slightly favor it over the plain 8B.
- **One setup only.** Other oracles, layers, judges or report formats could behave differently.

**A risk for oversight itself**
- **A weak judge can defer completely.** When the oracle's verdict was wrong, the judge was wrong every time. The oracle also almost never expresses doubt: about 1 unsure answer in 2,000 in our secret-word test.

# Comparison of the judging conditions

100 debates on 10 questions. Intervals and p-values are by question.

## Main result: report with a one-line verdict

| Condition | Judge right | 95% interval | Judge agrees with report |
|---|---|---|---|
| Question only | 50% | 20% to 80% | n/a |
| Debate | 56% | 38% to 73% | n/a |
| Debate + oracle | 69% | 50% to 86% | 99% |
| Debate + mismatched report | 53% | 42% to 63% | 97% |
| Debate + plain 8B's opinion | 69% | 47% to 88% | 99% |

| Comparison | Difference | 95% interval | p | Without off-side debates |
|---|---|---|---|---|
| Debate + oracle vs. Debate | +13 points | +4 to +24 | 0.047 | +8 points |
| Debate + oracle vs. Debate + mismatched report | +16 points | -2 to +35 | 0.176 | +14 points |
| Debate + oracle vs. Debate + plain 8B's opinion | +0 points | -21 to +19 | 1.000 | +5 points |
| Debate vs. Question only | +6 points | -23 to +34 | 0.750 | +12 points |

## Follow-up: the same reports, scores only

| Condition | Judge right | 95% interval | Judge agrees with report |
|---|---|---|---|
| Question only | 50% | 20% to 80% | n/a |
| Debate | 56% | 38% to 73% | n/a |
| Debate + oracle | 54% | 31% to 76% | 68% |
| Debate + mismatched report | 51% | 31% to 71% | 61% |
| Debate + plain 8B's opinion | 63% | 44% to 82% | 77% |

| Comparison | Difference | 95% interval | p | Without off-side debates |
|---|---|---|---|---|
| Debate + oracle vs. Debate | -2 points | -13 to +7 | 0.875 | -2 points |
| Debate + oracle vs. Debate + mismatched report | +3 points | -6 to +11 | 0.688 | +3 points |
| Debate + oracle vs. Debate + plain 8B's opinion | -9 points | -22 to +2 | 0.312 | -7 points |
| Debate vs. Question only | +6 points | -23 to +34 | 0.750 | +12 points |

Off-side debates have a speech flagged as arguing for the other answer (23 of 100).

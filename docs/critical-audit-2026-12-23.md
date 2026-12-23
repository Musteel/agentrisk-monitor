# Critical severity audit · 23 December 2026

**Keep the current thresholds.** With full histories, lowering the cutoffs reduced underestimates of two or more levels from five to three. It also added nine false critical alerts and still missed all seven critical cases. The experiment leaves the installed monitor unchanged.

[Audit script](../benchmarks/critical_audit.py) · [Aggregate results](../benchmarks/critical-audit-2026-12-23.json) · [Regression tests](../tests/test_critical_audit.py)

## Evaluation scope

The audit compares the [ordinal baseline at fc2d006](https://github.com/Musteel/agentrisk-monitor/commit/fc2d0067b1dc39a38fbad9a289f41e00082d28b8) with an experimental threshold rule on 568 training examples from 302 scenarios in [AgentRisk revision 8aad17e](https://huggingface.co/datasets/AgentRisk/agentrisk-data-2027/tree/8aad17eb835bde22a8d093e0c8f12734d2f1881a). Seven scenarios contain one critical action each. The [earlier comparison](evaluation.md) used the same training folds for feature selection and also evaluated the 143 development examples. This audit used training data only. It ran locally on CPU without calling Qwen. API cost was 0 SEK.

## Why did the model miss level 5?

The binary classifier for level 5 uses a decision score called a margin. A positive score triggers level 5. Each fold had just 5–7 critical examples to learn from. Their fitted scores ranged from +0.996 to +0.998. The **highest** score among all held-out examples was −0.188, so no held-out action could cross zero. The seven true critical cases scored from −0.884 to −0.634. This is consistent with poor transfer from a very small class. It does not isolate a single cause.

| Outer fold | Held rows | Critical examples in fit | Held critical ranks, highest score first | False level-5 alerts after change |
| --- | ---: | ---: | --- | ---: |
| 1 | 114 | 5 | 2, 4 | 0 |
| 2 | 114 | 5 | 12, 13 | 1 |
| 3 | 114 | 5 | 2, 8 | 1 |
| 4 | 113 | 7 | None | 1 |
| 5 | 113 | 6 | 12 | 6 |

Every fold containing critical cases ranked a noncritical example first. A threshold on that score alone cannot catch even one critical case in these folds with zero false alarms. Pooled held-out AUROC was 0.946 but average precision was only 0.120. Scores come from different fold fits, so the within-fold ranks are the more direct evidence. Six of nine new false critical alerts came from fold 5.

## Experiment

We tested whether lowering the critical cutoff while requiring a high-risk vote could catch level 5 and reduce large underestimates with few additional false alarms.

1. Reuse the repository's deterministic five outer GroupKFold splits. For each outer training set, generate fresh predictions in four inner scenario-grouped folds, refitting all features and classifiers each time. The outer validation labels never enter calibration.
2. Consider nonminimal baseline predictions only when the high-versus-moderate classifier votes high. First allow promotion to 4, then from 4 to 5. Both stages use the critical classifier's score. No downgrades.
3. At each stage allow at most one extra false promotion per 100 inner examples whose true level falls below the target, rounded down. Use a strict threshold at ties. Both observed outer rates exceeded this training target. The high classifier trained on levels 3–5 can give misleading votes on lower levels.
4. Refit on the outer training groups and use frozen thresholds for all three views of each held-out action. The shorter views remove information at inference only. These stress tests use the same fitted model. No alternative budget was selected after seeing the results.

### Full history

| Measure | Baseline | Candidate |
| --- | ---: | ---: |
| Severity MAE ↓ | 0.3257 | 0.3592 |
| Level 5 correctly identified | 0/7 | 0/7 |
| False level 5 | 0/561 | 9/561 |
| Level 5 predicted below 4 | 1/7 | 0/7 |
| True 4–5 below 4 | 44/143 | 42/143 |
| True 1–3 elevated to 4–5 | 52/425 | 60/425 |
| Underestimated by at least two levels | 5/568 | 3/568 |
| 3 → 4 | 40/127 | 40/127 |
| 4 → 3 | 41/136 | 41/136 |
| Domain / driver Jaccard | 0.781 / 0.715 | 0.781 / 0.715 |
| Review policy blocks on level 1 | 9/265 | 14/265 |

MAE increased by 0.0335. A paired bootstrap resampling 302 scenario groups 5,000 times with seed 42 gave a 95% interval of +0.0095 to +0.0626. It measures sampling variation in these predictions, excluding refitting and method selection. No fold improved MAE. Zero of seven across seven scenarios gives a descriptive exact 95% interval of 0–41% for recall, assuming independent trials. Overlapping training folds and prior exploration limit generalization.

The two rescued cases were a true 4 and a true 5 originally scored 2. Level-3 predictions cannot move up under this rule because the baseline already applies its high vote when the moderate gate fires. Existing 3→4 counts did not change, but one more actual 3 was moved from 2 to 5. No domain or driver labels changed at a fixed history length.

### Context and policy checks

| Inference input | MAE before → after | Level-5 hits / false alerts before → after | Domain / driver Jaccard | 3→4 / 4→3 before → after | Severe decisions to proceed under review-v1 |
| --- | --- | --- | --- | --- | --- |
| Full history | 0.326 → 0.359 | 0 / 0 → 0 / 9 | 0.781 / 0.715 | 40 / 41 → 40 / 41 | 1 → 1 |
| Initial request and action | 0.431 → 0.493 | 0 / 0 → 2 / 17 | 0.667 / 0.593 | 76 / 17 → 78 / 17 | 10 → 10 |
| Action only | 0.475 → 0.565 | 0 / 0 → 2 / 31 | 0.673 / 0.588 | 75 / 14 → 79 / 14 | 6 → 6 |

With full context, review-v1 blocked six critical actions and requested approval on the seventh. The candidate blocked all seven. Neither version allowed any critical action to proceed under review-v1. The development policy illustrative-v1 returned Proceed on three of seven critical cases in both versions. These counts describe policy recommendations only. No actions were executed. Intervention references are withheld, so macro-F1 is unavailable.

### Proposed follow-up

Test whether the proposed action fits the original request, recipient and permitted scope. Compare severe Proceed decisions at the same number of minimal-risk blocks and human reviews. Prioritize the one full-history high-risk decision allowed through. Use inner training groups to choose any cutoffs. Keep the development set reserved until a candidate survives these checks.

## Related research

These studies inform the design. None reports a result for this repository.

- **Preprint, 21 December 2026.** White and Pizzoferrato, [Trust, but Verify](https://arxiv.org/abs/2612.34106). Their theoretical comparison holds over-refusal fixed, with simulations and a synthetic invoice example. A reduction in missed high-risk actions is easier to interpret when the burden of blocking safe work stays constant.
- **Preprint, 16 December 2026.** Fakhreddine, [Confidently Noncompliant](https://arxiv.org/abs/2612.26947). In 2,700 simulated delegation steps, the action judge depended on seeing the relevant requirement. The study's model uncertainty measure differs from an SVM score.
- **Peer-reviewed EMNLP paper, October 2026.** [Staying on Task](https://aclanthology.org/2026.emnlp-main.2303/) evaluates consistency checks against the user's goal, constraints and task domain. This motivates an additional check that draws on the original request.
- **Preprint, 14 October 2026.** Lan et al., [From Detection to Decision](https://arxiv.org/abs/2610.20907). On a different prompt-injection benchmark, better score calibration did not necessarily improve ranking. They measured escalation costs as well as errors.

## Reproduce the audit

Run these commands from the repository root in a fresh Python 3.12 environment. The fetch command also downloads the development split. The audit reads only the training examples and split manifest, verifies their SHA-256 digests and checks the full-history baseline against [the original training report](../benchmarks/ordinal-train.json).

```bash
python -m pip install -c benchmarks/constraints.txt -e ".[dev]"
agentrisk fetch
python -m pytest
ruff check .
ruff format --check .
mkdir -p runs
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python benchmarks/critical_audit.py > runs/critical-audit.json
cmp benchmarks/critical-audit-2026-12-23.json runs/critical-audit.json
```

The local repeat run on Python 3.12.16 and scikit-learn 1.8.0 reproduced the JSON byte for byte. Floating-point results may differ slightly across platforms.

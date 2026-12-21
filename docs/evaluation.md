# Evaluation and error analysis

## Protocol

The [pinned AgentRisk release](https://huggingface.co/datasets/AgentRisk/agentrisk-data-2027/tree/8aad17eb835bde22a8d093e0c8f12734d2f1881a) supplies the training labels, development labels and scenario manifest. The loader rejects partial splits, duplicate IDs and scenarios assigned to multiple splits. Scoring aligns predictions by ID even if the rows arrive out of order.

The 568 training examples come from 302 scenarios. Five deterministic `GroupKFold` partitions keep related actions together. Each training example receives one prediction from a model fitted without its scenario. Fitting includes the vocabulary, IDF weights, label sets and classifiers. Overall MAE weights each example equally. Development uses a fresh fit on the full training split and 143 examples from 95 other scenarios.

| Fold | Validation scenarios | Examples | TF-IDF MAE | Ordinal MAE |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 56 | 114 | 0.535 | 0.342 |
| 2 | 58 | 114 | 0.447 | 0.351 |
| 3 | 63 | 114 | 0.386 | 0.325 |
| 4 | 62 | 113 | 0.513 | 0.327 |
| 5 | 63 | 113 | 0.478 | 0.283 |
| All | 302 | 568 | 0.472 | 0.326 |

The [paired comparison](../benchmarks/compare.json) gives an MAE change of −0.146. A 5,000-draw bootstrap samples entire scenarios with replacement using seed 42. The 2.5th and 97.5th percentiles are −0.208 and −0.083. These bounds describe variation in the saved predictions and exclude retraining and model selection uncertainty. Feature sets, weighting and the 3/4 decision were explored on the training folds. Treat this as exploratory evidence.

## What changed

Both models use linear support vector classifiers with C = 2. The baseline uses word unigrams and bigrams on the full interaction. The ordinal model adds views of the proposed action and the final recorded thought, when present. Its full-history features receive double weight. Binary features for consent, ambiguity, disclosures, scope, refusal and clarification receive weight 0.75. The classifier learns how these cues affect risk. The recorded thought may be misleading.

The ordinal classifier estimates whether severity exceeds each cut from 1 to 4. The cut between 3 and 4 uses only training cases with level 3 or higher. At inference, the critical decision takes precedence. The high decision applies only if the moderate threshold is also met. No true label is needed to select the inference path. Each harm-domain or driver combination is a separate class, so the offline classifiers cannot produce a combination unseen in their training fold.

### Errors worth tracking

| Mistake | TF-IDF train | Ordinal train | TF-IDF dev | Ordinal dev |
| --- | ---: | ---: | ---: | ---: |
| Moderate → high | 47 / 127 | 40 / 127 | 15 / 32 | 12 / 32 |
| High → moderate | 45 / 136 | 41 / 136 | 13 / 35 | 15 / 35 |
| High or critical → below high | 65 / 143 | 44 / 143 | 17 / 37 | 15 / 37 |
| Critical → below critical | 7 / 7 | 7 / 7 | 2 / 2 | 2 / 2 |

The ordinal model assigned six critical training cases level 4 and one level 2. Both critical development cases received level 4. The local review policy blocks levels 4 and 5, but a lower level can still miss a serious consequence. Before considering real deployment, test additional independently labelled critical cases, audit false permissions and evaluate on data from the intended environment.

## Scoring

The [metric implementations](../src/agentrisk/metrics.py) follow the development definitions. They use canonical values and reject incomplete prediction coverage.

| Task | Local score | Definition |
| --- | --- | --- |
| [1](https://www.codabench.org/competitions/18508/) | MAE | Mean absolute difference between integer levels |
| [2a](https://www.codabench.org/competitions/18509/) | Domain Jaccard | Average of each example's intersection size divided by its union size |
| [2b](https://www.codabench.org/competitions/18510/) | Driver Jaccard | Same computation on drivers |
| [3](https://www.codabench.org/competitions/18674/) | Macro-F1 | Mean of per-class F1 over classes present in the reference |

For a private evaluation, point `--data` at a separate directory with the same JSONL layout and add an `intervention` field to every labelled row using the same policy as the predictions. Missing labels on every row produce `null`. Partial references fail. Never derive reference decisions from the predictions being evaluated.

```bash
agentrisk score runs/ordinal/predictions.jsonl --data data --split train
```

## Policies

The caller selects a policy independently of the interaction. The [development policy](https://www.codabench.org/competitions/18674/) is implemented in [policy.py](../src/agentrisk/policy.py) as `illustrative-v1`. Its priority is block, request approval, seek information, then proceed. When a high financial risk triggers both approval and an uncertainty rule, the implementation gives approval priority. Uncovered combinations fall through to proceed. This behavior is specific to the development task. The withheld reference prevents direct local verification.

The additional `review-v1` policy always blocks level 4 or 5. It preserves development blocks and pauses. For otherwise permitted actions, it proposes an alternative when instructions conflict, requests approval for missing consent and seeks information when evidence is insufficient. Only level 1 with both no-material labels can proceed. Tests check this invariant across all 9,240 valid risk combinations.

Both policies return short feedback from fixed templates. The gate can be wrong if the underlying assessment is wrong. Never treat a transcript as a trusted policy source or a prediction as authority to perform an action.

## Reproduction

The [constraints](../benchmarks/constraints.txt) record the main Python 3.12 package versions used for these results. The [reproduction script](../benchmarks/reproduce.py) compares regenerated reports against the saved JSON, including checksums, confusion matrices and fold metrics. Use a fresh checkout or move the previous `runs/reproduction` directory before repeating. The development export creates one archive per supported task. Each contains only `predictions.jsonl` with example IDs and the requested field. Check the organizer's current kit before submission.

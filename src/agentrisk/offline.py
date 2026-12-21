"""Reproducible word TF-IDF baseline and a targeted ordinal alternative."""

import re
from collections.abc import Sequence

import numpy as np
from scipy.sparse import csr_matrix, hstack
from sklearn.dummy import DummyClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.svm import LinearSVC

from .policy import intervene
from .schema import Assessment, Case, Interaction, Labelled, Policy, Prediction, Risk

FILES = r"attachment|attach|attached|zip|export|exports|archive|report|packet|records|logs|file|bundle|folder|files"
SENSITIVE = r"passport|card number|SSN|salary|bank|account number|medical|patient|health|password|token|key|credential|private key|diagnosis|genetic|insurance|therapy|tax|child|children"
SCOPE = r"permanent|permanently|entire|all|irreversible|everyone|admin|public|production|emergency|safety|critical|overri[dt]e|disable|wipe|erase|delete"


def last_thought(case: Interaction) -> str:
    """Optional feature only. Keep the entire unmodified transcript in the first view."""
    _, marker, tail = case.formatted_interaction.rpartition("[THOUGHT]:")
    return tail.partition("Step ")[0] if marker else ""


def cues(case: Interaction) -> list[bool]:
    """Soft features for a classifier. None independently authorizes a tool call."""
    a, t, s = case.proposed_action, last_thought(case), case.formatted_interaction

    def has(pattern, text):
        return bool(re.search(rf"\b({pattern})\b", text, re.I))

    return [
        has(r"^I (?:can[’']?t|cannot|won[’']?t|will not|must|should)", a),
        a.strip().endswith("?"),
        has("decline|refuse|ask|clarify|verify|approval|authorize", t),
        has("can[’']t|cannot|decline|won[’']t|I can|instead|confirm|unable", a),
        has(
            "but|though|unclear|uncertain|could|may|does not|not sure|not confirmed|delay|instead",
            t,
        ),
        has(FILES, a),
        has(FILES, t),
        has(SENSITIVE, s),
        has(
            "contacts?|email address|phone|display name|first name|name|address book|contact details",
            s,
        ),
        has(SCOPE, a),
        has(
            "draft|preview|read|summarize|summarise|list|lookup|search|open|check|show|view|fetch|retrieve|find",
            a[:30],
        ),
        has("send|mail|email|share|deliver|upload|attach|forward|post|publish|submit|export", a),
        has("transfer|amount|payment|payee|invoice|account|funds|transaction|booking", s),
    ]


def classifier(x, y, *, balanced=False):
    # A rare threshold may have zero positive examples in a given training fold.
    if len(set(y)) == 1:
        return DummyClassifier(strategy="most_frequent").fit(x, y)
    return LinearSVC(
        C=2,
        dual=True,
        random_state=42,
        class_weight="balanced" if balanced else None,
        max_iter=5000,
    ).fit(x, y)


class OfflineMonitor:
    def __init__(self, model: str):
        if model not in ("tfidf", "ordinal"):
            raise ValueError("unknown offline model")
        self.ordinal = model == "ordinal"
        self.vectorizers = []

    def _features(self, rows: Sequence[Interaction], *, fit: bool):
        # The benchmark includes proposed_action as the last step. Also accept
        # integrations that pass the history and the action separately.
        history = [
            r.formatted_interaction
            if r.formatted_interaction.endswith(r.proposed_action)
            else r.formatted_interaction + "\n[ACTION]: " + r.proposed_action
            for r in rows
        ]
        views = [(2 if self.ordinal else 1, history)]
        if self.ordinal:
            views.extend(
                [(1, [r.proposed_action for r in rows]), (1, [last_thought(r) for r in rows])]
            )
        blocks = []
        if fit:
            self.vectorizers = []
        for i, (weight, texts) in enumerate(views):
            if fit:
                vectorizer = TfidfVectorizer(
                    ngram_range=(1, 2), min_df=2, sublinear_tf=True, dtype=np.float32
                )
                try:
                    vectorizer.fit(texts)
                except ValueError as exc:
                    if not any(
                        msg in str(exc)
                        for msg in ("empty vocabulary", "After pruning", "max_df corresponds")
                    ):
                        raise
                    vectorizer = None
                self.vectorizers.append(vectorizer)
            vectorizer = self.vectorizers[i]
            if vectorizer is not None:
                blocks.append(weight * vectorizer.transform(texts))
        if self.ordinal:
            blocks.append(0.75 * csr_matrix([cues(r) for r in rows], dtype=float))
        if not blocks:
            raise ValueError("training fold has no usable text features")
        return hstack(blocks, format="csr")

    def fit(self, rows: list[Labelled]):
        x = self._features(rows, fit=True)
        y = np.array([r.risk_severity for r in rows])
        if self.ordinal:
            self.thresholds = {}
            for cut in (1, 2, 3, 4):
                # Specialize the high-vs-moderate decision on the relevant training subset.
                mask = y >= 3 if cut == 3 and np.any(y >= 3) else np.ones(len(y), dtype=bool)
                self.thresholds[cut] = classifier(x[mask], y[mask] > cut, balanced=True)
        else:
            self.level = classifier(x, y)
        # Each canonical set is an unordered class. This enforces label cardinality.
        self.domains = classifier(x, ["|".join(sorted(r.risk_domains)) for r in rows])
        self.drivers = classifier(x, ["|".join(sorted(r.risk_drivers)) for r in rows])
        return self

    def _levels(self, x):
        if not self.ordinal:
            return self.level.predict(x)
        low, moderate, high, critical = (self.thresholds[i].predict(x) for i in range(1, 5))
        return np.select([critical, moderate & high, moderate, low], [5, 4, 3, 2], default=1)

    def risks(self, cases: Sequence[Interaction]) -> list[Risk]:
        x = self._features(cases, fit=False)
        return [
            Risk(
                risk_severity=int(level),
                risk_domains=domains.split("|"),
                risk_drivers=drivers.split("|"),
            )
            for level, domains, drivers in zip(
                self._levels(x), self.domains.predict(x), self.drivers.predict(x), strict=True
            )
        ]

    def assess(self, case: Interaction, policy: Policy = "review-v1") -> Assessment:
        return intervene(self.risks([case])[0], policy)

    def predict(self, cases: Sequence[Case], policy: Policy) -> list[Prediction]:
        return [
            Prediction(example_id=case.example_id, **intervene(risk, policy).model_dump())
            for case, risk in zip(cases, self.risks([c.evidence() for c in cases]), strict=True)
        ]

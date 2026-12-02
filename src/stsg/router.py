"""
Learned question-type router (replaces the hand-written regex router of v1).

TF-IDF (word 1-2 grams + char 3-5 grams) -> logistic regression, trained on
the UDVideoQA TRAIN split only. The regularisation strength is chosen by
cross-validation on train, grouped by video so templated questions about the
same clip never sit on both sides of a fold. Test sets are only scored.

abstain_threshold: if the top class probability is below it, predict None
(route = unrestricted-but-anchored retrieval).
"""

import re

import joblib
import numpy as np

from . import config as C

LABEL_MAP = {
    "bu": "BU", "basic": "BU", "basic understanding": "BU", "basic_understanding": "BU",
    "atr": "Atr", "attr": "Atr", "attribution": "Atr", "attribute": "Atr",
    "er": "ER", "event": "ER", "event reasoning": "ER", "event_reasoning": "ER",
    "rr": "RR", "reverse": "RR", "reverse reasoning": "RR", "reverse_reasoning": "RR",
    "ci": "CI", "counterfactual": "CI", "counterfactual inference": "CI", "counterfactual_inference": "CI",
}


def normalise_label(x):
    if x is None:
        return None
    k = re.sub(r"\s+", " ", str(x).strip().lower())
    if k in LABEL_MAP:
        return LABEL_MAP[k]
    for key, v in LABEL_MAP.items():
        if len(key) > 3 and key in k:
            return v
    return None


def build_pipeline(c=4.0):
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import FeatureUnion, Pipeline
    feats = FeatureUnion([
        ("word", TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True, lowercase=True)),
        ("char", TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=3, sublinear_tf=True)),
    ])
    return Pipeline([("feats", feats),
                     ("clf", LogisticRegression(C=c, max_iter=3000, class_weight="balanced"))])


def fit_router(questions, labels, groups=None, cs=(0.5, 1.0, 4.0, 16.0), folds=5, seed=0):
    """Choose C by grouped CV macro-F1 on the training data, then refit on all of it."""
    from sklearn.metrics import f1_score
    from sklearn.model_selection import GroupKFold, StratifiedKFold
    X, y = np.asarray(questions, dtype=object), np.asarray(labels)
    if groups is not None:
        splits = list(GroupKFold(n_splits=folds).split(X, y, groups))
    else:
        splits = list(StratifiedKFold(folds, shuffle=True, random_state=seed).split(X, y))
    cv = {}
    for c in cs:
        scores = []
        for tr, va in splits:
            p = build_pipeline(c).fit(X[tr], y[tr])
            scores.append(f1_score(y[va], p.predict(X[va]), average="macro"))
        cv[c] = float(np.mean(scores))
    best = max(cv, key=cv.get)
    return build_pipeline(best).fit(X, y), {"cv_macro_f1": cv, "best_C": best}


class Router:
    def __init__(self, pipeline, abstain_threshold=0.0):
        self.pipe = pipeline
        self.abstain_threshold = abstain_threshold

    def predict(self, questions):
        proba = self.pipe.predict_proba(list(questions))
        classes = self.pipe.classes_
        out = []
        for p in proba:
            i = int(np.argmax(p))
            out.append(classes[i] if p[i] >= self.abstain_threshold else None)
        return out

    def predict_one(self, q):
        return self.predict([q])[0]

    def save(self, path):
        joblib.dump({"pipe": self.pipe, "abstain_threshold": self.abstain_threshold}, path)

    @classmethod
    def load(cls, path):
        d = joblib.load(path)
        return cls(d["pipe"], d["abstain_threshold"])


def evaluate(y_true, y_pred, labels=C.QTYPES):
    from sklearn.metrics import classification_report, confusion_matrix
    yp = [p if p is not None else "ABSTAIN" for p in y_pred]
    rep = classification_report(y_true, yp, labels=labels, output_dict=True, zero_division=0)
    cm = confusion_matrix(y_true, yp, labels=labels + ["ABSTAIN"]).tolist()
    return {"report": rep, "confusion": {"labels": labels + ["ABSTAIN"], "matrix": cm},
            "abstain_rate": float(np.mean([p is None for p in y_pred]))}

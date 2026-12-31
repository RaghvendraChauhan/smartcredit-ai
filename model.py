"""
SmartCredit AI: training, evaluation and explanation.

The data is 9,545 real LendingClub loans from 2007 to 2010, each with its true
outcome. Every input is a ratio, count, score or category, never an amount of
money, so the model works in any currency.
"""
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix, precision_score, recall_score, roc_auc_score, roc_curve
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

DATA = Path(__file__).resolve().parent / "data" / "loans.csv"
NUMERIC = ["loan_to_income", "debt_ratio", "credit_score", "card_use", "inquiries",
           "late_payments", "public_records", "credit_years", "job_years"]
HOMES = ["rent", "mortgage", "own"]
PURPOSES = ["debt", "credit_card", "home", "business", "car", "education", "purchase", "other"]
LABELS = {
    "loan_to_income": "Loan compared with income", "debt_ratio": "Existing debt payments",
    "credit_score": "Credit score", "card_use": "Credit card limit used",
    "inquiries": "Recent credit enquiries", "late_payments": "Late payments",
    "public_records": "Bankruptcies or court records", "credit_years": "Length of credit history",
    "job_years": "Years in current job", "home": "Home", "purpose": "Loan purpose",
}
FIELDS = NUMERIC + ["home", "purpose"]
# Which way each number may push the risk: +1 only up, -1 only down. Without this,
# noise in the data can teach a model that a late payment is a good sign.
DIRECTION = {"loan_to_income": 1, "debt_ratio": 1, "credit_score": -1, "card_use": 1, "inquiries": 1,
             "late_payments": 1, "public_records": 1, "credit_years": -1, "job_years": -1}
SIGNS = [DIRECTION[c] for c in NUMERIC] + [0] * (len(HOMES) - 1 + len(PURPOSES) - 1)
DEFAULT_CUTOFF = 0.20


def encode(df: pd.DataFrame) -> np.ndarray:
    """Readable columns to the numeric matrix the models see."""
    out = df[NUMERIC].astype(float).copy()
    out["loan_to_income"] = np.log(out["loan_to_income"].clip(lower=0.001, upper=5))
    for h in HOMES[1:]:
        out["home_" + h] = (df["home"] == h).astype(float)
    for p in PURPOSES[1:]:
        out["purpose_" + p] = (df["purpose"] == p).astype(float)
    return out.to_numpy()


class SensibleLogistic(ClassifierMixin, BaseEstimator):
    """Logistic regression that drops any number whose weight has the wrong sign."""

    def __init__(self, C=0.3):
        self.C = C

    def fit(self, X, y):
        keep = np.ones(X.shape[1], bool)
        while True:
            self.model_ = LogisticRegression(C=self.C, max_iter=1000).fit(X[:, keep], y)
            weights = np.zeros(X.shape[1])
            weights[keep] = self.model_.coef_[0]
            wrong = weights * np.array(SIGNS) < 0
            if not wrong.any():
                self.keep_, self.classes_ = keep, self.model_.classes_
                return self
            # drop the worst offender, then fit again
            keep[np.argmax(np.where(wrong, np.abs(weights), -1))] = False

    def predict_proba(self, X):
        return self.model_.predict_proba(X[:, self.keep_])


def _specs():
    return {
        "logistic": ("Logistic regression", make_pipeline(
            SimpleImputer(strategy="median"), StandardScaler(), SensibleLogistic(C=0.3))),
        "forest": ("Random forest", make_pipeline(
            SimpleImputer(strategy="median"), RandomForestClassifier(
                n_estimators=200, min_samples_leaf=20, max_features=4, monotonic_cst=SIGNS, random_state=7))),
        "boosting": ("Gradient boosting", HistGradientBoostingClassifier(
            max_iter=90, learning_rate=0.045, max_leaf_nodes=6, l2_regularization=5, monotonic_cst=SIGNS, random_state=7)),
    }


class CreditModel:
    def __init__(self):
        self.df = pd.read_csv(DATA)
        y = self.df["defaulted"].to_numpy()
        X = encode(self.df)
        idx = np.arange(len(y))
        tr, te = train_test_split(idx, test_size=0.2, random_state=42, stratify=y)
        folds = StratifiedKFold(5, shuffle=True, random_state=42)
        self.models, self.report = {}, []
        self.y_test, self.test_prob = y[te], {}
        for key, (name, model) in _specs().items():
            cv = cross_val_score(model, X[tr], y[tr], cv=folds, scoring="roc_auc")
            model.fit(X[tr], y[tr])
            p = model.predict_proba(X[te])[:, 1]
            self.models[key], self.test_prob[key] = model, p
            flag = p >= DEFAULT_CUTOFF
            self.report.append({
                "key": key, "name": name, "cv_auc": round(float(cv.mean()), 3),
                "cv_spread": round(float(cv.std()), 3), "auc": round(float(roc_auc_score(y[te], p)), 3),
                "accuracy": round(float((flag == y[te]).mean()), 3),
                "precision": round(float(precision_score(y[te], flag, zero_division=0)), 3),
                "recall": round(float(recall_score(y[te], flag)), 3)})
        # Chosen by cross-validation on the training loans, never by the test loans.
        self.best = max(self.report, key=lambda r: r["cv_auc"])["key"]
        rng = np.random.default_rng(3)
        self.background = self.df.iloc[rng.choice(tr, 60, replace=False)].reset_index(drop=True)
        self.n_train, self.n_test, self.base_rate = len(tr), len(te), float(y.mean())
        self.range = {c: (float(self.df[c].quantile(0.002)), float(self.df[c].quantile(0.998))) for c in NUMERIC}
        self._norm = self.df[NUMERIC].std()

    def pick(self, key):
        return self.best if key in (None, "best") else key

    def predict(self, rows: pd.DataFrame, key=None) -> np.ndarray:
        return self.models[self.pick(key)].predict_proba(encode(rows))[:, 1]

    def explain(self, row: dict, key=None, rounds: int = 40) -> list:
        """Shapley values by sampling: how many points of default risk each fact adds.

        Each round swaps the applicant's facts, in random order, into a real past
        borrower. The average change from one fact is its share. Together the shares
        add up to the gap between this applicant and a typical one."""
        rng = np.random.default_rng(11)
        rows, orders = [], []
        for r in range(rounds):
            cur = self.background.iloc[r % len(self.background)][FIELDS].to_dict()
            order = rng.permutation(len(FIELDS))
            rows.append(dict(cur))
            for j in order:
                cur[FIELDS[j]] = row[FIELDS[j]]
                rows.append(dict(cur))
            orders.append(order)
        p = self.predict(pd.DataFrame(rows), key).reshape(rounds, len(FIELDS) + 1)
        share = np.zeros(len(FIELDS))
        for r, order in enumerate(orders):
            share[order] += np.diff(p[r])
        share /= rounds
        return sorted(({"field": f, "label": LABELS[f], "points": round(float(s) * 100, 2)}
                       for f, s in zip(FIELDS, share)), key=lambda d: -abs(d["points"]))

    def neighbours(self, row: dict, k: int = 200) -> dict:
        """What really happened to the most similar past loans."""
        d = np.zeros(len(self.df))
        for c, w in (("credit_score", 2.0), ("loan_to_income", 1.5), ("debt_ratio", 1.0),
                     ("card_use", 1.0), ("inquiries", 1.0)):
            d += w * ((self.df[c].fillna(self.df[c].median()) - row[c]) / self._norm[c]).to_numpy() ** 2
        near = self.df.iloc[np.argsort(d)[:k]]
        return {"count": k, "defaulted": int(near["defaulted"].sum())}

    def warnings(self, row: dict) -> list:
        return [f"{LABELS[c]} is outside what the model has seen, so treat this result with care."
                for c, (lo, hi) in self.range.items() if not lo <= row[c] <= hi]

    def largest_loan(self, row: dict, cutoff: float, key=None):
        """Biggest loan, as a share of income, that still passes the cut-off."""
        grid = np.linspace(0.02, min(row["loan_to_income"], self.range["loan_to_income"][1]), 40)
        p = self.predict(pd.DataFrame([{**row, "loan_to_income": g} for g in grid]), key)
        ok = grid[p < cutoff]
        return float(ok.max()) if len(ok) else None

    def performance(self, key=None, cutoff=DEFAULT_CUTOFF) -> dict:
        key = self.pick(key)
        p, y = self.test_prob[key], self.y_test
        fpr, tpr, _ = roc_curve(y, p)
        grid = np.linspace(0, 1, 41)
        tn, fp, fn, tp = confusion_matrix(y, p >= cutoff, labels=[0, 1]).ravel()
        bins = pd.qcut(p, 8, labels=False, duplicates="drop")
        edges = np.arange(0, 0.625, 0.025)
        cuts = np.arange(0.05, 0.505, 0.01)
        return {
            "key": key, "cutoff": cutoff, "n_test": len(y), "auc": round(float(roc_auc_score(y, p)), 3),
            "roc": {"x": grid.round(3).tolist(), "y": np.interp(grid, fpr, tpr).round(4).tolist()},
            "matrix": {"good_approved": int(tn), "good_declined": int(fp), "bad_approved": int(fn), "bad_declined": int(tp)},
            "calibration": [{"predicted": round(float(p[bins == b].mean()), 4), "actual": round(float(y[bins == b].mean()), 4)}
                            for b in np.unique(bins)],
            "spread": {"from": edges[:-1].round(3).tolist(), "repaid": np.histogram(p[y == 0], edges)[0].tolist(),
                       "defaulted": np.histogram(p[y == 1], edges)[0].tolist()},
            "cutoffs": [{"cutoff": round(float(c), 2), "approved": round(float((p < c).mean()), 4),
                         "default_rate": round(float(y[p < c].mean()), 4) if (p < c).any() else None} for c in cuts],
        }

    def importance(self, key=None) -> list:
        """AUC lost when one fact is shuffled among the test loans."""
        key = self.pick(key)
        if not hasattr(self, "_imp"):
            self._imp = {}
        if key not in self._imp:
            rng = np.random.default_rng(5)
            _, te = train_test_split(np.arange(len(self.df)), test_size=0.2, random_state=42, stratify=self.df["defaulted"])
            test = self.df.iloc[te].reset_index(drop=True)
            base = roc_auc_score(self.y_test, self.test_prob[key])
            rows = []
            for f in FIELDS:
                drops = []
                for _ in range(4):
                    t = test.copy()
                    t[f] = rng.permutation(t[f].to_numpy())
                    drops.append(base - roc_auc_score(self.y_test, self.predict(t, key)))
                rows.append({"label": LABELS[f], "drop": round(float(np.mean(drops)), 4)})
            self._imp[key] = sorted(rows, key=lambda r: -r["drop"])
        return self._imp[key]

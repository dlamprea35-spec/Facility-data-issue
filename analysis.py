"""Data mining functions for the classroom facility issue dashboard."""
import itertools
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, precision_recall_fscore_support
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import make_pipeline
from sklearn.svm import LinearSVC

MODELS = {
    "Naive Bayes": lambda: MultinomialNB(),
    "Logistic Regression": lambda: LogisticRegression(max_iter=1000),
    "Linear SVM": lambda: LinearSVC(),
}


# Priority tiers for the decision-support tab (adjust together with the adviser / General Services)
SCHEDULE_MIN = 0.50    # score above this  -> "Schedule inspection"
IMMEDIATE_MIN = 0.80   # score above this  -> "Immediate repair / inspection"


def load_data(path):
    df = pd.read_csv(path, parse_dates=["date_reported", "date_resolved"])
    df["month"] = df["date_reported"].dt.to_period("M").astype(str)
    return df


def train_classifiers(df, test_size=0.2, seed=42):
    """80/20 stratified split; returns metrics table, fitted pipelines, test data."""
    X, y = df["issue_description"], df["issue_category"]
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=test_size, stratify=y, random_state=seed)
    rows, fitted = [], {}
    for name, make in MODELS.items():
        pipe = make_pipeline(TfidfVectorizer(lowercase=True, ngram_range=(1, 2)), make())
        pipe.fit(Xtr, ytr)
        pred = pipe.predict(Xte)
        p, r, f, _ = precision_recall_fscore_support(yte, pred, average="weighted", zero_division=0)
        rows.append({"Model": name, "Accuracy": accuracy_score(yte, pred),
                     "Precision": p, "Recall": r, "F1-score": f})
        fitted[name] = (pipe, pred)
    metrics = pd.DataFrame(rows).round(3)
    return metrics, fitted, yte


def top_terms(pipe, n=5):
    """Most influential terms per category (Logistic Regression coefficients or NB log-probs)."""
    vec = pipe.steps[0][1]
    clf = pipe.steps[-1][1]
    terms = vec.get_feature_names_out()
    weights = clf.coef_ if hasattr(clf, "coef_") else clf.feature_log_prob_
    rows = []
    for i, label in enumerate(clf.classes_):
        w = weights[i] if len(clf.classes_) > 2 else weights[0]
        idx = w.argsort()[::-1][:n]
        rows.append({"Category": label, "Top terms": ", ".join(terms[idx])})
    return pd.DataFrame(rows)


def confusion(yte, pred):
    labels = sorted(set(yte) | set(pred))
    return pd.DataFrame(confusion_matrix(yte, pred, labels=labels), index=labels, columns=labels)


def build_transactions(df):
    """One transaction = the set of issue categories reported in one room in one month."""
    return df.groupby(["room", "month"])["issue_category"].apply(lambda s: sorted(set(s)))


def mine_rules(df, min_support=0.02, min_confidence=0.2):
    """Association rules (A -> B). Uses mlxtend Apriori if installed, else a pairwise fallback."""
    trans = build_transactions(df)
    n = len(trans)
    items = sorted({i for t in trans for i in t})
    try:
        from mlxtend.frequent_patterns import apriori, association_rules
        onehot = pd.DataFrame([{i: (i in t) for i in items} for t in trans])
        freq = apriori(onehot, min_support=min_support, use_colnames=True)
        rules = association_rules(freq, metric="confidence", min_threshold=min_confidence)
        rules = rules[(rules["antecedents"].apply(len) == 1) & (rules["consequents"].apply(len) == 1)]
        out = pd.DataFrame({
            "If issue": rules["antecedents"].apply(lambda s: next(iter(s))),
            "Then also": rules["consequents"].apply(lambda s: next(iter(s))),
            "Support": rules["support"], "Confidence": rules["confidence"], "Lift": rules["lift"],
        })
    except ImportError:
        sup = {i: sum(i in t for t in trans) / n for i in items}
        rows = []
        for a, b in itertools.permutations(items, 2):
            s_ab = sum(a in t and b in t for t in trans) / n
            if s_ab >= min_support and sup[a] > 0:
                conf = s_ab / sup[a]
                if conf >= min_confidence:
                    rows.append({"If issue": a, "Then also": b, "Support": s_ab,
                                 "Confidence": conf, "Lift": conf / sup[b]})
        out = pd.DataFrame(rows, columns=["If issue", "Then also", "Support", "Confidence", "Lift"])
    return out.sort_values("Lift", ascending=False).round(3).reset_index(drop=True)


def priority_scores(df, rules=None):
    """Transparent room priority score (Section 6.5 of the proposal).

    Components (each scaled 0 to 1):
      30% issue frequency        - total reports in the room
      25% urgency                - number of High-priority reports
      20% recurrence by location - number of distinct months with issues
      10% unresolved             - reports not yet resolved
      15% rule strength          - sum of (lift x number of months) in which the two issue
                                   types of a rule were reported together in THAT room
    """
    g = df.groupby(["building", "room"])
    out = g.agg(total_issues=("report_id", "count"),
                high_priority=("priority", lambda s: (s == "High").sum()),
                months_with_issues=("month", "nunique"),
                open_issues=("status", lambda s: (s != "Resolved").sum()),
                top_issue=("issue_category", lambda s: s.mode().iat[0]),
                cats=("issue_category", lambda s: set(s))).reset_index()

    # Rule strength + co-occurring pairs, specific to each room: a rule counts for a room only
    # when both issue types were reported together in the SAME month in THAT room.
    # strength = sum over issue pairs of (lift x months the pair co-occurred in the room).
    strong = {}
    if rules is not None and not rules.empty:
        for _, r in rules.iterrows():
            key = frozenset([r["If issue"], r["Then also"]])
            strong[key] = max(strong.get(key, 0), r["Lift"])  # A->B and B->A count once
    room_tx = {room: [set(t) for t in grp]
               for room, grp in build_transactions(df).groupby(level="room")}
    strengths, pairs = [], []
    for room in out["room"]:
        tx = room_tx.get(room, [])
        hits = []
        for key, lift in strong.items():
            n = sum(key <= t for t in tx)
            if n:
                hits.append((lift * n, " + ".join(sorted(key)), n))
        hits.sort(reverse=True)
        strengths.append(sum(h[0] for h in hits))
        pairs.append("; ".join(f"{name} ({n}x)" for _, name, n in hits[:2]))
    out["rule_strength"] = strengths
    out["co_occurring_issues"] = pairs

    for c in ["total_issues", "high_priority", "months_with_issues", "open_issues", "rule_strength"]:
        out[c + "_n"] = out[c] / max(out[c].max(), 1e-9)
    out["priority_score"] = (0.30 * out["total_issues_n"] + 0.25 * out["high_priority_n"]
                             + 0.20 * out["months_with_issues_n"] + 0.10 * out["open_issues_n"]
                             + 0.15 * out["rule_strength_n"]).round(3)
    out["action"] = pd.cut(out["priority_score"], [-1, SCHEDULE_MIN, IMMEDIATE_MIN, 2],
                           labels=["Routine monitoring", "Schedule inspection", "Immediate repair / inspection"])

    def suggest(r):
        if r["top_issue"] == "Other":
            tip = "Inspect the room to identify the unclassified recurring issue"
        else:
            tip = f"Prioritize {r['top_issue']} repairs"
        if r["co_occurring_issues"]:
            tip += f"; bundle {r['co_occurring_issues'].split(';')[0].split(' (')[0]} checks in one visit"
        if r["open_issues"] > 0:
            tip += f"; close {int(r['open_issues'])} open report(s)"
        return tip
    out["suggested_action"] = out.apply(suggest, axis=1)
    out["rank"] = out["priority_score"].rank(ascending=False, method="first").astype(int)
    drop = [c for c in out if c.endswith("_n")] + ["cats"]
    return out.drop(columns=drop).sort_values("priority_score", ascending=False).reset_index(drop=True)


def category_trend(df, months=6):
    """Compare the latest N calendar months with the N months before, per issue category.

    Uses calendar months (a month with no reports counts as 0) so filters do not shift the windows."""
    periods = list(pd.period_range(df["month"].min(), df["month"].max(), freq="M").astype(str))
    if len(periods) < 2 * months:
        months = max(len(periods) // 2, 1)
    recent, prev = periods[-months:], periods[-2 * months:-months]
    a = df[df["month"].isin(recent)]["issue_category"].value_counts()
    b = df[df["month"].isin(prev)]["issue_category"].value_counts()
    t = pd.DataFrame({"Previous period": b, "Latest period": a}).fillna(0).astype(int)
    t["Change"] = t["Latest period"] - t["Previous period"]
    t["Change (%)"] = (t["Change"] / t["Previous period"].where(t["Previous period"] > 0) * 100).round(1)
    return t.sort_values("Change", ascending=False).reset_index().rename(columns={"index": "Category", "issue_category": "Category"})

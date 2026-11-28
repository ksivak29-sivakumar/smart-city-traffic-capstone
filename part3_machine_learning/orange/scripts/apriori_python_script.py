# Paste into Orange's core "Python Script" widget (no add-on needed). Input: File -> traffic_association_items.tab. Output: rules table.
# Pure NumPy/itertools Apriori. An item is "column == 1". Thresholds below mirror the Python part of the project.
from itertools import combinations
import numpy as np

MIN_SUPPORT, MIN_CONFIDENCE, MIN_LIFT, MAX_LEN = 0.02, 0.60, 1.20, 3


def apriori_rules(B, names, min_support=MIN_SUPPORT, min_conf=MIN_CONFIDENCE, min_lift=MIN_LIFT, max_len=MAX_LEN):
    """B: boolean matrix (rows x items). Returns list of (antecedent, consequent, support, confidence, lift)."""
    n = len(B)
    sup = {}
    level = {(j,): B[:, j].mean() for j in range(B.shape[1])}
    level = {k: v for k, v in level.items() if v >= min_support}
    while level:
        sup.update(level)
        if len(next(iter(level))) >= max_len:
            break
        keys = sorted(level)
        cand = {tuple(sorted(set(a) | set(b))) for a, b in combinations(keys, 2) if len(set(a) | set(b)) == len(a) + 1}
        level = {}
        for c in cand:
            s = B[:, list(c)].all(axis=1).mean()
            if s >= min_support:
                level[c] = s
    rules = []
    for items, s in sup.items():
        if len(items) < 2:
            continue
        for k in range(1, len(items)):
            for ante in combinations(items, k):
                cons = tuple(i for i in items if i not in ante)
                conf = s / sup[ante]
                lift = conf / sup[cons] if cons in sup else conf / B[:, list(cons)].all(axis=1).mean()
                if conf >= min_conf and lift >= min_lift:
                    rules.append((" AND ".join(names[i] for i in ante), " AND ".join(names[i] for i in cons), s, conf, lift))
    return sorted(rules, key=lambda r: -r[4])


if __name__ == "__main__" or "in_data" in globals():
    if "in_data" in globals():                                   # running inside Orange's Python Script widget
        from Orange.data import Table, Domain, ContinuousVariable, StringVariable
        names = [v.name for v in in_data.domain.attributes]
        B = np.asarray(in_data.X) == 1                           # discrete 0/1 -> index of value "1"
        rules = apriori_rules(B, names)
        domain = Domain([ContinuousVariable(c) for c in ("support", "confidence", "lift")], metas=[StringVariable("rule")])
        X = np.array([[r[2], r[3], r[4]] for r in rules]) if rules else np.empty((0, 3))
        M = np.array([[f"{r[0]}  =>  {r[1]}"] for r in rules], dtype=object) if rules else np.empty((0, 1), dtype=object)
        out_data = Table.from_numpy(domain, X, metas=M)
        print(f"{len(rules)} rules (support>={MIN_SUPPORT}, confidence>={MIN_CONFIDENCE}, lift>={MIN_LIFT})")

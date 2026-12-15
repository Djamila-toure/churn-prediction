import json
import sys
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (ConfusionMatrixDisplay, average_precision_score, f1_score,
                             roc_auc_score)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

sys.path.insert(0, str(Path(__file__).parent))
from data import generate  # noqa: E402

NUM = ["anciennete_mois", "facture_mensuelle", "appels_support", "facture_dematerialisee"]
CAT = ["contrat", "internet"]
OUT = Path(__file__).resolve().parent.parent / "results"


def build(model):
    pre = ColumnTransformer([("num", StandardScaler(), NUM),
                             ("cat", OneHotEncoder(handle_unknown="ignore"), CAT)])
    return Pipeline([("pre", pre), ("model", model)])


def main():
    OUT.mkdir(exist_ok=True)
    df = generate()
    X, y = df[NUM + CAT], df["depart"]
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.25, stratify=y, random_state=0)
    models = {"regression_logistique": LogisticRegression(max_iter=1000, class_weight="balanced"),
              "gradient_boosting": HistGradientBoostingClassifier(random_state=0)}
    res, fitted = {}, {}
    for name, m in models.items():
        pipe = build(m).fit(Xtr, ytr)
        proba = pipe.predict_proba(Xte)[:, 1]
        res[name] = {"roc_auc": round(roc_auc_score(yte, proba), 4),
                     "pr_auc": round(average_precision_score(yte, proba), 4),
                     "f1_seuil_0.5": round(f1_score(yte, proba >= 0.5), 4)}
        fitted[name] = pipe
    res["taux_depart_test"] = round(float(yte.mean()), 4)
    (OUT / "metrics.json").write_text(json.dumps(res, indent=2, ensure_ascii=False))
    best = max(fitted, key=lambda k: res[k]["roc_auc"])
    joblib.dump(fitted[best], OUT / "model.joblib")
    fig, ax = plt.subplots(figsize=(4, 4))
    ConfusionMatrixDisplay.from_estimator(fitted[best], Xte, yte, ax=ax)
    ax.set_title(f"Matrice de confusion ({best})")
    fig.tight_layout()
    fig.savefig(OUT / "confusion_matrix.png", dpi=120)
    print(json.dumps(res, indent=2, ensure_ascii=False), "\nmeilleur modèle :", best)


if __name__ == "__main__":
    main()

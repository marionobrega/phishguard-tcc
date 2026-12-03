"""Diagnóstico exploratório: CV repetida por hostname, AP, calibração e limiares.
Não usa os resultados para declarar superioridade ou um teste intocado.
"""

from pathlib import Path
import json, platform
import numpy as np, pandas as pd, sklearn
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from urllib.parse import urlsplit
from sklearn.base import clone
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.metrics import (
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    average_precision_score,
    brier_score_loss,
    log_loss,
    precision_recall_curve,
)
from sklearn.calibration import calibration_curve
from experimento_urls import load_dataset

P = Path(__file__).resolve().parent
O = P / "resultados/avaliacao_repetida"
O.mkdir(exist_ok=True)
F = P.parent / "figuras"
d = load_dataset()
X = d.drop(columns=["url", "label"])
y = d.label.to_numpy()
groups = d.url.map(lambda s: urlsplit(s).hostname).to_numpy()
models = {
    "Regressão Logística": make_pipeline(
        StandardScaler(), LogisticRegression(max_iter=3000, random_state=42)
    ),
    "Random Forest": RandomForestClassifier(
        n_estimators=400,
        min_samples_leaf=2,
        class_weight="balanced",
        random_state=42,
        n_jobs=2,
    ),
    "SVM (RBF)": make_pipeline(
        StandardScaler(), SVC(probability=True, random_state=42)
    ),
}
rows = []
preds = []
summary = []
curves = {}
for name, model in models.items():
    scores = np.zeros((3, len(d)))
    for rep, seed in enumerate([42, 43, 44]):
        for fold, (tr, te) in enumerate(
            StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=seed).split(
                X, y, groups
            )
        ):
            assert not set(groups[tr]) & set(groups[te])
            m = clone(model).fit(X.iloc[tr], y[tr])
            s = m.predict_proba(X.iloc[te])[:, 1]
            scores[rep, te] = s
            z = s >= 0.5
            rows.append(
                dict(
                    modelo=name,
                    repeticao=rep + 1,
                    dobra=fold + 1,
                    n_teste=len(te),
                    f1=f1_score(y[te], z),
                    ap=average_precision_score(y[te], s),
                    brier=brier_score_loss(y[te], s),
                )
            )
        z = scores[rep] >= 0.5
        for i in range(len(d)):
            preds.append(
                dict(
                    modelo=name,
                    repeticao=rep + 1,
                    linha=i,
                    rotulo=int(y[i]),
                    score=float(scores[rep, i]),
                )
            )
    rr = [x for x in rows if x["modelo"] == name]
    summary.append(
        dict(
            modelo=name,
            f1_media=np.mean([x["f1"] for x in rr]),
            f1_dp=np.std([x["f1"] for x in rr], ddof=1),
            ap_media=np.mean([average_precision_score(y, s) for s in scores]),
            brier_media=np.mean([brier_score_loss(y, s) for s in scores]),
            logloss_media=np.mean([log_loss(y, s) for s in scores]),
        )
    )
    curves[name] = scores[0]
    print(name, summary[-1], flush=True)
pd.DataFrame(rows).to_csv(O / "dobras.csv", index=False)
pd.DataFrame(summary).to_csv(O / "resumo.csv", index=False)
pd.DataFrame(preds).to_csv(O / "predicoes_oof.csv", index=False)
# Fixed first repetition for curves: never select most favorable repetition.
fig, axes = plt.subplots(1, 2, figsize=(10, 4))
thresholds = []
for name, s in curves.items():
    prec, rec, _ = precision_recall_curve(y, s)
    axes[0].plot(rec, prec, label=name)
    obs, prob = calibration_curve(y, s, n_bins=6, strategy="quantile")
    axes[1].plot(prob, obs, "o-", label=name)
    for t in np.linspace(0, 1, 101):
        z = s >= t
        neg = y == 0
        thresholds.append(
            dict(
                modelo=name,
                limiar=t,
                precisao=precision_score(y, z, zero_division=0),
                recall=recall_score(y, z),
                f1=f1_score(y, z),
                fpr=np.mean(z[neg]),
            )
        )
axes[0].set(xlabel="Recall", ylabel="Precisão", ylim=(0, 1.03))
axes[1].plot([0, 1], [0, 1], "k--")
axes[1].set(
    xlabel="Probabilidade média prevista", ylabel="Fração observada de phishing"
)
axes[0].legend(fontsize=8)
fig.tight_layout()
fig.savefig(F / "pr_calibracao.pdf")
plt.close(fig)
a = pd.DataFrame(thresholds)
a.to_csv(O / "limiares.csv", index=False)
fig, axes = plt.subplots(1, 3, figsize=(12, 3.5))
for ax, (name, _) in zip(axes, models.items()):
    k = a[a.modelo == name]
    for col in ["precisao", "recall", "f1", "fpr"]:
        ax.plot(k.limiar, k[col], label=col)
    ax.set(title=name, xlabel="Limiar", ylim=(-0.02, 1.03))
    ax.legend(fontsize=7)
fig.tight_layout()
fig.savefig(F / "curvas_limiares.pdf")
plt.close(fig)
s = "\\begin{table}[H]\\centering\\small\n\\caption{CV repetida por hostname: diagnóstico exploratório}\\label{tab:cv-repetida}\n\\begin{tabular}{lrrrr}\\toprule Modelo&F1 médio&DP&AP média&Brier médio\\\\\\midrule\n"
for r in summary:
    s += (
        r["modelo"]
        + "&"
        + "&".join(
            f"{r[k]:.4f}".replace(".", ",")
            for k in ["f1_media", "f1_dp", "ap_media", "brier_media"]
        )
        + "\\\\\n"
    )
s += "\\bottomrule\\end{tabular}\n"
s += "\\fonte{Elaborada pelo autor a partir de \\path{avaliacao_repetida/dobras.csv}.}\n"
s += "\\end{table}\n"
(O / "tabela.tex").write_text(s)
(O / "protocolo.json").write_text(
    json.dumps(
        dict(
            data_execucao="2026-09-28",
            python=platform.python_version(),
            sklearn=sklearn.__version__,
            n=len(d),
            sementes=[42, 43, 44],
            dobras=5,
            agrupamento="hostname; não domínio registrável",
            ajuste_hiperparametros=False,
            limiar=0.5,
            curvas="Primeira repetição fixada previamente",
            interpretacao="Diagnóstico posterior no snapshot conhecido; não CV aninhada, não teste intocado. DP das dobras não é intervalo de confiança.",
            calibracao="Somente avaliação das probabilidades; não recalibração",
            ap="average_precision_score, não integração trapezoidal",
        ),
        ensure_ascii=False,
        indent=2,
    )
)

trap = []
for (name, rep), g in pd.DataFrame(preds).groupby(["modelo", "repeticao"]):
    pr, rec, _ = precision_recall_curve(g.rotulo, g.score)
    trap.append(
        dict(
            modelo=name,
            repeticao=int(rep),
            pr_auc_trapezoidal=float(np.trapezoid(pr[::-1], rec[::-1])),
        )
    )
pd.DataFrame(trap).to_csv(O / "pr_auc_trapezoidal.csv", index=False)

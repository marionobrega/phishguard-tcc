"""Auditoria exploratória offline; não transforma o snapshot em teste novo."""

import json
import platform
from datetime import datetime, timezone
from urllib.parse import urlsplit

import numpy as np
import sklearn
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import StratifiedGroupKFold, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from experimento_urls import RESULTS, SEED, load_dataset, sha256, DATA, url_features


def metrics(y, pred, score=None):
    return {
        "n_teste": len(y),
        "acuracia": float(accuracy_score(y, pred)),
        "precisao": float(precision_score(y, pred, zero_division=0)),
        "recall": float(recall_score(y, pred, zero_division=0)),
        "f1": float(f1_score(y, pred, zero_division=0)),
        "average_precision": (
            None if score is None else float(average_precision_score(y, score))
        ),
        "matriz_TN_FP_FN_TP": confusion_matrix(y, pred, labels=[0, 1]).ravel().tolist(),
    }


def main():
    data = load_dataset()
    names = [c for c in data if c not in ("url", "label")]
    x, y = data[names], data.label
    train, test = train_test_split(
        np.arange(len(y)), test_size=0.25, stratify=y, random_state=SEED
    )
    hosts = data.url.map(lambda u: (urlsplit(u).hostname or "").lower())
    results = {}
    dummy = DummyClassifier(strategy="most_frequent").fit(x.iloc[train], y.iloc[train])
    results["dummy_aleatorio"] = metrics(y.iloc[test], dummy.predict(x.iloc[test]))
    # Critério fixado para diagnosticar construção; nunca um detector de produção.
    results["regra_caminho_maior_1"] = metrics(
        y.iloc[test], (x.iloc[test].path_length > 1).astype(int)
    )
    logistic = make_pipeline(
        StandardScaler(), LogisticRegression(max_iter=3000, random_state=SEED)
    )
    logistic.fit(x.iloc[train], y.iloc[train])
    results["logistica_24_aleatorio"] = metrics(
        y.iloc[test],
        logistic.predict(x.iloc[test]),
        logistic.predict_proba(x.iloc[test])[:, 1],
    )
    # Reconstrução homogênea sem caminho, query ou esquema de origem.
    host_x = type(x)([url_features("https://" + h + "/") for h in hosts])[names]
    host_model = make_pipeline(
        StandardScaler(), LogisticRegression(max_iter=3000, random_state=SEED)
    )
    host_model.fit(host_x.iloc[train], y.iloc[train])
    results["logistica_host_aleatorio"] = metrics(
        y.iloc[test],
        host_model.predict(host_x.iloc[test]),
        host_model.predict_proba(host_x.iloc[test])[:, 1],
    )
    grouped = StratifiedGroupKFold(n_splits=4, shuffle=True, random_state=SEED)
    gtrain, gtest = next(grouped.split(x, y, groups=hosts))
    assert not (set(hosts.iloc[gtrain]) & set(hosts.iloc[gtest]))
    group_model = make_pipeline(
        StandardScaler(), LogisticRegression(max_iter=3000, random_state=SEED)
    )
    group_model.fit(x.iloc[gtrain], y.iloc[gtrain])
    results["logistica_24_grupo_hostname"] = metrics(
        y.iloc[gtest],
        group_model.predict(x.iloc[gtest]),
        group_model.predict_proba(x.iloc[gtest])[:, 1],
    )
    report = {
        "execucao_utc": datetime.now(timezone.utc).isoformat(),
        "python": platform.python_version(),
        "sklearn": sklearn.__version__,
        "seed": SEED,
        "n": len(data),
        "hosts_unicos": int(hosts.nunique()),
        "hosts_compartilhados_holdout_aleatorio": len(
            set(hosts.iloc[train]) & set(hosts.iloc[test])
        ),
        "hosts_compartilhados_holdout_agrupado": 0,
        "phishing_caminho_maior_1": int(((x.path_length > 1) & (y == 1)).sum()),
        "negativos_caminho_maior_1": int(((x.path_length > 1) & (y == 0)).sum()),
        "n_treino_agrupado": len(gtrain),
        "n_teste_agrupado": len(gtest),
        "sha256": {
            p.name: sha256(p) for p in [DATA / "openphish.txt", DATA / "tranco.zip"]
        },
        "nota": "Analise post-hoc; agrupamento por hostname, nao por dominio registravel, campanha ou tempo; AP nao e area trapezoidal PR.",
        "resultados": results,
    }
    (RESULTS / "auditoria.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    labels = {
        "dummy_aleatorio": "Classe majoritária",
        "regra_caminho_maior_1": "Regra: caminho maior que 1",
        "logistica_24_aleatorio": "Logística: URL completa",
        "logistica_host_aleatorio": "Logística: apenas host",
        "logistica_24_grupo_hostname": "Logística: teste por host",
    }
    lines = [
        r"\begin{table}[H]\centering\small",
        r"\caption{Auditoria exploratória: controles e mudança de representação}",
        r"\begin{tabular}{lrrrr}\toprule Condição&$n$ teste&Acc.&F1&AP\\\midrule",
    ]
    for key, row in results.items():
        ap = (
            "---"
            if row["average_precision"] is None
            else f'{row["average_precision"]:.4f}'.replace(".", ",")
        )
        lines.append(
            f'{labels[key]} & {row["n_teste"]} & {row["acuracia"]:.4f} & {row["f1"]:.4f} & {ap} '.replace(
                ".", ","
            )
            + r"\\"
        )
    lines.extend(
        [
            r"\bottomrule\end{tabular}\label{tab:auditoria}",
            r"\fonte{Elaborada pelo autor a partir de \path{auditoria.json}.}",
            r"\end{table}",
        ]
    )
    (RESULTS / "auditoria_tabela.tex").write_text("\n".join(lines), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

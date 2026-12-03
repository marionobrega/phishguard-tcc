#!/usr/bin/env python3
"""Prova de conceito: classificacao de URLs por atributos lexicais.

O programa nunca acessa as URLs. Ele usa somente as strings do OpenPhish e
dominios da lista Tranco, registra hashes e horario das fontes e gera tabelas e
figuras que podem ser reproduzidas no TCC.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
from pathlib import Path
from urllib.parse import parse_qsl, urlsplit
from zipfile import ZipFile

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, cross_validate, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC


ROOT = Path(__file__).resolve().parent
DATA = ROOT / "dados"
RESULTS = ROOT / "resultados"
FIGURES = ROOT.parent / "figuras"
RESULTS.mkdir(parents=True, exist_ok=True)
FIGURES.mkdir(parents=True, exist_ok=True)
SEED = 42
N_PER_CLASS = 300
SUSPICIOUS = (
    "login", "signin", "verify", "verification", "secure", "account", "update",
    "bank", "wallet", "password", "credential", "confirm", "support", "webscr",
    "invoice", "payment", "recover", "bonus", "gift", "auth", "cliente",
)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def entropy(text: str) -> float:
    if not text:
        return 0.0
    _, counts = np.unique(list(text), return_counts=True)
    probabilities = counts / counts.sum()
    return float(-(probabilities * np.log2(probabilities)).sum())


def url_features(raw: str) -> dict[str, float]:
    candidate = raw.strip()
    normalized = candidate if "://" in candidate else f"https://{candidate}"
    parsed = urlsplit(normalized)
    host = (parsed.hostname or "").lower()
    path = parsed.path or ""
    query = parsed.query or ""
    complete = normalized.lower()
    host_parts = [piece for piece in host.split(".") if piece]
    digits = sum(character.isdigit() for character in complete)
    letters = sum(character.isalpha() for character in complete)
    ip_pattern = re.compile(r"^(?:\d{1,3}\.){3}\d{1,3}$")
    return {
        "url_length": len(complete),
        "host_length": len(host),
        "path_length": len(path),
        "query_length": len(query),
        "dots": complete.count("."),
        "hyphens": complete.count("-"),
        "at_signs": complete.count("@"),
        "slashes": complete.count("/"),
        "question_marks": complete.count("?"),
        "equals": complete.count("="),
        "ampersands": complete.count("&"),
        "underscores": complete.count("_"),
        "percent_signs": complete.count("%"),
        "subdomains": max(0, len(host_parts) - 2),
        "digit_ratio": digits / max(1, len(complete)),
        "letter_ratio": letters / max(1, len(complete)),
        "host_is_ip": float(bool(ip_pattern.match(host))),
        "uses_https": float(parsed.scheme.lower() == "https"),
        "explicit_port": float(parsed.port is not None),
        "punycode": float("xn--" in host),
        "suspicious_terms": sum(term in complete for term in SUSPICIOUS),
        "query_parameters": len(parse_qsl(query, keep_blank_values=True)),
        "tld_length": len(host_parts[-1]) if host_parts else 0,
        "entropy": entropy(complete),
    }


def load_dataset() -> pd.DataFrame:
    malicious_file = DATA / "openphish.txt"
    tranco_file = DATA / "tranco.zip"
    malicious = [line.strip() for line in malicious_file.read_text(encoding="utf-8").splitlines() if line.strip()]
    with ZipFile(tranco_file) as archive:
        member = archive.namelist()[0]
        with archive.open(member) as stream:
            tranco = pd.read_csv(stream, header=None, names=["rank", "domain"])
    legitimate = [f"https://{domain}/" for domain in tranco["domain"].head(N_PER_CLASS)]
    malicious = malicious[:N_PER_CLASS]
    frame = pd.DataFrame(
        {"url": malicious + legitimate, "label": [1] * len(malicious) + [0] * len(legitimate)}
    )
    frame = frame.drop_duplicates(subset=["url"]).sample(frac=1, random_state=SEED).reset_index(drop=True)
    feature_frame = pd.DataFrame([url_features(url) for url in frame["url"]])
    return pd.concat([frame, feature_frame], axis=1)


def main() -> None:
    dataset = load_dataset()
    feature_names = [column for column in dataset.columns if column not in ("url", "label")]
    x = dataset[feature_names]
    y = dataset["label"]
    x_train, x_test, y_train, y_test = train_test_split(
        x, y, test_size=0.25, stratify=y, random_state=SEED
    )
    folds = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    scorers = {"accuracy": "accuracy", "precision": "precision", "recall": "recall", "f1": "f1", "roc_auc": "roc_auc"}
    models = {
        "Regressao Logistica": Pipeline([("scale", StandardScaler()), ("model", LogisticRegression(max_iter=3000, random_state=SEED))]),
        "SVM (RBF)": Pipeline([("scale", StandardScaler()), ("model", SVC(kernel="rbf", probability=True, random_state=SEED))]),
        "Random Forest": RandomForestClassifier(n_estimators=400, min_samples_leaf=2, class_weight="balanced", random_state=SEED, n_jobs=-1),
    }
    rows = []
    fitted = {}
    for name, model in models.items():
        cv = cross_validate(model, x_train, y_train, cv=folds, scoring=scorers, n_jobs=-1)
        model.fit(x_train, y_train)
        fitted[name] = model
        prediction = model.predict(x_test)
        probability = model.predict_proba(x_test)[:, 1]
        rows.append(
            {
                "modelo": name,
                "cv_f1_media": cv["test_f1"].mean(),
                "cv_f1_desvio": cv["test_f1"].std(),
                "acuracia_teste": accuracy_score(y_test, prediction),
                "precisao_teste": precision_score(y_test, prediction),
                "recall_teste": recall_score(y_test, prediction),
                "f1_teste": f1_score(y_test, prediction),
                "auc_teste": roc_auc_score(y_test, probability),
            }
        )
    # O conjunto de teste não participa da escolha do modelo.
    metrics = pd.DataFrame(rows).sort_values("cv_f1_media", ascending=False)
    metrics.to_csv(RESULTS / "metricas_modelos.csv", index=False, float_format="%.6f")
    dataset.drop(columns="url").to_csv(RESULTS / "dataset_atributos.csv", index=False)

    best_name = metrics.iloc[0]["modelo"]
    best_model = fitted[best_name]
    best_pred = best_model.predict(x_test)
    cm = confusion_matrix(y_test, best_pred)
    pd.DataFrame(cm, index=["legitimo_real", "phishing_real"], columns=["legitimo_pred", "phishing_pred"]).to_csv(RESULTS / "matriz_confusao.csv")

    sns.set_theme(style="whitegrid")
    fig, ax = plt.subplots(figsize=(8.2, 4.8))
    melted = metrics.melt(id_vars="modelo", value_vars=["precisao_teste", "recall_teste", "f1_teste", "auc_teste"], var_name="metrica", value_name="valor")
    melted["metrica"] = melted["metrica"].map({
        "precisao_teste": "Precisão",
        "recall_teste": "Recall",
        "f1_teste": "F1-score",
        "auc_teste": "AUC",
    })
    melted["modelo"] = melted["modelo"].replace({"Regressao Logistica": "Regressão Logística"})
    sns.barplot(data=melted, x="valor", y="modelo", hue="metrica", ax=ax)
    ax.set(xlim=(0, 1.02), xlabel="Valor no conjunto de teste", ylabel="")
    ax.legend(title="Métrica", loc="lower right")
    fig.tight_layout()
    fig.savefig(FIGURES / "resultados_modelos.pdf", bbox_inches="tight")
    fig.savefig(FIGURES / "resultados_modelos.png", dpi=220, bbox_inches="tight")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(5.4, 4.6))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", cbar=False, ax=ax, xticklabels=["Legítima", "Phishing"], yticklabels=["Legítima", "Phishing"])
    ax.set(xlabel="Classe predita", ylabel="Classe real", title="Matriz de confusão — " + best_name.replace("Regressao Logistica", "Regressão Logística"))
    fig.tight_layout()
    fig.savefig(FIGURES / "matriz_confusao.pdf", bbox_inches="tight")
    fig.savefig(FIGURES / "matriz_confusao.png", dpi=220, bbox_inches="tight")
    plt.close(fig)

    metadata = {
        "seed": SEED,
        "n_total": int(len(dataset)),
        "n_phishing": int((dataset.label == 1).sum()),
        "n_legitimas": int((dataset.label == 0).sum()),
        "split_teste": 0.25,
        "validacao_cruzada": "StratifiedKFold(n_splits=5, shuffle=True, random_state=42)",
        "modelo_selecionado_por_f1_cv": best_name,
        "nota_auditoria": "Analise exploratoria; o teste nao constitui avaliacao confirmatoria externa independente.",
        "fontes": {
            "openphish": {"arquivo": str(DATA / "openphish.txt"), "sha256": sha256(DATA / "openphish.txt")},
            "tranco": {"arquivo": str(DATA / "tranco.zip"), "sha256": sha256(DATA / "tranco.zip")},
        },
        "data_obtencao_fontes": "2026-09-15",
        "limitacao_principal": "Amostra pequena e fontes com vies de construcao; resultados nao representam desempenho em producao.",
    }
    (RESULTS / "metadados_experimento.json").write_text(json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8")
    print(metrics.to_string(index=False))
    print(json.dumps(metadata, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

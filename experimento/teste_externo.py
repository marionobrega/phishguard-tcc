#!/usr/bin/env python3
"""Teste externo offline: modelos treinados no snapshot original avaliados em dados não vistos.

Parte A (executável com os dados preservados): negativos de outras faixas do mesmo
arquivo Tranco (posições 1001-1300 e 100001-100300), que não participaram do
treino. Mede a taxa de falsos positivos fora dos domínios mais populares.

Parte B (opcional, temporal): se existir dados/openphish_novo.txt, obtido do feed
público em data posterior a 15/09/2026, avalia o recall em URLs e hosts novos.
Baixe o feed manualmente (https://openphish.com/feed.txt) e salve com esse nome.
O programa nunca acessa as URLs; usa somente as strings.
"""

import json
import platform
from datetime import datetime, timezone
from urllib.parse import urlsplit
from zipfile import ZipFile

import numpy as np
import pandas as pd
import sklearn
from scipy.stats import beta
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from experimento_urls import DATA, RESULTS, SEED, load_dataset, sha256, url_features


def clopper_pearson(k, n, alpha=0.05):
    low = 0.0 if k == 0 else beta.ppf(alpha / 2, k, n - k + 1)
    high = 1.0 if k == n else beta.ppf(1 - alpha / 2, k + 1, n - k)
    return float(low), float(high)


SEGUNDO_NIVEL = {"co", "com", "org", "gov", "net", "ac", "edu"}


def sufixo_composto(h):
    """Aproximação: detecta sufixos como .com.br e .co.uk (sem lista pública de sufixos)."""
    parts = h.split(".")
    return len(parts) >= 3 and parts[-2] in SEGUNDO_NIVEL and len(parts[-1]) == 2


def host(url):
    return (urlsplit(url if "://" in url else "https://" + url).hostname or "").lower()


def main():
    data = load_dataset()
    names = [c for c in data if c not in ("url", "label")]
    x, y = data[names], data.label
    train, test = train_test_split(
        np.arange(len(y)), test_size=0.25, stratify=y, random_state=SEED
    )
    models = {
        "Regressao Logistica": make_pipeline(
            StandardScaler(), LogisticRegression(max_iter=3000, random_state=SEED)
        ),
        "Random Forest": RandomForestClassifier(
            n_estimators=400,
            min_samples_leaf=2,
            class_weight="balanced",
            random_state=SEED,
            n_jobs=-1,
        ),
    }
    for model in models.values():
        model.fit(x.iloc[train], y.iloc[train])
    reference_f1 = {
        n: float(f1_score(y.iloc[test], m.predict(x.iloc[test])))
        for n, m in models.items()
    }
    train_hosts = set(data.url.iloc[train].map(host))

    with ZipFile(DATA / "tranco.zip") as archive:
        with archive.open(archive.namelist()[0]) as stream:
            tranco = pd.read_csv(stream, header=None, names=["rank", "domain"])
    report = {
        "execucao_utc": datetime.now(timezone.utc).isoformat(),
        "python": platform.python_version(),
        "sklearn": sklearn.__version__,
        "seed": SEED,
        "tranco_sha256": sha256(DATA / "tranco.zip"),
        "f1_teste_aleatorio_referencia": reference_f1,
        "negativos_externos": {},
    }
    for label, start in (("tranco_1001_1300", 1000), ("tranco_100001_100300", 100000)):
        domains = tranco["domain"].iloc[start : start + 300].tolist()
        urls = [f"https://{d}/" for d in domains]
        overlap = len({host(u) for u in urls} & train_hosts)
        feats = pd.DataFrame([url_features(u) for u in urls])[names]
        entry = {"n": len(urls), "hosts_em_comum_com_treino": overlap, "modelos": {}}
        for name, model in models.items():
            pred = model.predict(feats)
            fp = int(pred.sum())
            low, high = clopper_pearson(fp, len(urls))
            fp_hosts = [host(u) for u, p in zip(urls, pred) if p]
            entry["modelos"][name] = {
                "falsos_positivos": fp,
                "fpr": fp / len(urls),
                "ic95_fpr": [low, high],
                "fp_com_sufixo_composto": sum(sufixo_composto(h) for h in fp_hosts),
                "hosts_falsos_positivos": fp_hosts,
            }
        entry["dominios_com_sufixo_composto"] = sum(
            sufixo_composto(host(u)) for u in urls
        )
        report["negativos_externos"][label] = entry

    novo = DATA / "openphish_novo.txt"
    if novo.exists():
        original = set((DATA / "openphish.txt").read_text(encoding="utf-8").split())
        lines = [
            u.strip()
            for u in novo.read_text(encoding="utf-8").splitlines()
            if u.strip()
        ]
        fresh = [
            u
            for u in dict.fromkeys(lines)
            if u not in original and host(u) not in train_hosts
        ][:300]
        feats = pd.DataFrame([url_features(u) for u in fresh])[names]
        entry = {
            "arquivo_sha256": sha256(novo),
            "n_urls_novas": len(fresh),
            "modelos": {},
        }
        for name, model in models.items():
            tp = int(model.predict(feats).sum())
            low, high = clopper_pearson(tp, len(fresh))
            entry["modelos"][name] = {
                "verdadeiros_positivos": tp,
                "recall": tp / len(fresh),
                "ic95_recall": [low, high],
            }
        report["positivos_temporais"] = entry
    else:
        report["positivos_temporais"] = (
            "não executado: dados/openphish_novo.txt ausente"
        )

    (RESULTS / "teste_externo.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

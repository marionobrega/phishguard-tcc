"""Avaliação ÚNICA do PhishGuard congelado no teste intocado.

Só roda depois da data de ``protocolo.json``, com pelo menos o número mínimo de
dias de coleta, e uma única vez: ao começar, grava ``avaliacao_iniciada.json``;
se esse arquivo existir, recusa rodar de novo. Confere os hashes do modelo, dos
extratores, da PSL e destes scripts contra o protocolo congelado.

Montagem do conjunto (regras fixadas no protocolo, antes de ver qualquer score):
1. remove domínios do desenvolvimento e URLs repetidas; no máximo três URLs por
   domínio; domínios que aparecem nos feeds saem da classe negativa;
2. separa as URLs em "com caminho" e "sem caminho" e, em cada estrato, usa o
   mesmo número de positivos e negativos (amostra com semente 42). Assim, a
   presença de caminho não distingue as classes, ao contrário do desenvolvimento.

Saída: ``resultado.json`` e ``predicoes.csv`` nesta pasta.
"""

from __future__ import annotations

import hashlib
import json
import os
import sys
from datetime import date, datetime, timezone
from pathlib import Path
from urllib.parse import urlsplit

import joblib
import numpy as np
import pandas as pd
from scipy.stats import beta
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)

AQUI = Path(__file__).resolve().parent
EXPERIMENTO = AQUI.parent
sys.path.insert(0, str(EXPERIMENTO))
from atributos_ampliados import url_features  # noqa: E402
from validar_ampliacao import domain  # noqa: E402

PROTOCOLO = json.loads((AQUI / "protocolo.json").read_text(encoding="utf-8"))
RESERVA = EXPERIMENTO / "resultados/ampliado"
TRAVA = AQUI / "avaliacao_iniciada.json"
# Somente para testar o script em uma CÓPIA do projeto; o resultado registra o uso.
DATA_SIMULADA = os.environ.get("TESTE_INTOCADO_DATA_SIMULADA")


def sha(caminho: Path) -> str:
    return hashlib.sha256(caminho.read_bytes()).hexdigest()


def clopper_pearson(k: int, n: int) -> list[float]:
    if n == 0:
        return [float("nan"), float("nan")]
    baixo = 0.0 if k == 0 else beta.ppf(0.025, k, n - k + 1)
    alto = 1.0 if k == n else beta.ppf(0.975, k + 1, n - k)
    return [float(baixo), float(alto)]


def tem_caminho(url: str) -> bool:
    return bool(urlsplit(url).path.strip("/"))


def metricas(y: np.ndarray, s: np.ndarray) -> dict:
    pred = s >= PROTOCOLO["limiar"]
    vn, fp, fn, vp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    return {
        "n": int(len(y)),
        "vp": int(vp),
        "fp": int(fp),
        "fn": int(fn),
        "vn": int(vn),
        "precisao": float(precision_score(y, pred, zero_division=0)),
        "recall": float(recall_score(y, pred, zero_division=0)),
        "f1": float(f1_score(y, pred, zero_division=0)),
        "fpr": float(fp / max(1, fp + vn)),
        "ic95_recall": clopper_pearson(int(vp), int(vp + fn)),
        "ic95_fpr": clopper_pearson(int(fp), int(fp + vn)),
        "ap": float(average_precision_score(y, s)) if len(set(y)) == 2 else None,
        "brier": float(brier_score_loss(y, s)),
    }


def conferir_congelamento() -> None:
    for arquivo, esperado in PROTOCOLO["hashes_sha256"].items():
        if sha(EXPERIMENTO / arquivo) != esperado:
            raise SystemExit(
                f"{arquivo} difere do protocolo congelado; avaliação recusada."
            )


def montar_conjunto() -> pd.DataFrame:
    quadros = []
    for pasta in sorted((AQUI / "coletas").glob("*")):
        for nome in ("positivos.csv", "negativos.csv"):
            arquivo = pasta / nome
            if arquivo.exists() and arquivo.stat().st_size > 5:
                quadros.append(pd.read_csv(arquivo).assign(dia=pasta.name))
    if not quadros:
        raise SystemExit("Nenhuma coleta encontrada.")
    d = pd.concat(quadros, ignore_index=True)
    dias = d.dia.nunique()
    if dias < PROTOCOLO["dias_minimos"]:
        raise SystemExit(
            f"Só {dias} dias de coleta; o protocolo exige {PROTOCOLO['dias_minimos']}."
        )
    desenvolvimento = set(pd.read_csv(RESERVA / "dominios_desenvolvimento.csv").dominio)
    d["dominio"] = d.url.map(domain)
    d = d[~d.dominio.isin(desenvolvimento)].drop_duplicates("url")
    conflito = set(d.loc[d.label == 1, "dominio"])
    d = d[(d.label == 1) | ~d.dominio.isin(conflito)]
    d = d.sample(frac=1, random_state=42).groupby("dominio", sort=False).head(3)
    d["tem_caminho"] = d.url.map(tem_caminho)
    partes = []
    for _, estrato in d.groupby("tem_caminho"):
        pos, neg = estrato[estrato.label == 1], estrato[estrato.label == 0]
        n = min(len(pos), len(neg))
        partes += [pos.head(n), neg.head(n)]
    teste = pd.concat(partes, ignore_index=True)
    if teste.groupby("label").size().min() < PROTOCOLO["minimo_por_classe"]:
        raise SystemExit("Amostra insuficiente por classe após as regras do protocolo.")
    return teste


def main() -> None:
    hoje = (
        date.fromisoformat(DATA_SIMULADA)
        if DATA_SIMULADA
        else datetime.now(timezone.utc).date()
    )
    if hoje < date.fromisoformat(PROTOCOLO["avaliacao_a_partir_de"]):
        raise SystemExit(
            f"A avaliação só é permitida a partir de {PROTOCOLO['avaliacao_a_partir_de']}."
        )
    if TRAVA.exists():
        raise SystemExit(
            "A avaliação já foi executada. Repetir não seria mais um teste intocado."
        )
    conferir_congelamento()
    teste = montar_conjunto()
    TRAVA.write_text(
        json.dumps(
            {
                "inicio_utc": datetime.now(timezone.utc).isoformat(),
                "data_simulada": DATA_SIMULADA,
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    modelo = joblib.load(RESERVA / "phishguard_ampliado.joblib")
    x = pd.DataFrame([url_features(u) for u in teste.url])
    teste["score"] = modelo.predict_proba(x)[:, 1]
    y, s = teste.label.to_numpy(int), teste.score.to_numpy()
    sem_caminho = (~teste.tem_caminho).to_numpy(int)
    resultado = {
        "data_avaliacao_utc": datetime.now(timezone.utc).isoformat(),
        "data_simulada": DATA_SIMULADA,
        "dias_de_coleta": int(teste.dia.nunique()),
        "dominios": int(teste.dominio.nunique()),
        "geral": metricas(y, s),
        "por_estrutura": {
            nome: metricas(y[m], s[m])
            for nome, m in (
                ("sem_caminho", sem_caminho == 1),
                ("com_caminho", sem_caminho == 0),
            )
        },
        "por_fonte_recall": {
            fonte: metricas(
                y[(teste.fonte == fonte).to_numpy()],
                s[(teste.fonte == fonte).to_numpy()],
            )["recall"]
            for fonte in teste.loc[teste.label == 1, "fonte"].unique()
        },
        "controle_sem_caminho": float(f1_score(y, sem_caminho)),
        "nota": "Rótulos positivos dos feeds e negativos por verificação técnica; avaliação única.",
    }
    teste.to_csv(AQUI / "predicoes.csv", index=False)
    (AQUI / "resultado.json").write_text(
        json.dumps(resultado, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps(resultado, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

"""Análise de sensibilidade posterior ao congelamento: atalho de presença de caminho.

No conjunto ampliado, todos os negativos possuem caminho interno, enquanto 198 dos
361 positivos não possuem. Este script quantifica o quanto essa assimetria de
construção explica o desempenho, sem alterar os resultados congelados em
``resultados/ampliado``.

Análises (todas com as mesmas 3 x 5 dobras agrupadas por domínio registrável):

* Controles triviais: classe majoritária, "sem caminho -> phishing" e
  "sufixo diferente de .br -> phishing".
* S1 - páginas iniciais fora da dobra: para cada host negativo, a URL raiz
  ``esquema://host/`` é pontuada pelo modelo da dobra em que o domínio ficou na
  avaliação. Os dados de treino não mudam; mede-se a FPR em páginas iniciais
  legítimas nunca vistas.
* S2 - caminho equilibrado: uma URL interna de cada host negativo é substituída
  pela raiz do mesmo host. O tamanho (722), os domínios e o balanceamento são
  preservados; os cinco procedimentos são reavaliados.

As raízes não foram visitadas. Herdam o rótulo operacional do domínio, cujas
páginas internas passaram pela verificação técnica descrita no Capítulo 6.
Saídas em ``resultados/sensibilidade_caminho``.
"""

from __future__ import annotations

import json
import platform
import warnings
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import urlsplit, urlunsplit

import numpy as np
import pandas as pd
import sklearn
from sklearn.base import clone
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from atributos_ampliados import url_features

BASE = Path(__file__).resolve().parent
DATASET = BASE / "dados/ampliacao/dataset_ampliado.csv"
SAIDA = BASE / "resultados/sensibilidade_caminho"
SEMENTES = (42, 43, 44)
LIMIAR = 0.5


def modelos() -> dict:
    """Mesmas especificações de ``experimento_ampliado.py`` (sem ajuste)."""
    return {
        "LR lexical": make_pipeline(
            StandardScaler(), LogisticRegression(max_iter=3000, random_state=42)
        ),
        "Random Forest": RandomForestClassifier(
            n_estimators=400,
            min_samples_leaf=2,
            class_weight="balanced",
            random_state=42,
            n_jobs=2,
        ),
        "SVM RBF": make_pipeline(
            StandardScaler(), SVC(probability=True, random_state=42)
        ),
        "LR n-gramas": make_pipeline(
            TfidfVectorizer(
                analyzer="char",
                ngram_range=(3, 5),
                min_df=2,
                max_features=30000,
                sublinear_tf=True,
            ),
            LogisticRegression(max_iter=3000, random_state=42),
        ),
        "LR só host": make_pipeline(
            StandardScaler(), LogisticRegression(max_iter=3000, random_state=42)
        ),
    }


def raiz(url: str) -> str:
    partes = urlsplit(url)
    return urlunsplit((partes.scheme, partes.netloc, "/", "", ""))


def tem_caminho(url: str) -> bool:
    return bool(urlsplit(url).path.strip("/"))


def entradas(urls: pd.Series) -> dict:
    """Representações usadas por cada procedimento."""
    lexical = pd.DataFrame([url_features(u) for u in urls])
    host = pd.DataFrame([url_features(raiz(u)) for u in urls])
    return {"lexical": lexical, "host": host, "texto": urls.reset_index(drop=True)}


def representacao(nome: str, rep: dict):
    if nome == "LR n-gramas":
        return rep["texto"]
    if nome == "LR só host":
        return rep["host"]
    return rep["lexical"]


def metricas(y: np.ndarray, score: np.ndarray) -> dict:
    pred = score >= LIMIAR
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    return {
        "f1": f1_score(y, pred, zero_division=0),
        "precisao": precision_score(y, pred, zero_division=0),
        "recall": recall_score(y, pred, zero_division=0),
        "fpr": fp / max(1, fp + tn),
        "ap": average_precision_score(y, score),
    }


def controles(df: pd.DataFrame, rotulo: str) -> list[dict]:
    y = df.label.to_numpy(int)
    regras = {
        "Classe majoritária": np.zeros(len(df), int),
        "Sem caminho → phishing": (~df.url.map(tem_caminho)).to_numpy(int),
        "Sufixo não .br → phishing": (~df.dominio.str.endswith(".br")).to_numpy(int),
    }
    return [
        {
            "conjunto": rotulo,
            "regra": nome,
            "acuracia": accuracy_score(y, pred),
            "f1": f1_score(y, pred, zero_division=0),
        }
        for nome, pred in regras.items()
    ]


def avaliar(df: pd.DataFrame, rotulo: str, raizes: pd.DataFrame | None = None):
    """CV 3 x 5 agrupada; opcionalmente pontua raízes dos domínios de avaliação."""
    rep = entradas(df.url)
    rep_raiz = entradas(raizes.url) if raizes is not None else None
    y = df.label.to_numpy(int)
    grupos = df.dominio.to_numpy()
    linhas, linhas_raiz, ap_rep = [], [], []
    for repeticao, semente in enumerate(SEMENTES, 1):
        divisoes = list(
            StratifiedGroupKFold(5, shuffle=True, random_state=semente).split(
                rep["lexical"], y, grupos
            )
        )
        for nome, base in modelos().items():
            x = representacao(nome, rep)
            oof = np.zeros(len(df))
            for dobra, (tr, te) in enumerate(divisoes, 1):
                assert not set(grupos[tr]) & set(grupos[te])
                modelo = clone(base).fit(x.iloc[tr], y[tr])
                score = modelo.predict_proba(x.iloc[te])[:, 1]
                oof[te] = score
                linhas.append(
                    {
                        "conjunto": rotulo,
                        "modelo": nome,
                        "repeticao": repeticao,
                        "dobra": dobra,
                        **metricas(y[te], score),
                    }
                )
                if rep_raiz is not None:
                    alvo = raizes.dominio.isin(set(grupos[te])).to_numpy()
                    xr = representacao(nome, rep_raiz)
                    s = modelo.predict_proba(xr.iloc[np.flatnonzero(alvo)])[:, 1]
                    linhas_raiz.append(
                        {
                            "modelo": nome,
                            "repeticao": repeticao,
                            "dobra": dobra,
                            "n_raizes": int(alvo.sum()),
                            "fp_raizes": int((s >= LIMIAR).sum()),
                        }
                    )
            ap_rep.append(
                {
                    "conjunto": rotulo,
                    "modelo": nome,
                    "repeticao": repeticao,
                    "ap_repeticao": average_precision_score(y, oof),
                }
            )
    return pd.DataFrame(linhas), pd.DataFrame(linhas_raiz), pd.DataFrame(ap_rep)


def resumir(dobras: pd.DataFrame, ap_rep: pd.DataFrame) -> pd.DataFrame:
    """F1 em média de dobras; AP em média por repetição (OOF), como na Tabela principal."""
    por_dobra = (
        dobras.groupby(["conjunto", "modelo"], sort=False)
        .agg(
            f1_media=("f1", "mean"),
            f1_dp=("f1", "std"),
            fpr_media=("fpr", "mean"),
            recall_media=("recall", "mean"),
        )
        .reset_index()
    )
    ap = (
        ap_rep.groupby(["conjunto", "modelo"], sort=False)
        .ap_repeticao.mean()
        .rename("ap_media")
        .reset_index()
    )
    return por_dobra.merge(ap, on=["conjunto", "modelo"])


def virgula(valor: float, casas: int = 4) -> str:
    return f"{valor:.{casas}f}".replace(".", ",")


def tabela_tex(ctrl: pd.DataFrame, resumo: pd.DataFrame, fpr_raiz: pd.DataFrame) -> str:
    linhas = [
        r"\begin{table}[H]\centering\small",
        r"\caption{Controles triviais no conjunto ampliado original e com caminho equilibrado}",
        r"\label{tab:controles-ampliado}",
        r"\begin{tabular}{lrrrr}\toprule",
        r" & \multicolumn{2}{c}{Original} & \multicolumn{2}{c}{Caminho equilibrado} \\",
        r"\cmidrule(lr){2-3}\cmidrule(lr){4-5}",
        r"Regra & Acc. & F1 & Acc. & F1 \\\midrule",
    ]
    for regra in ctrl.regra.unique():
        o = ctrl[(ctrl.regra == regra) & (ctrl.conjunto == "Original")].iloc[0]
        e = ctrl[(ctrl.regra == regra) & (ctrl.conjunto == "Caminho equilibrado")].iloc[
            0
        ]
        linhas.append(
            f"{regra} & {virgula(o.acuracia)} & {virgula(o.f1)} & "
            f"{virgula(e.acuracia)} & {virgula(e.f1)} \\\\"
        )
    linhas += [
        r"\bottomrule\end{tabular}",
        r"\fonte{Elaborada pelo autor a partir de \path{sensibilidade_caminho/controles.csv}.}",
        r"\end{table}",
        "",
    ]
    linhas += [
        r"\begin{table}[H]\centering\small",
        r"\caption{Sensibilidade ao atalho de caminho: médias em 15 dobras agrupadas}",
        r"\label{tab:sensibilidade-caminho}",
        r"\begin{tabular}{lrrrrr}\toprule",
        r" & \multicolumn{2}{c}{F1} & \multicolumn{2}{c}{AP} & FPR em raízes \\",
        r"\cmidrule(lr){2-3}\cmidrule(lr){4-5}",
        r"Procedimento & Original & Equilibrado & Original & Equilibrado & (S1) \\\midrule",
    ]
    for nome in modelos():
        o = resumo[(resumo.modelo == nome) & (resumo.conjunto == "Original")].iloc[0]
        e = resumo[
            (resumo.modelo == nome) & (resumo.conjunto == "Caminho equilibrado")
        ].iloc[0]
        r = fpr_raiz[fpr_raiz.modelo == nome].iloc[0]
        linhas.append(
            f"{nome} & {virgula(o.f1_media)} & {virgula(e.f1_media)} & "
            f"{virgula(o.ap_media)} & {virgula(e.ap_media)} & "
            f"{virgula(100 * r.fpr_raizes, 1)}\\% \\\\"
        )
    linhas += [
        r"\bottomrule\end{tabular}",
        r"\fonte{Elaborada pelo autor a partir de \path{sensibilidade_caminho/resumo.csv}.}",
        r"\end{table}",
        "",
    ]
    return "\n".join(linhas)


def main() -> None:
    warnings.filterwarnings("ignore", category=FutureWarning)
    SAIDA.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(DATASET)
    df["host"] = df.url.map(lambda u: urlsplit(u).hostname)

    # S1: uma raiz por host negativo, pontuada fora da dobra.
    negativos = df[df.label == 0]
    raizes = (
        negativos.drop_duplicates("host")
        .assign(url=lambda d: d.url.map(raiz))
        .loc[:, ["url", "dominio", "host"]]
        .reset_index(drop=True)
    )

    # S2: substitui a primeira URL (ordem do arquivo) de cada host negativo pela raiz.
    equilibrado = df.copy()
    primeira = equilibrado[equilibrado.label == 0].drop_duplicates("host").index
    equilibrado.loc[primeira, "url"] = equilibrado.loc[primeira, "url"].map(raiz)
    assert not equilibrado.url.duplicated().any()

    ctrl = pd.DataFrame(
        controles(df, "Original") + controles(equilibrado, "Caminho equilibrado")
    )
    dobras_o, dobras_raiz, ap_o = avaliar(df, "Original", raizes)
    dobras_e, _, ap_e = avaliar(equilibrado, "Caminho equilibrado")
    dobras = pd.concat([dobras_o, dobras_e], ignore_index=True)
    resumo = resumir(dobras, pd.concat([ap_o, ap_e], ignore_index=True))
    fpr_raiz = (
        dobras_raiz.groupby(["modelo", "repeticao"])[["fp_raizes", "n_raizes"]]
        .sum()
        .assign(fpr_raizes=lambda d: d.fp_raizes / d.n_raizes)
        .groupby("modelo", sort=False)
        .fpr_raizes.mean()
        .reset_index()
    )

    sem_caminho = {
        "positivos": float((~df[df.label == 1].url.map(tem_caminho)).mean()),
        "negativos_original": float((~df[df.label == 0].url.map(tem_caminho)).mean()),
        "negativos_equilibrado": float(
            (~equilibrado[equilibrado.label == 0].url.map(tem_caminho)).mean()
        ),
    }
    ctrl.to_csv(SAIDA / "controles.csv", index=False)
    dobras.to_csv(SAIDA / "dobras.csv", index=False)
    dobras_raiz.to_csv(SAIDA / "raizes_por_dobra.csv", index=False)
    resumo.to_csv(SAIDA / "resumo.csv", index=False)
    fpr_raiz.to_csv(SAIDA / "fpr_raizes.csv", index=False)
    (SAIDA / "tabela.tex").write_text(
        tabela_tex(ctrl, resumo, fpr_raiz), encoding="utf-8"
    )
    (SAIDA / "protocolo.json").write_text(
        json.dumps(
            {
                "executado_utc": datetime.now(timezone.utc).isoformat(),
                "natureza": "análise de sensibilidade posterior ao congelamento",
                "resultados_congelados_alterados": False,
                "sementes": SEMENTES,
                "dobras": 5,
                "limiar": LIMIAR,
                "raizes_s1": len(raizes),
                "substituicoes_s2": len(primeira),
                "proporcao_sem_caminho": sem_caminho,
                "raizes_visitadas": False,
                "python": platform.python_version(),
                "sklearn": sklearn.__version__,
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    print(ctrl.to_string(index=False))
    print(resumo.to_string(index=False))
    print(fpr_raiz.to_string(index=False))
    print(sem_caminho)


if __name__ == "__main__":
    main()

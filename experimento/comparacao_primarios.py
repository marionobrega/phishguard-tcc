"""Comparação experimental com técnicas dos estudos primários (P01 e P03).

Análise posterior ao congelamento do conjunto ampliado, pedida pela orientadora:
"inclua artigos técnicos [...] depois compare a sua técnica com a deles". Os
procedimentos abaixo são inspirados nos estudos primários e treinados nos MESMOS
dados, com as MESMAS 15 dobras agrupadas por domínio registrável do Capítulo 6:

* LR lexical: referência do PhishGuard (24 atributos manuais).
* Boosting lexical: HistGradientBoosting sobre os 24 atributos, análogo à parte
  de URL do XGBoost de P03 (Aljofey et al., 2022), sem HTML.
* CNN de caracteres: rede convolucional sobre a sequência de caracteres da URL,
  truncada em 200 posições, na linha de P01 (Aljofey et al., 2020). Não é uma
  reprodução da arquitetura original, que não foi reimplementada em detalhe.

Todos os hiperparâmetros estão fixados neste arquivo antes da execução; não há
busca de configuração, parada antecipada nem seleção da repetição. Cada
procedimento é avaliado no conjunto original, no conjunto com caminho
equilibrado (S2) e nas páginas iniciais fora da dobra (S1), como em
``sensibilidade_caminho.py``. Os resultados congelados não são alterados.
Saídas em ``resultados/comparacao_primarios``.
"""

from __future__ import annotations

import hashlib
import json
import platform
import warnings
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import urlsplit

import numpy as np
import pandas as pd
import sklearn
import torch
from sklearn.base import clone
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from torch import nn

from sensibilidade_caminho import LIMIAR, SEMENTES, entradas, metricas, raiz

BASE = Path(__file__).resolve().parent
DATASET = BASE / "dados/ampliacao/dataset_ampliado.csv"
SAIDA = BASE / "resultados/comparacao_primarios"

# Hiperparâmetros fixados antes da execução.
CNN = {
    "comprimento_maximo": 200,
    "dimensao_embedding": 32,
    "filtros_por_janela": 128,
    "janelas": [3, 5, 7],
    "dropout": 0.5,
    "epocas": 15,
    "lote": 32,
    "taxa_aprendizado": 1e-3,
}
ALFABETO = {c: i + 1 for i, c in enumerate(chr(x) for x in range(32, 127))}
DESCONHECIDO = len(ALFABETO) + 1


def codificar(urls: pd.Series) -> torch.Tensor:
    n = CNN["comprimento_maximo"]
    matriz = np.zeros((len(urls), n), dtype=np.int64)
    for i, url in enumerate(urls):
        codigos = [ALFABETO.get(c, DESCONHECIDO) for c in url[:n]]
        matriz[i, : len(codigos)] = codigos
    return torch.from_numpy(matriz)


class CNNCaracteres(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.embedding = nn.Embedding(DESCONHECIDO + 1, CNN["dimensao_embedding"], padding_idx=0)
        self.convs = nn.ModuleList(
            nn.Conv1d(CNN["dimensao_embedding"], CNN["filtros_por_janela"], k, padding=k // 2)
            for k in CNN["janelas"]
        )
        self.dropout = nn.Dropout(CNN["dropout"])
        self.saida = nn.Linear(CNN["filtros_por_janela"] * len(CNN["janelas"]), 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.embedding(x).transpose(1, 2)
        h = torch.cat([torch.relu(c(h)).amax(dim=2) for c in self.convs], dim=1)
        return self.saida(self.dropout(h)).squeeze(1)


def treinar_cnn(x: torch.Tensor, y: np.ndarray, semente: int) -> CNNCaracteres:
    torch.manual_seed(semente)
    gerador = torch.Generator().manual_seed(semente)
    modelo = CNNCaracteres()
    otimizador = torch.optim.Adam(modelo.parameters(), lr=CNN["taxa_aprendizado"])
    perda = nn.BCEWithLogitsLoss()
    alvo = torch.tensor(y, dtype=torch.float32)
    modelo.train()
    for _ in range(CNN["epocas"]):
        ordem = torch.randperm(len(x), generator=gerador)
        for inicio in range(0, len(x), CNN["lote"]):
            idx = ordem[inicio : inicio + CNN["lote"]]
            otimizador.zero_grad()
            perda(modelo(x[idx]), alvo[idx]).backward()
            otimizador.step()
    modelo.eval()
    return modelo


def prever_cnn(modelo: CNNCaracteres, x: torch.Tensor) -> np.ndarray:
    with torch.no_grad():
        return torch.sigmoid(modelo(x)).numpy()


def modelos_tabulares() -> dict:
    return {
        "LR lexical": make_pipeline(
            StandardScaler(), LogisticRegression(max_iter=3000, random_state=42)
        ),
        "Boosting lexical": HistGradientBoostingClassifier(random_state=42),
    }


def avaliar(df: pd.DataFrame, rotulo: str, raizes: pd.DataFrame | None = None):
    rep = entradas(df.url)
    x_seq = codificar(df.url)
    rep_raiz = entradas(raizes.url) if raizes is not None else None
    x_seq_raiz = codificar(raizes.url) if raizes is not None else None
    y = df.label.to_numpy(int)
    grupos = df.dominio.to_numpy()
    procedimentos = list(modelos_tabulares()) + ["CNN de caracteres"]
    linhas, linhas_raiz, ap_rep = [], [], []
    for repeticao, semente in enumerate(SEMENTES, 1):
        divisoes = list(
            StratifiedGroupKFold(5, shuffle=True, random_state=semente).split(
                rep["lexical"], y, grupos
            )
        )
        for nome in procedimentos:
            oof = np.zeros(len(df))
            for dobra, (tr, te) in enumerate(divisoes, 1):
                assert not set(grupos[tr]) & set(grupos[te])
                alvo_raiz = (
                    raizes.dominio.isin(set(grupos[te])).to_numpy()
                    if raizes is not None
                    else None
                )
                if nome == "CNN de caracteres":
                    modelo = treinar_cnn(x_seq[tr], y[tr], semente * 100 + dobra)
                    score = prever_cnn(modelo, x_seq[te])
                    score_raiz = (
                        prever_cnn(modelo, x_seq_raiz[np.flatnonzero(alvo_raiz)])
                        if raizes is not None
                        else None
                    )
                else:
                    modelo = clone(modelos_tabulares()[nome]).fit(rep["lexical"].iloc[tr], y[tr])
                    score = modelo.predict_proba(rep["lexical"].iloc[te])[:, 1]
                    score_raiz = (
                        modelo.predict_proba(
                            rep_raiz["lexical"].iloc[np.flatnonzero(alvo_raiz)]
                        )[:, 1]
                        if raizes is not None
                        else None
                    )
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
                if score_raiz is not None:
                    linhas_raiz.append(
                        {
                            "modelo": nome,
                            "repeticao": repeticao,
                            "dobra": dobra,
                            "n_raizes": int(alvo_raiz.sum()),
                            "fp_raizes": int((score_raiz >= LIMIAR).sum()),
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
            print(rotulo, nome, repeticao, flush=True)
    return pd.DataFrame(linhas), pd.DataFrame(linhas_raiz), pd.DataFrame(ap_rep)


def virgula(valor: float, casas: int = 4) -> str:
    return f"{valor:.{casas}f}".replace(".", ",")


def tabela_tex(resumo: pd.DataFrame, fpr_raiz: pd.DataFrame) -> str:
    linhas = [
        r"\begin{table}[H]\centering\small",
        r"\caption{Comparação com técnicas dos estudos primários nas mesmas 15 dobras agrupadas}",
        r"\label{tab:comparacao-primarios}",
        r"\begin{tabular}{llrrrrr}\toprule",
        r" & & \multicolumn{2}{c}{F1 (original)} & & F1 & FPR em \\",
        r"\cmidrule(lr){3-4}",
        r"Procedimento & Inspiração & Média & DP & AP & equilibrado & raízes (S1) \\\midrule",
    ]
    origem = {
        "LR lexical": "PhishGuard",
        "Boosting lexical": "P03 (URL)",
        "CNN de caracteres": "P01",
    }
    for nome in origem:
        o = resumo[(resumo.modelo == nome) & (resumo.conjunto == "Original")].iloc[0]
        e = resumo[(resumo.modelo == nome) & (resumo.conjunto == "Caminho equilibrado")].iloc[0]
        r = fpr_raiz[fpr_raiz.modelo == nome].iloc[0]
        linhas.append(
            f"{nome} & {origem[nome]} & {virgula(o.f1_media)} & {virgula(o.f1_dp)} & "
            f"{virgula(o.ap_media)} & {virgula(e.f1_media)} & "
            f"{virgula(100 * r.fpr_raizes, 1)}\\% \\\\"
        )
    linhas += [
        r"\bottomrule\end{tabular}",
        r"\fonte{Elaborada pelo autor a partir de \path{comparacao_primarios/resumo.csv}.}",
        r"\end{table}",
        "",
    ]
    return "\n".join(linhas)


def main() -> None:
    warnings.filterwarnings("ignore", category=FutureWarning)
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    SAIDA.mkdir(parents=True, exist_ok=True)
    (SAIDA / "protocolo.json").write_text(
        json.dumps(
            {
                "inicio_utc": datetime.now(timezone.utc).isoformat(),
                "natureza": "comparação posterior ao congelamento; hiperparâmetros fixados no código",
                "codigo_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                "sementes": SEMENTES,
                "limiar": LIMIAR,
                "cnn": CNN,
                "boosting": "HistGradientBoostingClassifier(random_state=42), parâmetros padrão",
                "python": platform.python_version(),
                "sklearn": sklearn.__version__,
                "torch": torch.__version__,
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    df = pd.read_csv(DATASET)
    df["host"] = df.url.map(lambda u: urlsplit(u).hostname)
    negativos = df[df.label == 0]
    raizes = (
        negativos.drop_duplicates("host")
        .assign(url=lambda d: d.url.map(raiz))
        .loc[:, ["url", "dominio", "host"]]
        .reset_index(drop=True)
    )
    equilibrado = df.copy()
    primeira = equilibrado[equilibrado.label == 0].drop_duplicates("host").index
    equilibrado.loc[primeira, "url"] = equilibrado.loc[primeira, "url"].map(raiz)

    dobras_o, dobras_raiz, ap_o = avaliar(df, "Original", raizes)
    dobras_e, _, ap_e = avaliar(equilibrado, "Caminho equilibrado")
    dobras = pd.concat([dobras_o, dobras_e], ignore_index=True)
    ap = pd.concat([ap_o, ap_e], ignore_index=True)
    resumo = (
        dobras.groupby(["conjunto", "modelo"], sort=False)
        .agg(
            f1_media=("f1", "mean"),
            f1_dp=("f1", "std"),
            fpr_media=("fpr", "mean"),
            recall_media=("recall", "mean"),
            precisao_media=("precisao", "mean"),
        )
        .reset_index()
        .merge(
            ap.groupby(["conjunto", "modelo"], sort=False)
            .ap_repeticao.mean()
            .rename("ap_media")
            .reset_index(),
            on=["conjunto", "modelo"],
        )
    )
    fpr_raiz = (
        dobras_raiz.groupby(["modelo", "repeticao"])[["fp_raizes", "n_raizes"]]
        .sum()
        .assign(fpr_raizes=lambda d: d.fp_raizes / d.n_raizes)
        .groupby("modelo", sort=False)
        .fpr_raizes.mean()
        .reset_index()
    )
    dobras.to_csv(SAIDA / "dobras.csv", index=False)
    dobras_raiz.to_csv(SAIDA / "raizes_por_dobra.csv", index=False)
    resumo.to_csv(SAIDA / "resumo.csv", index=False)
    fpr_raiz.to_csv(SAIDA / "fpr_raizes.csv", index=False)
    (SAIDA / "tabela.tex").write_text(tabela_tex(resumo, fpr_raiz), encoding="utf-8")
    print(resumo.to_string(index=False))
    print(fpr_raiz.to_string(index=False))


if __name__ == "__main__":
    main()

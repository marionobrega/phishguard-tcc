"""Tabela de métricas de classificação do conjunto ampliado (fase de avaliação do CRISP-DM).

Lê os resultados congelados em resultados/ampliado/ (resumo.csv e dobras.csv), sem reexecutar
modelos, e gera resultados/ampliado_metricas/tabela.tex com acurácia, precisão, recall, F1,
taxa de falsos positivos (FPR), AP e Brier por procedimento.
"""

from pathlib import Path

import pandas as pd

P = Path(__file__).resolve().parent
R = P / "resultados/ampliado"
SAIDA = P / "resultados/ampliado_metricas"


def main():
    resumo = pd.read_csv(R / "resumo.csv").set_index("modelo")
    dobras = pd.read_csv(R / "dobras.csv")
    dobras["acuracia"] = (dobras.tn + dobras.tp) / (dobras.tn + dobras.fp + dobras.fn + dobras.tp)
    acc = dobras.groupby("modelo").acuracia.mean()
    f = lambda v: f"{v:.3f}".replace(".", ",")
    linhas = [
        f"{m} & {f(acc[m])} & {f(r.precisao)} & {f(r.recall)} & {f(r.f1_media)} ({f(r.f1_dp)}) & {f(r.fpr)} & {f(r.ap)} & {f(r.brier)} \\\\"
        for m, r in resumo.iterrows()
    ]
    SAIDA.mkdir(parents=True, exist_ok=True)
    (SAIDA / "tabela.tex").write_text(
        "% Gerado por experimento/metricas_classificacao.py\n"
        "\\begin{table}[H]\\centering\\footnotesize\n"
        "\\caption{Métricas de classificação no conjunto ampliado (médias em 15 partições agrupadas por domínio; AP e Brier, médias por repetição)}\\label{tab:ampliado-cv}\n"
        "\\begin{tabular}{lrrrrrrr}\\toprule\n"
        "Procedimento & Acurácia & Precisão & Recall & F1 (DP) & FPR & AP & Brier \\\\\\midrule\n"
        + "\n".join(linhas)
        + "\n\\bottomrule\\end{tabular}\n"
        "\\fonte{Elaborada pelo autor a partir de \\path{ampliado/resumo.csv} e \\path{ampliado/dobras.csv}. "
        "DP: desvio-padrão entre partições; FPR: taxa de falsos positivos; AP: precisão média.}\n\\end{table}\n",
        encoding="utf-8",
    )
    print((SAIDA / "tabela.tex").read_text())


if __name__ == "__main__":
    main()

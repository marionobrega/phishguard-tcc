"""Gera as tabelas de caracterização do corpus a partir das fichas conferidas.

Entradas: ``rsl/extracao_estudos_incluidos.csv`` (50 fichas revisadas),
``rsl/nocite_corpus.tex`` e os arquivos ``.bib`` do projeto (anos).
Saída: ``rsl/frequencias_corpus.tex``. Categorias não são exclusivas: um estudo
pode mencionar vários datasets e métricas.
"""

from __future__ import annotations

import re
from collections import Counter
from pathlib import Path

import pandas as pd

BASE = Path(__file__).resolve().parent
RAIZ = BASE.parent
RSL = BASE / "rsl"

ROTULOS_METRICAS = {
    "accuracy": "Acurácia",
    "precision": "Precisão",
    "recall": "Recall",
    "FPR": "Taxa de falsos positivos",
    "F1": "F1",
    "AUC": "AUC",
    "ROC": "Curva ROC",
    "MCC": "MCC",
    "latência": "Latência",
}
ROTULOS_DATASETS = {"não localizado": "Nenhum dataset identificado"}


def contar(serie: pd.Series) -> Counter:
    itens = serie.fillna("").str.split(";").explode().str.strip()
    return Counter(i for i in itens if i)


def anos_do_corpus() -> Counter:
    chaves = re.search(
        r"\\nocite\{([^}]*)\}", (RSL / "nocite_corpus.tex").read_text(encoding="utf-8")
    ).group(1)
    chaves = [c.strip() for c in chaves.split(",") if c.strip()]
    texto = "\n".join(
        (RAIZ / nome).read_text(encoding="utf-8")
        for nome in ("referencias_corpus.bib", "referencias.bib")
    )
    anos = {}
    for entrada in re.split(r"\n(?=@)", texto):
        chave = re.match(r"\s*@\w+\{([^,]+)", entrada)
        ano = re.search(r"year\s*=\s*[{\"]?(\d{4})", entrada)
        if chave and ano:
            anos[chave.group(1).strip()] = ano.group(1)
    assert all(c in anos for c in chaves), "estudo sem ano nos arquivos .bib"
    return Counter(anos[c] for c in chaves)


def main() -> None:
    fichas = pd.read_csv(RSL / "extracao_estudos_incluidos.csv")
    total = len(fichas)
    assert total == 50
    anos = anos_do_corpus()
    datasets = contar(fichas.datasets_mencionados)
    metricas = contar(fichas.metricas_mencionadas)

    linhas = [
        "% Gerado por experimento/frequencias_corpus.py; não editar manualmente.",
        r"\begin{table}[H]\centering\small",
        r"\caption{Distribuição das 50 revisões incluídas por ano de publicação}",
        r"\label{tab:anos-corpus}",
        r"\begin{tabular}{l" + "r" * len(anos) + "r}\\toprule",
        "Ano & " + " & ".join(sorted(anos)) + r" & Total \\\midrule",
        "Estudos & "
        + " & ".join(str(anos[a]) for a in sorted(anos))
        + f" & {sum(anos.values())} \\\\",
        r"\bottomrule\end{tabular}",
        r"\fonte{Elaborada pelo autor a partir dos arquivos de referências do corpus.}",
        r"\end{table}",
        "",
        r"\begin{table}[H]\centering\small",
        r"\caption{Datasets e métricas mencionados nas fichas das 50 revisões}",
        r"\label{tab:dados-metricas-corpus}",
        r"\begin{tabular}{lrlr}\toprule",
        r"Dataset & Estudos & Métrica & Estudos \\\midrule",
    ]
    top_d = [(ROTULOS_DATASETS.get(k, k), v) for k, v in datasets.most_common(9)]
    top_m = [
        (ROTULOS_METRICAS[k], v)
        for k, v in metricas.most_common()
        if k in ROTULOS_METRICAS
    ][:9]
    for i in range(max(len(top_d), len(top_m))):
        d = top_d[i] if i < len(top_d) else ("", "")
        m = top_m[i] if i < len(top_m) else ("", "")
        linhas.append(f"{d[0]} & {d[1]} & {m[0]} & {m[1]} \\\\")
    linhas += [
        r"\bottomrule\end{tabular}",
        r"\fonte{Elaborada pelo autor a partir de \path{extracao_estudos_incluidos.csv}. "
        f"Categorias não exclusivas; contagens sobre {total} estudos.}}",
        r"\end{table}",
        "",
    ]
    # No texto (v27), só a tabela de anos entra no documento; as contagens de
    # datasets e métricas são citadas na prosa do Capítulo 5 e impressas aqui.
    fim_anos = linhas.index("") + 1
    (RSL / "frequencias_corpus.tex").write_text("\n".join(linhas[:fim_anos]), encoding="utf-8")
    print("\n".join(linhas))


if __name__ == "__main__":
    main()

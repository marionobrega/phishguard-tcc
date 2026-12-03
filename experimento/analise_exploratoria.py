"""Análise exploratória do conjunto ampliado (fase de entendimento dos dados do CRISP-DM).

Lê dados/ampliacao/dataset_ampliado.csv, extrai os mesmos 24 atributos do modelo e gera:
- resultados/exploratoria/descritiva.csv e tabela.tex: mediana [1º-3º quartil] por classe,
  percentuais para atributos binários e tamanho de efeito (delta de Cliff);
- figuras/ampliado_correlacao.pdf: correlação de Spearman entre os atributos (mapa de calor anotado);
- resultados/exploratoria/resumo.json: dimensões, valores ausentes, classes, fontes e pares muito correlacionados.
Não acessa nenhuma URL.
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import json

import numpy as np
import pandas as pd

from atributos_ampliados import url_features

P = Path(__file__).resolve().parent
SAIDA = P / "resultados/exploratoria"
FIG_COR = P.parent / "figuras/ampliado_correlacao.pdf"

NOMES = {
    "url_length": "Comprimento da URL", "host_length": "Comprimento do host",
    "path_length": "Comprimento do caminho", "query_length": "Comprimento da consulta",
    "dots": "Pontos", "hyphens": "Hífens", "at_signs": "Arrobas", "slashes": "Barras",
    "question_marks": "Interrogações", "equals": "Sinais de igual", "ampersands": "``\\&''",
    "underscores": "Sublinhados", "percent_signs": "Sinais de porcentagem",
    "subdomains": "Subdomínios (PSL)", "digit_ratio": "Razão de dígitos",
    "letter_ratio": "Razão de letras", "host_is_ip": "Host em formato IP",
    "uses_https": "Uso de HTTPS", "explicit_port": "Porta explícita", "punycode": "Punycode",
    "suspicious_terms": "Termos suspeitos", "query_parameters": "Parâmetros de consulta",
    "tld_length": "Comprimento do TLD", "entropy": "Entropia de caracteres",
}
BINARIOS = {"host_is_ip", "uses_https", "explicit_port", "punycode"}


def cliff_delta(a, b):
    """Delta de Cliff: P(a > b) - P(a < b); 0 = sem diferença, ±1 = separação total."""
    a, b = np.asarray(a), np.asarray(b)
    maiores = (a[:, None] > b[None, :]).sum()
    menores = (a[:, None] < b[None, :]).sum()
    return (maiores - menores) / (len(a) * len(b))


def fmt(x):
    return f"{x:.2f}".replace(".", ",") if abs(x) < 10 and x != int(x) else f"{x:.0f}"


def main():
    dados = pd.read_csv(P / "dados/ampliacao/dataset_ampliado.csv")
    X = pd.DataFrame([url_features(u) for u in dados.url])
    y = dados.label.values
    phish, leg = X[y == 1], X[y == 0]
    linhas = []
    for c in X.columns:
        d = cliff_delta(phish[c], leg[c])
        if c in BINARIOS:
            vp, vl = (f"{100 * s[c].mean():.1f}".replace(".", ",") + "\\%" for s in (phish, leg))
        else:
            q = lambda s: f"{fmt(s.median())} [{fmt(s.quantile(.25))}--{fmt(s.quantile(.75))}]"
            vp, vl = q(phish[c]), q(leg[c])
        q1, q3 = X[c].quantile(.25), X[c].quantile(.75)
        fora = ((X[c] < q1 - 1.5 * (q3 - q1)) | (X[c] > q3 + 1.5 * (q3 - q1))).mean() if c not in BINARIOS else np.nan
        linhas.append(dict(atributo=c, nome=NOMES[c], phishing=vp, legitimo=vl, delta_cliff=round(d, 3), outliers_pct=round(100 * fora, 1)))
    t = pd.DataFrame(linhas).sort_values("delta_cliff", key=abs, ascending=False)
    SAIDA.mkdir(parents=True, exist_ok=True)
    t.to_csv(SAIDA / "descritiva.csv", index=False)

    corpo = "\n".join(
        f"{r.nome} & {r.phishing} & {r.legitimo} & {str(r.delta_cliff).replace('.', ',').replace('-', '$-$')} & {'--' if np.isnan(r.outliers_pct) else str(r.outliers_pct).replace('.', ',')} \\\\" for r in t.itertuples()
    )
    (SAIDA / "tabela.tex").write_text(
        "% Gerado por experimento/analise_exploratoria.py\n"
        "\\begin{table}[H]\\centering\\footnotesize\n"
        f"\\caption{{Estatística descritiva dos 24 atributos por classe no conjunto ampliado ($n={len(X)}$)}}\\label{{tab:exploratoria}}\n"
        "\\begin{tabular}{p{.3\\textwidth}p{.19\\textwidth}p{.19\\textwidth}rr}\\toprule\n"
        f"Atributo & Phishing ($n={len(phish)}$)$^a$ & Legítimo ($n={len(leg)}$)$^a$ & $\\delta$ de Cliff$^b$ & \\textit{{Outliers}}$^c$ \\\\\\midrule\n"
        + corpo + "\n\\bottomrule\\end{tabular}\n"
        "\\par\\smallskip\\parbox{.92\\textwidth}{\\scriptsize $^a$ Mediana [1º--3º quartil]; para atributos binários, percentual de URLs com o atributo. "
        "$^b$ Tamanho de efeito entre $-1$ e $1$: valores positivos indicam valores maiores no phishing; $|\\delta| \\geq 0{,}474$ é convencionalmente considerado grande. $^c$ Percentual de URLs fora de 1,5 intervalo interquartil (regra de Tukey), nas duas classes juntas.}\n"
        "\\fonte{Elaborada pelo autor a partir de \\path{experimento/resultados/exploratoria/descritiva.csv}.}\n\\end{table}\n",
        encoding="utf-8",
    )

    corr = X.drop(columns=[c for c in BINARIOS if X[c].nunique() < 2]).corr(method="spearman")
    fig, ax = plt.subplots(figsize=(9, 7.5))
    im = ax.imshow(corr, cmap="RdBu_r", vmin=-1, vmax=1)
    rot = [NOMES[c].replace("``\\&''", "&") for c in corr.columns]
    ax.set_xticks(range(len(rot)), rot, rotation=90, fontsize=7); ax.set_yticks(range(len(rot)), rot, fontsize=7)
    for i in range(len(corr)):
        for j in range(len(corr)):
            v = corr.iloc[i, j]
            ax.text(j, i, f"{v:.1f}".replace(".", ",").replace("-0,0", "0,0"), ha="center", va="center", fontsize=4.5, color="white" if abs(v) > .6 else "#102A43")
    fig.colorbar(im, ax=ax, shrink=.75, label="Correlação de Spearman")
    FIG_COR.parent.mkdir(exist_ok=True)
    fig.tight_layout(); fig.savefig(FIG_COR)
    pares = [(NOMES[a], NOMES[b], round(corr.loc[a, b], 2)) for i, a in enumerate(corr) for b in corr.columns[i + 1:] if abs(corr.loc[a, b]) >= .8]
    resumo = dict(linhas=len(dados), colunas_brutas=len(dados.columns), atributos=X.shape[1],
                  ausentes_atributos=int(X.isna().sum().sum()), ausentes_url_rotulo_dominio=int(dados[["url", "label", "dominio"]].isna().sum().sum()),
                  classes={"phishing": int((y == 1).sum()), "legitimo": int((y == 0).sum())},
                  fontes_positivos=dados[y == 1].fonte.value_counts().to_dict(), faixas_negativos=dados[y == 0].faixa.value_counts().to_dict(),
                  pares_correlacao_alta=pares, constantes=[NOMES[c] for c in X if X[c].nunique() < 2])
    (SAIDA / "resumo.json").write_text(json.dumps(resumo, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    print(json.dumps(resumo, ensure_ascii=False, default=str))


if __name__ == "__main__":
    main()

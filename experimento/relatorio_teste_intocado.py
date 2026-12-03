"""Tabela e figura do teste intocado, a partir das saídas da avaliação única.

Não recalcula nem reavalia o modelo: lê ``teste_intocado/resultado.json`` e
``teste_intocado/predicoes.csv`` (gravados por ``avaliar.py`` em 31/10/2026) e os compara
com a validação cruzada agrupada do conjunto ampliado (``resultados/ampliado``).

Saídas:
- resultados/teste_intocado/tabela.tex (tab:teste-intocado)
- resultados/teste_intocado/por_dia.csv e resumo.json (análises secundárias descritivas)
- figuras/teste_intocado.pdf (matriz de confusão e recall/FPR por estrutura)
"""
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

P = Path(__file__).resolve().parent
T = P / "teste_intocado"
A = P / "resultados/ampliado"
SAIDA = P / "resultados/teste_intocado"
FIG = P.parent / "figuras"
AZUL, LARANJA = "#1F6FB2", "#D9822B"
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False})
virg = lambda v, d=3: f"{v:.{d}f}".replace(".", ",")


def f1_tudo(y) -> float:
    """F1 do controle que classifica todas as URLs como phishing (recall 1, precisão = prevalência)."""
    p = float(np.mean(y))
    return 2 * p / (p + 1)


def main() -> None:
    SAIDA.mkdir(parents=True, exist_ok=True)
    r = json.loads((T / "resultado.json").read_text(encoding="utf-8"))
    d = pd.read_csv(T / "predicoes.csv")
    d["previsto"] = (d.score >= 0.5).astype(int)
    cv = pd.read_csv(A / "resumo.csv").set_index("modelo").loc["LR lexical"]
    sub = pd.read_csv(A / "subgrupos.csv")
    sub = sub[(sub.modelo == "LR lexical") & (sub.campo == "tem_caminho")].set_index("grupo")
    oof = pd.read_csv(A / "predicoes_oof.csv")
    oof_lr = oof[(oof.modelo == "LR lexical") & (oof.repeticao == 1)]

    g, com, sem = r["geral"], r["por_estrutura"]["com_caminho"], r["por_estrutura"]["sem_caminho"]
    auc_int = roc_auc_score(d.label, d.score)
    linhas = [
        ("F1", cv.f1_media, g["f1"]),
        ("Precisão", cv.precisao, g["precisao"]),
        ("Recall", cv.recall, g["recall"]),
        ("FPR", cv.fpr, g["fpr"]),
        ("AP", cv.ap, g["ap"]),
        ("ROC AUC", cv.roc_auc, auc_int),
        ("Brier", cv.brier, g["brier"]),
        ("Recall, URLs com caminho", sub.loc["True", "recall"], com["recall"]),
        ("Recall, URLs sem caminho", sub.loc["False", "recall"], sem["recall"]),
        ("FPR, URLs com caminho", sub.loc["True", "fpr"], com["fpr"]),
        ("FPR, URLs sem caminho", np.nan, sem["fpr"]),
        ("Controle ``sem caminho $\\rightarrow$ phishing'' (F1)", 0.708, r["controle_sem_caminho"]),
        ("Controle ``tudo é phishing'' (F1)", f1_tudo(oof_lr.label), f1_tudo(d.label)),
    ]
    corpo = "\n".join(
        f"{n}&{'---' if np.isnan(a) else virg(a)}&{virg(b)}&"
        f"{'---' if np.isnan(a) else virg(b - a).replace('-', '$-$') if b < a else '+' + virg(b - a)}\\\\"
        for n, a, b in linhas
    )
    ic_r, ic_f = g["ic95_recall"], g["ic95_fpr"]
    tex = rf"""\begin{{table}}[H]
\centering
\caption{{Teste intocado: LR lexical congelada em dados coletados de 17 a 30/10/2026, comparada à validação cruzada agrupada}}\label{{tab:teste-intocado}}
\small
\begin{{tabularx}}{{\textwidth}}{{Y P{{2.6cm}} P{{2.6cm}} P{{1.6cm}}}}
\toprule Métrica&Validação cruzada (conjunto ampliado)&Teste intocado ({g['n']} URLs)&Diferença\\\midrule
{corpo}
\bottomrule
\end{{tabularx}}
\fonte{{Elaborada pelo autor. Limiar 0,5. Validação cruzada: média das 15 avaliações agrupadas por domínio (Seção~\ref{{sec:resultados-ampliado}}); no conjunto ampliado, todos os negativos tinham caminho, por isso a FPR sem caminho não existe. Teste intocado: {r['dias_de_coleta']} dias de coleta, {r['dominios']} domínios, IC 95\% do recall {virg(ic_r[0])}--{virg(ic_r[1])} e da FPR {virg(ic_f[0])}--{virg(ic_f[1])}.}}
\end{{table}}
"""
    tex = tex.replace("&+0,000\\\\", "&0,000\\\\")
    (SAIDA / "tabela.tex").write_text(tex, encoding="utf-8")

    # análises secundárias descritivas (não alteram o resultado primário)
    pos, neg = d[d.label == 1], d[d.label == 0]
    por_dia = pd.DataFrame({
        "positivos": pos.groupby("dia").size(), "recall": pos.groupby("dia").previsto.mean(),
        "negativos": neg.groupby("dia").size(), "fpr": neg.groupby("dia").previsto.mean(),
    }).fillna(0)
    por_dia.to_csv(SAIDA / "por_dia.csv")
    semana = np.where(d.dia >= "2026-10-24", "segunda", "primeira")
    resumo = {
        "roc_auc": auc_int,
        "recall_por_semana": d[d.label == 1].groupby(semana[d.label == 1]).previsto.mean().to_dict(),
        "fpr_por_semana": d[d.label == 0].groupby(semana[d.label == 0]).previsto.mean().to_dict(),
        "fpr_por_tipo_pagina": neg.groupby("tipo_pagina").previsto.mean().to_dict(),
        "fpr_por_faixa": neg.groupby("faixa").previsto.mean().to_dict(),
        "recall_por_fonte_e_caminho": {f"{a}|{b}": v for (a, b), v in pos.groupby(["fonte", "tem_caminho"]).previsto.mean().items()},
    }
    (SAIDA / "resumo.json").write_text(json.dumps(resumo, ensure_ascii=False, indent=2), encoding="utf-8")

    # figura: matriz de confusão + recall e FPR por estrutura (validação cruzada x teste intocado)
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.4), gridspec_kw={"width_ratios": [1, 1.5]})
    cm = np.array([[g["vn"], g["fp"]], [g["fn"], g["vp"]]])
    ax[0].imshow(cm, cmap="Blues", vmin=0, vmax=g["n"] / 2)
    rot = [["VN", "FP"], ["FN", "VP"]]
    for i in range(2):
        for j in range(2):
            cor = "white" if cm[i, j] > g["n"] / 4 else "black"
            ax[0].text(j, i, f"{rot[i][j]}\n{cm[i, j]}", ha="center", va="center", color=cor, fontsize=10)
    ax[0].set_xticks([0, 1], ["Legítima", "Phishing"]); ax[0].set_yticks([0, 1], ["Legítima", "Phishing"])
    ax[0].set_xlabel("Previsto"); ax[0].set_ylabel("Real"); ax[0].set_title("Matriz de confusão (teste intocado)")
    for s in ax[0].spines.values():
        s.set_visible(False)
    grupos = ["Recall\ncom caminho", "Recall\nsem caminho", "FPR\ncom caminho", "FPR\nsem caminho"]
    v_cv = [sub.loc["True", "recall"], sub.loc["False", "recall"], sub.loc["True", "fpr"], np.nan]
    v_in = [com["recall"], sem["recall"], com["fpr"], sem["fpr"]]
    x = np.arange(4)
    ax[1].bar(x - .19, v_cv, .36, color=AZUL, label="Validação cruzada")
    ax[1].bar(x + .19, v_in, .36, color=LARANJA, label="Teste intocado")
    for xi, (a, b) in enumerate(zip(v_cv, v_in)):
        if not np.isnan(a):
            ax[1].text(xi - .19, a + .02, virg(a, 2), ha="center", fontsize=8)
        ax[1].text(xi + .19, b + .02, virg(b, 2), ha="center", fontsize=8)
    ax[1].text(3 - .19, .03, "não\nexiste", ha="center", fontsize=7, color="#5B6B7B")
    ax[1].set_xticks(x, grupos); ax[1].set_ylim(0, 1.1); ax[1].legend(frameon=False, fontsize=8, loc="upper right")
    ax[1].set_title("Desempenho por estrutura da URL")
    ax[1].yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: virg(v, 1)))
    fig.tight_layout(); fig.savefig(FIG / "teste_intocado.pdf"); plt.close(fig)
    print(json.dumps(resumo, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()

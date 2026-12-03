"""Apresentação padronizada dos dados e da avaliação do conjunto ampliado.

Segue o fluxo de trabalho de aprendizado de máquina adotado na disciplina (carregamento, análise
exploratória, avaliação e interpretação) e gera, sem acessar nenhuma URL e sem treinar de novo os
modelos avaliados:

Carregamento do dataset
- resultados/apresentacao/estrutura.tex: equivalente a ``df.info()`` (coluna, tipo, não nulos, descrição);
- resultados/apresentacao/primeiras_linhas.tex: equivalente a ``df.head()`` (URLs neutralizadas);
Análise exploratória
- resultados/apresentacao/descritiva_geral.tex: equivalente a ``df.describe()`` dos 24 atributos;
- figuras/ampliado_histogramas.pdf: histogramas dos atributos por classe (``df.hist()``);
- figuras/ampliado_categoricas.pdf e resultados/apresentacao/categoricas.tex: contagem e percentual da
  variável-alvo e das variáveis categóricas (``value_counts()`` e ``value_counts(normalize=True)``);
- figuras/ampliado_boxplots.pdf: boxplots de todos os atributos contínuos por classe (atípicos);
- figuras/ampliado_correlacao_alvo.pdf: correlação de cada atributo com a variável-alvo;
Avaliação e interpretação
- figuras/ampliado_matrizes_confusao.pdf: matrizes de confusão em mapa de calor;
- resultados/apresentacao/relatorio_classificacao.tex: ``classification_report`` por classe;
- figuras/ampliado_roc.pdf: curvas ROC e AUC;
- figuras/ampliado_importancia.pdf e resultados/apresentacao/importancia.csv: coeficientes da LR congelada
  e importância por permutação da Random Forest.
Comparação final
- figuras/ampliado_comparacao_final.pdf: acurácia, precisão, recall e F1 dos sete procedimentos e F1 com o
  atalho de caminho controlado (S2), a partir dos resultados já salvos.
As avaliações usam as previsões fora da dobra da primeira repetição (predicoes_oof.csv), já congeladas.
"""

from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.metrics import auc, classification_report, roc_curve
from sklearn.model_selection import StratifiedGroupKFold

from analise_exploratoria import BINARIOS, NOMES
from atributos_ampliados import url_features

P = Path(__file__).resolve().parent
FIG = P.parent / "figuras"
SAIDA = P / "resultados/apresentacao"
AZUL, LARANJA = "#1F6FB2", "#D9822B"
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False})
virg = lambda v, d=2: f"{v:.{d}f}".replace(".", ",")
nome = lambda c: NOMES[c].replace("``\\&''", "&")

DESCRICAO = {
    "url": "URL normalizada (única entrada do modelo)",
    "label": "Variável-alvo: 1 = phishing, 0 = legítima",
    "dominio": "Domínio registrável (PSL), usado para agrupar as partições",
    "fonte": "Origem do rótulo (OpenPhish, PhishTank ou proveniência)",
    "faixa": "Faixa de popularidade no Tranco (negativos) ou ``positivo''",
    "rank": "Posição no Tranco (0 nos positivos)",
    "brasileiro": "Domínio sob sufixo \\texttt{.br}",
    "coleta_utc": "Data e hora da coleta",
    "titulo": "Título da página legítima verificada",
    "evidencia": "Trecho de texto da página legítima",
    "http": "Código HTTP da verificação da página legítima",
    "sha256_html": "Hash do HTML da página legítima",
    "validacao": "Tipo de validação técnica do negativo",
    "revisao_humana": "Registro de revisão humana na coleta",
    "primeira_data_fonte": "Primeira data informada pela fonte (PhishTank)",
    "status": "Situação do positivo na fonte; nunca acessado",
    "tem_caminho": "URL possui caminho além da raiz",
}
TIPO = {"object": "texto", "str": "texto", "string": "texto", "int64": "inteiro", "float64": "real", "bool": "booleano"}


def neutralizar(u, n=46):
    """Escreve a URL de forma não clicável (hxxp, [.]) e a encurta para a tabela."""
    u = u.replace("https://", "hxxps://").replace("http://", "hxxp://")
    esq, _, dir_ = u.partition("://")
    host, barra, resto = dir_.partition("/")
    u = f"{esq}://{host.replace('.', '[.]')}{barra}{resto}"
    return u if len(u) <= n else u[: n - 3] + "..."


def tex(s):
    return str(s).replace("\\", "/").replace("_", "\\_").replace("%", "\\%").replace("&", "\\&").replace("#", "\\#")


def tabela(nome_arq, legenda, rotulo, colunas, cabecalho, linhas, fonte, tamanho="footnotesize"):
    (SAIDA / nome_arq).write_text(
        f"% Gerado por experimento/apresentacao_dados.py\n\\begin{{table}}[H]\\centering\\{tamanho}\n"
        f"\\caption{{{legenda}}}\\label{{{rotulo}}}\n\\begin{{tabular}}{{{colunas}}}\\toprule\n{cabecalho} \\\\\\midrule\n"
        + "\n".join(linhas) + f"\n\\bottomrule\\end{{tabular}}\n\\fonte{{{fonte}}}\n\\end{{table}}\n", encoding="utf-8")


def carregamento(dados):
    linhas = [f"{tex(c)} & {TIPO[str(dados[c].dtype)]} & {dados[c].notna().sum()} & {DESCRICAO[c]} \\\\" for c in dados.columns]
    tabela("estrutura.tex", f"Estrutura do arquivo do conjunto ampliado ({len(dados)} linhas e {dados.shape[1]} colunas)", "tab:estrutura-dataset",
           "p{.2\\textwidth}lr>{\\raggedright\\arraybackslash}p{.5\\textwidth}", "Coluna & Tipo & Não nulos & Descrição", linhas,
           "Elaborada pelo autor a partir de \\path{dados/ampliacao/dataset_ampliado.csv}, no formato de \\texttt{df.info()}.")
    exemplo = pd.concat([dados[dados.label == 1].head(3), dados[dados.label == 0].head(2)])
    linhas = [f"\\texttt{{{tex(neutralizar(r.url))}}} & {r.label} & {tex(r.fonte if r.label else 'Tranco')} & {tex(r.faixa)} \\\\" for r in exemplo.itertuples()]
    tabela("primeiras_linhas.tex", "Primeiras linhas de cada classe no conjunto ampliado (colunas principais)", "tab:primeiras-linhas",
           "lrll", "URL (neutralizada) & Rótulo & Fonte & Faixa", linhas,
           "Elaborada pelo autor a partir de \\path{dataset_ampliado.csv}, no formato de \\texttt{df.head()}. URLs escritas com \\texttt{hxxp} e \\texttt{[.]} para não serem clicáveis.", "scriptsize")


def exploratoria(dados, X):
    d = X.describe().T
    linhas = [f"{nome(c).replace('&', chr(92) + '&')} & {virg(r['mean'])} & {virg(r['std'])} & {virg(r['min'])} & {virg(r['25%'])} & {virg(r['50%'])} & {virg(r['75%'])} & {virg(r['max'])} \\\\"
              for c, r in d.iterrows()]
    tabela("descritiva_geral.tex", f"Estatística descritiva dos 24 atributos no conjunto ampliado ($n={len(X)}$)", "tab:descritiva-geral",
           "lrrrrrrr", "Atributo & Média & DP & Mín. & 1º quartil & Mediana & 3º quartil & Máx.", linhas,
           "Elaborada pelo autor, no formato de \\texttt{df.describe()}. DP: desvio-padrão. Atributos binários: a média é a proporção de URLs com o atributo.")
    y = dados.label.values
    cont = [c for c in X.columns if c not in BINARIOS]
    fig, eixos = plt.subplots(4, 5, figsize=(11, 8.4))
    for ax, c in zip(eixos.ravel(), cont):
        bins = np.histogram_bin_edges(X[c], bins=20)
        ax.hist(X[c][y == 0], bins=bins, alpha=.6, color=AZUL, label="Legítimo")
        ax.hist(X[c][y == 1], bins=bins, alpha=.6, color=LARANJA, label="Phishing")
        ax.set_title(nome(c), fontsize=8.5)
        ax.tick_params(labelsize=7)
    for ax in eixos.ravel()[len(cont):]:
        ax.axis("off")
    eixos[0, 0].legend(fontsize=7, frameon=False)
    fig.tight_layout(); fig.savefig(FIG / "ampliado_histogramas.pdf"); plt.close(fig)

    fig, eixos = plt.subplots(1, 3, figsize=(11, 3.2), gridspec_kw={"width_ratios": [1, 1.3, 1.8]})
    partes = [("Variável-alvo", dados.label.map({1: "Phishing", 0: "Legítimo"}).value_counts()),
              ("Fonte dos positivos", dados[dados.label == 1].fonte.value_counts()),
              ("Faixa dos negativos", dados[dados.label == 0].faixa.replace({"institucional_br": "institucional .br"}).value_counts())]
    for ax, (titulo, vc) in zip(eixos, partes):
        ax.barh(vc.index[::-1], vc.values[::-1], color=AZUL)
        for i, v in enumerate(vc.values[::-1]):
            ax.text(v, i, f" {v}", va="center", fontsize=8)
        ax.set_title(titulo, fontsize=9.5); ax.set_xlim(0, vc.max() * 1.18)
    fig.tight_layout(); fig.savefig(FIG / "ampliado_categoricas.pdf"); plt.close(fig)

    linhas = []
    blocos = [("Variável-alvo", dados.label.map({1: "Phishing (1)", 0: "Legítimo (0)"})),
              ("Fonte dos positivos", dados[dados.label == 1].fonte),
              ("Faixa dos negativos", dados[dados.label == 0].faixa.replace({"institucional_br": "institucional .br"})),
              ("Caminho nos positivos", dados[dados.label == 1].tem_caminho.map({True: "com caminho", False: "sem caminho"})),
              ("Caminho nos negativos", dados[dados.label == 0].tem_caminho.map({True: "com caminho", False: "sem caminho"})),
              ("Sufixo .br (negativos)", dados[dados.label == 0].brasileiro.map({True: "sim", False: "não"})),
              ("Sufixo .br (positivos)", dados[dados.label == 1].brasileiro.map({True: "sim", False: "não"}))]
    for titulo, serie in blocos:
        vc = serie.value_counts()
        for i, (k, v) in enumerate(vc.items()):
            linhas.append(f"{tex(titulo) if i == 0 else ''} & {tex(k)} & {v} & {virg(100 * v / vc.sum(), 1)}\\% \\\\")
    tabela("categoricas.tex", "Distribuição da variável-alvo e das variáveis categóricas no conjunto ampliado", "tab:categoricas",
           "llrr", "Variável & Categoria & URLs & Percentual", linhas,
           "Elaborada pelo autor a partir de \\path{experimento/apresentacao_dados.py}, no formato de \\texttt{value\\_counts(normalize=True)}.")

    fig, eixos = plt.subplots(4, 5, figsize=(11, 8.4))
    for ax, c in zip(eixos.ravel(), cont):
        ax.boxplot([X[c][y == 0], X[c][y == 1]], tick_labels=["Legítimo", "Phishing"], widths=.55,
                   medianprops=dict(color=LARANJA, linewidth=1.6), flierprops=dict(markersize=1.5, alpha=.4))
        ax.set_title(nome(c), fontsize=8.5); ax.tick_params(labelsize=7); ax.grid(axis="y", alpha=.3)
    for ax in eixos.ravel()[len(cont):]:
        ax.axis("off")
    fig.tight_layout(); fig.savefig(FIG / "ampliado_boxplots.pdf"); plt.close(fig)

    var = [c for c in X.columns if X[c].nunique() > 1]
    cor = X[var].apply(lambda col: col.corr(pd.Series(y, index=X.index), method="spearman")).sort_values()
    cor.round(4).rename("spearman_com_alvo").to_csv(SAIDA / "correlacao_alvo.csv")
    fig, ax = plt.subplots(figsize=(7.2, 5.8))
    ax.barh([nome(c) for c in cor.index], cor.values, color=[LARANJA if v > 0 else AZUL for v in cor.values])
    ax.axvline(0, color="#102A43", lw=.8); ax.grid(axis="x", alpha=.3)
    ax.set_xlabel("Correlação de Spearman com a variável-alvo (1 = phishing)"); ax.tick_params(labelsize=8)
    fig.tight_layout(); fig.savefig(FIG / "ampliado_correlacao_alvo.pdf"); plt.close(fig)


def avaliacao(dados, X):
    oof = pd.read_csv(P / "resultados/ampliado/predicoes_oof.csv")
    oof = oof[oof.repeticao == 1]
    modelos = list(dict.fromkeys(oof.modelo))
    linhas = []
    for m in modelos:
        s = oof[oof.modelo == m].sort_values("linha")
        rep = classification_report(s.label, (s.score >= .5).astype(int), output_dict=True, zero_division=0)
        for i, (k, rot) in enumerate([("0", "Legítimo (0)"), ("1", "Phishing (1)"), ("macro avg", "Média macro"), ("weighted avg", "Média ponderada")]):
            r = rep[k]
            linhas.append(f"{m if i == 0 else ''} & {rot} & {virg(r['precision'], 3)} & {virg(r['recall'], 3)} & {virg(r['f1-score'], 3)} & {int(r['support'])} \\\\")
        linhas.append(f" & Acurácia & & & {virg(rep['accuracy'], 3)} & {int(rep['macro avg']['support'])} \\\\")
        linhas.append("\\midrule")
    tabela("relatorio_classificacao.tex", "Relatório de classificação por classe (primeira repetição, previsões fora da dobra, limiar 0,5)", "tab:relatorio-classificacao",
           "llrrrr", "Procedimento & Classe & Precisão & Recall & F1 & Suporte", linhas[:-1],
           "Elaborada pelo autor a partir de \\path{predicoes_oof.csv}, no formato de \\texttt{classification\\_report} do scikit-learn.")

    fig, eixos = plt.subplots(1, len(modelos), figsize=(12, 3.1))
    for ax, m in zip(eixos, modelos):
        s_ = oof[oof.modelo == m]
        cm = pd.crosstab(s_.label, (s_.score >= .5).astype(int)).reindex(index=[0, 1], columns=[0, 1], fill_value=0).values
        ax.imshow(cm, cmap="Blues", vmin=0, vmax=len(s_) / 2)
        for i in range(2):
            for j in range(2):
                ax.text(j, i, f"{cm[i, j]}", ha="center", va="center", fontsize=11, color="white" if cm[i, j] > len(s_) / 4 else "#102A43")
        ax.set_xticks([0, 1], ["Legítimo", "Phishing"], fontsize=8); ax.set_yticks([0, 1], ["Legítimo", "Phishing"], fontsize=8)
        ax.set_xlabel("Previsto", fontsize=8); ax.set_title(m, fontsize=9.5)
    eixos[0].set_ylabel("Real", fontsize=8)
    fig.tight_layout(); fig.savefig(FIG / "ampliado_matrizes_confusao.pdf"); plt.close(fig)

    fig, ax = plt.subplots(figsize=(5.6, 4.4))
    for m in modelos:
        s = oof[oof.modelo == m]
        fpr, tpr, _ = roc_curve(s.label, s.score)
        ax.plot(fpr, tpr, lw=1.6, label=f"{m} (AUC = {virg(auc(fpr, tpr), 3)})")
    ax.plot([0, 1], [0, 1], "--", color="#9AA8B6", lw=1)
    ax.set_xlabel("Taxa de falsos positivos"); ax.set_ylabel("Taxa de verdadeiros positivos (recall)")
    ax.legend(fontsize=7.5, frameon=False, loc="lower right")
    fig.tight_layout(); fig.savefig(FIG / "ampliado_roc.pdf"); plt.close(fig)

    # Interpretação: coeficientes da LR congelada do protótipo (atributos padronizados) e
    # importância por permutação da Random Forest, medida fora da dobra na primeira repetição.
    lr = joblib.load(P / "resultados/ampliado/phishguard_ampliado.joblib")
    coef = pd.Series(lr[-1].coef_[0], index=X.columns)
    y, g = dados.label.values, dados.dominio.values
    imp = np.zeros(X.shape[1])
    for tr, te in StratifiedGroupKFold(5, shuffle=True, random_state=42).split(X, y, g):
        rf = RandomForestClassifier(n_estimators=400, min_samples_leaf=2, class_weight="balanced", random_state=42, n_jobs=2).fit(X.iloc[tr], y[tr])
        imp += permutation_importance(rf, X.iloc[te], y[te], scoring="f1", n_repeats=10, random_state=42, n_jobs=1).importances_mean / 5
    res = pd.DataFrame({"atributo": X.columns, "nome": [nome(c) for c in X.columns], "coef_lr": coef.values, "importancia_rf": imp})
    res.to_csv(SAIDA / "importancia.csv", index=False)
    fig, eixos = plt.subplots(1, 2, figsize=(11, 5.2))
    a = res.reindex(res.coef_lr.abs().sort_values().index).tail(12)
    eixos[0].barh(a.nome, a.coef_lr, color=[LARANJA if v > 0 else AZUL for v in a.coef_lr])
    eixos[0].axvline(0, color="#102A43", lw=.8)
    eixos[0].set_title("LR do PhishGuard: coeficientes (atributos padronizados)", fontsize=9.5)
    eixos[0].set_xlabel("Coeficiente (> 0 aumenta o escore de phishing)")
    b = res.sort_values("importancia_rf").tail(12)
    eixos[1].barh(b.nome, b.importancia_rf, color=AZUL)
    eixos[1].set_title("Random Forest: importância por permutação", fontsize=9.5)
    eixos[1].set_xlabel("Queda média do F1 ao embaralhar o atributo")
    fig.tight_layout(); fig.savefig(FIG / "ampliado_importancia.pdf"); plt.close(fig)
    print(res.sort_values("coef_lr", key=abs, ascending=False).head(8).to_string(index=False))
    print(res.sort_values("importancia_rf", ascending=False).head(8).to_string(index=False))


def comparacao_final():
    """Acurácia, precisão, recall e F1 dos sete procedimentos e F1 com o atalho de caminho controlado (S2)."""
    R = P / "resultados"
    res = pd.read_csv(R / "ampliado/resumo.csv").set_index("modelo")
    dob = pd.read_csv(R / "ampliado/dobras.csv")
    dob["acuracia"] = (dob.tp + dob.tn) / (dob.tp + dob.tn + dob.fp + dob.fn)
    linhas = {m: dict(Acurácia=dob[dob.modelo == m].acuracia.mean(), Precisão=r.precisao, Recall=r.recall, F1=r.f1_media) for m, r in res.iterrows()}
    # boosting e CNN: acurácia a partir de recall e FPR em cada partição (mesmas partições do conjunto ampliado)
    cls = dob[dob.modelo == "LR lexical"].assign(P=lambda d: d.tp + d.fn, N=lambda d: d.tn + d.fp)[["repeticao", "dobra", "P", "N"]]
    cp = pd.read_csv(R / "comparacao_primarios/dobras.csv").merge(cls, on=["repeticao", "dobra"])
    cp["acuracia"] = (cp.recall * cp.P + (1 - cp.fpr) * cp.N) / (cp.P + cp.N)
    for m in ["Boosting lexical", "CNN de caracteres"]:
        d = cp[(cp.conjunto == "Original") & (cp.modelo == m)]
        linhas[m] = dict(Acurácia=d.acuracia.mean(), Precisão=d.precisao.mean(), Recall=d.recall.mean(), F1=d.f1.mean())
    met = pd.DataFrame(linhas).T
    s2 = pd.concat([pd.read_csv(R / "sensibilidade_caminho/resumo.csv"), pd.read_csv(R / "comparacao_primarios/resumo.csv")])
    s2 = s2[s2.conjunto == "Caminho equilibrado"].drop_duplicates("modelo").set_index("modelo").f1_media
    met["F1 (S2)"] = s2.reindex(met.index)
    met.round(4).to_csv(SAIDA / "comparacao_final.csv")
    ordem = met.sort_values("F1").index
    fig, eixos = plt.subplots(1, 2, figsize=(11.5, 4.6), gridspec_kw={"width_ratios": [1.6, 1]})
    cores = ["#9AA8B6", "#5B7A99", AZUL, "#102A43"]
    h = .2
    for k, (col, cor) in enumerate(zip(["Acurácia", "Precisão", "Recall", "F1"], cores)):
        eixos[0].barh(np.arange(len(ordem)) + (k - 1.5) * h, met.loc[ordem, col], height=h, color=cor, label=col)
    eixos[0].set_yticks(range(len(ordem)), ordem, fontsize=8); eixos[0].set_xlim(.8, .97); eixos[0].legend(fontsize=8, frameon=False, loc="upper center", bbox_to_anchor=(.5, -.08), ncol=4)
    eixos[0].set_title("Conjunto original: médias nas 15 partições", fontsize=9.5); eixos[0].grid(axis="x", alpha=.3)
    for k, (col, cor) in enumerate([("F1", AZUL), ("F1 (S2)", LARANJA)]):
        eixos[1].barh(np.arange(len(ordem)) + (k - .5) * .35, met.loc[ordem, col], height=.35, color=cor, label="Original" if col == "F1" else "Caminho equilibrado (S2)")
    eixos[1].set_yticks(range(len(ordem)), [""] * len(ordem)); eixos[1].set_xlim(.85, .93)
    eixos[1].legend(fontsize=8, frameon=False, loc="upper center", bbox_to_anchor=(.5, -.08), ncol=2); eixos[1].set_title("F1 com o atalho de caminho controlado", fontsize=9.5); eixos[1].grid(axis="x", alpha=.3)
    fig.tight_layout(); fig.savefig(FIG / "ampliado_comparacao_final.pdf"); plt.close(fig)
    print(met.round(3).to_string())


def main():
    SAIDA.mkdir(parents=True, exist_ok=True)
    dados = pd.read_csv(P / "dados/ampliacao/dataset_ampliado.csv")
    X = pd.DataFrame([url_features(u) for u in dados.url])
    carregamento(dados)
    exploratoria(dados, X)
    avaliacao(dados, X)
    comparacao_final()


if __name__ == "__main__":
    main()

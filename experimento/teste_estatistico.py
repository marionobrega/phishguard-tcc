"""Comparação estatística dos procedimentos com o teste t corrigido de Nadeau e Bengio (2003).

Usa apenas o F1 por partição já salvo pelas análises anteriores; nenhum modelo é treinado de novo.
Em validação cruzada repetida (r repetições de k dobras), as n = r*k estimativas não são
independentes, porque os conjuntos de treino se sobrepõem. A correção de Nadeau e Bengio
substitui a variância 1/n do teste t pareado por (1/n + n_teste/n_treino).

Saídas: resultados/teste_estatistico/comparacoes.csv, variacao_s2.csv, tabela.tex e tabela_s2.tex.
"""
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

BASE = Path(__file__).resolve().parent
RES = BASE / "resultados"
SAIDA = RES / "teste_estatistico"
REFERENCIA = "LR lexical"


def carregar() -> pd.DataFrame:
    """F1 por partição nos conjuntos original e S2, para os sete procedimentos."""
    sens = pd.read_csv(RES / "sensibilidade_caminho" / "dobras.csv")
    comp = pd.read_csv(RES / "comparacao_primarios" / "dobras.csv")
    dados = pd.concat([sens, comp], ignore_index=True)
    dados = dados.drop_duplicates(subset=["conjunto", "modelo", "repeticao", "dobra"])
    # Confere que a coluna "Original" reproduz o protocolo principal.
    amp = pd.read_csv(RES / "ampliado" / "dobras.csv")
    orig = dados[dados.conjunto == "Original"].merge(amp, on=["modelo", "repeticao", "dobra"], suffixes=("", "_amp"))
    assert np.allclose(orig.f1, orig.f1_amp), "F1 por dobra diverge do protocolo principal"
    return dados


def razao_teste_treino() -> float:
    amp = pd.read_csv(RES / "ampliado" / "dobras.csv")
    amp = amp[amp.modelo == REFERENCIA]
    return float((amp.n_avaliacao / amp.n_treino).mean())


def nadeau_bengio(d: np.ndarray, razao: float) -> tuple[float, float, float, float]:
    n = len(d)
    media = d.mean()
    var = d.var(ddof=1)
    ep = np.sqrt((1 / n + razao) * var)
    t = media / ep if ep > 0 else 0.0
    p = 2 * stats.t.sf(abs(t), df=n - 1)
    meia = stats.t.ppf(0.975, df=n - 1) * ep
    return media, t, p, meia


def main() -> None:
    dados = carregar()
    razao = razao_teste_treino()
    linhas = []
    for conjunto in ["Original", "Caminho equilibrado"]:
        sub = dados[dados.conjunto == conjunto]
        ref = sub[sub.modelo == REFERENCIA].set_index(["repeticao", "dobra"]).f1
        for modelo in sub.modelo.unique():
            if modelo == REFERENCIA:
                continue
            outro = sub[sub.modelo == modelo].set_index(["repeticao", "dobra"]).f1
            d = (outro - ref).loc[ref.index].to_numpy()
            assert len(d) == 15
            media, t, p, meia = nadeau_bengio(d, razao)
            _, p_ingenuo = stats.ttest_rel(outro.loc[ref.index], ref)
            linhas.append({"conjunto": conjunto, "modelo": modelo, "dif_f1": media,
                           "ic95_inf": media - meia, "ic95_sup": media + meia,
                           "t_corrigido": t, "p_corrigido": p, "p_sem_correcao": p_ingenuo})
    res = pd.DataFrame(linhas)
    # Variação de cada procedimento entre o conjunto original e o S2 (mesmas partições).
    quedas = []
    for modelo in dados.modelo.unique():
        o = dados[(dados.conjunto == "Original") & (dados.modelo == modelo)].set_index(["repeticao", "dobra"]).f1
        e = dados[(dados.conjunto == "Caminho equilibrado") & (dados.modelo == modelo)].set_index(["repeticao", "dobra"]).f1
        d = (e - o).loc[o.index].to_numpy()
        media, t, p, meia = nadeau_bengio(d, razao)
        quedas.append({"modelo": modelo, "f1_original": o.mean(), "f1_s2": e.mean(), "variacao": media,
                       "ic95_inf": media - meia, "ic95_sup": media + meia, "t_corrigido": t, "p_corrigido": p})
    quedas = pd.DataFrame(quedas)
    SAIDA.mkdir(parents=True, exist_ok=True)
    quedas.to_csv(SAIDA / "variacao_s2.csv", index=False)
    print(quedas.to_string(index=False, float_format=lambda x: f"{x:.4f}"))
    res.to_csv(SAIDA / "comparacoes.csv", index=False)

    def fmt(x: float, casas: int = 3) -> str:
        return f"{x:+.{casas}f}".replace(".", "{,}") if casas else str(x)

    def num(x: float, casas: int = 3) -> str:
        return f"{x:.{casas}f}".replace(".", "{,}")

    corpo = []
    for conjunto, rotulo in [("Original", "Conjunto original"), ("Caminho equilibrado", "Caminho equilibrado (S2)")]:
        corpo.append(f"\\multicolumn{{5}}{{l}}{{\\textit{{{rotulo}}}}}\\\\")
        for _, r in res[res.conjunto == conjunto].iterrows():
            corpo.append(f"\\quad {r.modelo} & ${fmt(r.dif_f1)}$ & $[{fmt(r.ic95_inf)};\\ {fmt(r.ic95_sup)}]$ & {num(r.p_corrigido)} & {num(r.p_sem_correcao)} \\\\")
    tabela = (
        "\\begin{table}[H]\\centering\\footnotesize\n"
        "\\caption{Diferença de F1 em relação à LR lexical, com o teste $t$ corrigido de Nadeau e Bengio}\\label{tab:teste-estatistico}\n"
        "\\begin{tabular}{p{.36\\textwidth}rrrr}\\toprule\n"
        "Procedimento & $\\Delta$F1 & IC 95\\% corrigido & $p$ corrigido & $p$ sem correção \\\\\\midrule\n"
        + "\n".join(corpo) +
        "\n\\bottomrule\\end{tabular}\n"
        f"\\fonte{{Elaborada pelo autor a partir de \\path{{experimento/teste_estatistico.py}}. $\\Delta$F1 positivo indica F1 maior que o da LR lexical; 15 partições pareadas (3 repetições $\\times$ 5 dobras), razão teste/treino de {num(razao, 3)} e 14 graus de liberdade.}}\n"
        "\\end{table}\n")
    def linha_s2(r) -> str:
        if r.ic95_inf == r.ic95_sup:  # variação idêntica em todas as partições (procedimento ignora o caminho)
            return f"{r.modelo} & {num(r.f1_original)} & {num(r.f1_s2)} & ${fmt(r.variacao)}$ & --- & --- \\\\"
        return f"{r.modelo} & {num(r.f1_original)} & {num(r.f1_s2)} & ${fmt(r.variacao)}$ & $[{fmt(r.ic95_inf)};\\ {fmt(r.ic95_sup)}]$ & {num(r.p_corrigido)} \\\\"

    corpo2 = [linha_s2(r) for _, r in quedas.iterrows()]
    tabela2 = (
        "\\begin{table}[H]\\centering\\footnotesize\n"
        "\\caption{Variação do F1 de cada procedimento entre o conjunto original e o S2, com o teste $t$ corrigido}\\label{tab:teste-s2}\n"
        "\\begin{tabular}{p{.3\\textwidth}rrrrr}\\toprule\n"
        "Procedimento & F1 original & F1 S2 & Variação & IC 95\\% corrigido & $p$ corrigido \\\\\\midrule\n"
        + "\n".join(corpo2) +
        "\n\\bottomrule\\end{tabular}\n"
        "\\fonte{Elaborada pelo autor a partir de \\path{experimento/teste_estatistico.py}. Diferenças pareadas pelas mesmas 15 partições; 14 graus de liberdade. A LR só host não usa o caminho e tem o mesmo F1 nos dois conjuntos.}\n"
        "\\end{table}\n")
    (SAIDA / "tabela.tex").write_text(tabela, encoding="utf-8")
    (SAIDA / "tabela_s2.tex").write_text(tabela2, encoding="utf-8")
    print(res.to_string(index=False, float_format=lambda x: f"{x:.4f}"))
    print("razao teste/treino", round(razao, 4))


if __name__ == "__main__":
    main()

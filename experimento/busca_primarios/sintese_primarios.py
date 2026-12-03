"""Gera números, tabelas e referências da leitura integral dos estudos primários.

Entradas: ``extracao_40.csv`` (fichas) e ``registro_leitura_integral.csv``.
Saídas (incluídas no TCC): ``sintese.tex`` (macros e tabelas do Capítulo 5),
``apendice_tabela.tex`` (tabela completa) e ``../../referencias_primarios.bib``.
"""

import re
import unicodedata
from pathlib import Path

import pandas as pd

AQUI = Path(__file__).resolve().parent
RAIZ = AQUI.parent.parent

FAM = {"atributos manuais/ML clássico": "ML clássico", "híbrido com conteúdo": "Híbrido",
       "sequência/CNN-RNN": "CNN/RNN", "transformer/LLM": "Transformer/LLM"}


def tex(s: str) -> str:
    s = str(s)
    for a, b in [("\\", r"\textbackslash{}"), ("&", r"\&"), ("%", r"\%"), ("$", r"\$"), ("#", r"\#"),
                 ("_", r"\_"), ("{", r"\{"), ("}", r"\}"), ("~", r"\textasciitilde{}"), ("^", r"\^{}")]:
        s = s.replace(a, b)
    s = s.replace("**", "").replace("→", "$\\rightarrow$")
    return s


def num(x: float, casas: int = 1) -> str:
    return f"{x:.{casas}f}".replace(".", ",")


def sobrenome(autores: str) -> str:
    primeiro = re.split(r";|,| and ", str(autores))[0].strip()
    partes = primeiro.replace(".", ". ").split()
    partes = [p for p in partes if len(p.strip(".")) > 1] or partes
    if not partes:
        return "Autor"
    # Scopus usa "Sobrenome I."; IEEE e OpenAlex, "Nome Sobrenome"
    return partes[0] if re.match(r"^[A-Z]\.?$", (primeiro.split() or [""])[-1]) else partes[-1]


SOBRENOME = {"S3707": "Rajshree", "S0143": "Do Xuan"}


def citacao(r) -> str:
    n = len([a for a in re.split(r";| and ", str(r.autores)) if a.strip()])
    nome = SOBRENOME.get(r.id) or sobrenome(r.autores)
    return f"{tex(nome)}{' et al.' if n > 1 else ''} ({r.ano}) \\cite{{{chave(r.id)}}}"


def chave(i: str) -> str:
    return f"prim{i.lower()}"


def bib(f: pd.DataFrame) -> str:
    out = ["% Estudos primários lidos na íntegra (busca de 18/10/2026); gerado por sintese_primarios.py\n"]
    for _, r in f.iterrows():
        autores = " and ".join(a.strip() for a in re.split(r";", str(r.autores)) if a.strip()) or "Autor desconhecido"
        conf = bool(re.search(r"conference|proceedings|workshop|symposium|lecture notes", str(r.veiculo), re.I))
        tipo, campo = ("inproceedings", "booktitle") if conf else ("article", "journal")
        doi = re.sub(r"^https?://(dx\.)?doi\.org/", "", str(r.doi or ""))
        linhas = [f"@{tipo}{{{chave(r.id)},", f"  author={{{autores}}},", f"  title={{{{{r.titulo.replace('&', chr(92) + '&')}}}}},",
                  f"  year={{{r.ano}}},", f"  {campo}={{{(r.veiculo or 'Não informado').replace('&', chr(92) + '&')}}},"]
        if doi:
            linhas += [f"  doi={{{doi}}},", f"  note={{DOI: {doi}}},"]
        linhas.append("}\n")
        out.append("\n".join(linhas))
    return "\n".join(out)


def main() -> None:
    f = pd.read_csv(AQUI / "extracao_40.csv", dtype=str).fillna("")
    reg = pd.read_csv(AQUI / "registro_leitura_integral.csv", dtype=str).fillna("")
    reg["o"] = reg.ordem_sorteio.astype(int)
    percorridos = []
    for fam, g in reg.groupby("familia_tecnica"):
        # família com cota cheia: até o último incluído; incompleta: até o último registro com decisão
        cota = int(g.cota_familia.iloc[0])
        if (g.situacao == "incluído").sum() >= cota:
            ult = g[g.situacao == "incluído"].o.max()
        else:
            ult = g[~g.situacao.str.contains("resumo não lido")].o.max()
        percorridos.append(g[g.o <= ult])
    perc = pd.concat(percorridos)
    acc = pd.to_numeric(f.acuracia_principal, errors="coerce").dropna()
    n = len(f)
    m = {
        "PrimIncl": n,
        "PrimPercorridos": len(perc),
        "PrimNaoObtidos": int(perc.situacao.str.startswith("texto integral não obtido").sum()),
        "PrimExclTexto": int(perc.situacao.str.startswith("excluído no texto").sum()),
        "PrimExclResumo": int(perc.situacao.str.startswith("excluído pelo resumo").sum()),
        "PrimSoURL": int((f.entrada_cat == "somente URL").sum()),
        "PrimConteudo": int((f.entrada_cat == "URL com conteúdo ou dados externos").sum()),
        "PrimMsg": int((f.entrada_cat == "URL e texto de mensagem").sum()),
        "PrimHoldout": int((f.divisao_cat == "divisão aleatória (holdout)").sum()),
        "PrimCV": int((f.divisao_cat == "validação cruzada").sum()),
        "PrimNL": int((f.divisao_cat == "não localizada").sum()),
        "PrimSim": int((f.divisao_cat == "simulação").sum()),
        "PrimDominio": int((f.separa_dominio == "sim").sum()),
        "PrimNovo": int((f.teste_novo_cat == "sim").sum()),
        "PrimNovoParcial": int((f.teste_novo_cat == "parcial").sum()),
        "PrimLat": int((f.latencia_cat == "medida").sum()),
        "PrimCod": int((f.codigo_cat == "sim").sum()),
        "PrimAccN": len(acc),
        "PrimAccMed": num(acc.median()),
        "PrimAccQi": num(acc.quantile(0.25)),
        "PrimAccQs": num(acc.quantile(0.75)),
        "PrimAccAlta": int((acc >= 95).sum()),
    }
    linhas = ["% Gerado por experimento/busca_primarios/sintese_primarios.py"]
    linhas += [f"\\newcommand{{\\{k}}}{{{v}}}" for k, v in m.items()]
    car = [
        ("Entrada: somente URL", m["PrimSoURL"]),
        ("Entrada: URL com conteúdo ou dados externos", m["PrimConteudo"]),
        ("Entrada: URL e texto de mensagem", m["PrimMsg"]),
        ("Divisão aleatória única (\\textit{holdout})", m["PrimHoldout"]),
        ("Validação cruzada", m["PrimCV"]),
        ("Divisão não localizada ou simulação", m["PrimNL"] + m["PrimSim"]),
        ("Separação dos dados por domínio", m["PrimDominio"]),
        ("Teste com dados novos ou de outra fonte", f"{m['PrimNovo']} (+{m['PrimNovoParcial']} parcial)"),
        ("Latência ou custo medido", m["PrimLat"]),
        ("Código disponível", m["PrimCod"]),
    ]
    linhas += ["\\newcommand{\\TabelaPrimCaracteristicas}{%",
               "\\begin{table}[htbp]\\centering\\small",
               f"\\caption{{Características dos {n} estudos primários lidos na íntegra}}\\label{{tab:prim40-caracteristicas}}",
               "\\begin{tabular}{lr}\\toprule Característica & Estudos \\\\\\midrule"]
    linhas += [f"{a} & {b} \\\\" for a, b in car]
    linhas += [f"Acurácia principal: mediana (1º--3º quartil), {m['PrimAccN']} estudos & {m['PrimAccMed']}\\% ({m['PrimAccQi']}--{m['PrimAccQs']}\\%) \\\\",
               "\\bottomrule\\end{tabular}",
               "\\fonte{elaborada pelo autor a partir de \\path{extracao_40.csv}.}",
               "\\end{table}}"]
    novos = f[f.resultado_teste_novo != ""]
    linhas += ["\\newcommand{\\TabelaPrimNovos}{%",
               "\\begin{table}[htbp]\\centering\\small",
               "\\caption{Estudos primários com avaliações em dados adicionais ou conjuntos distintos}\\label{tab:prim40-novos}",
               "\\begin{tabular}{>{\\raggedright\\arraybackslash}p{3.6cm}>{\\raggedright\\arraybackslash}p{10.4cm}}\\toprule Estudo & Resultado relatado \\\\\\midrule"]
    for _, r in novos.iterrows():
        linhas.append(f"{citacao(r)} & {tex(r.resultado_teste_novo)} \\\\")
    linhas += ["\\bottomrule\\end{tabular}",
               "\\fonte{resultados publicados nos estudos citados.}",
               "\\end{table}}"]
    (AQUI / "sintese.tex").write_text("\n".join(linhas) + "\n", encoding="utf-8")

    ap = ["% Gerado por experimento/busca_primarios/sintese_primarios.py",
          "{\\scriptsize\\setlength{\\tabcolsep}{3pt}",
          "\\begin{longtable}{" + "".join(f">{{\\raggedright\\arraybackslash}}p{{{w}cm}}" for w in ("0.9", "2.3", "1.6", "2.6", "2.5", "2.0", "2.6")) + "}",
          f"\\caption{{Fichas resumidas dos {n} estudos primários das bases especializadas}}\\label{{tab:prim40-fichas}}\\\\",
          "\\toprule Cód. & Estudo & Família & Entrada & Algoritmo & Divisão & Resultado principal \\\\\\midrule\\endfirsthead",
          "\\toprule Cód. & Estudo & Família & Entrada & Algoritmo & Divisão & Resultado principal \\\\\\midrule\\endhead",
          "\\bottomrule\\endfoot"]
    ordem = {k: i for i, k in enumerate(FAM)}
    f["_o"] = f.familia_tecnica.map(ordem)
    for _, r in f.sort_values(["_o", "id"]).iterrows():
        ap.append(" & ".join([r.id, citacao(r),
                              FAM.get(r.familia_tecnica, r.familia_tecnica).replace("/", "/\\allowbreak "), tex(r.entrada), tex(r.algoritmo),
                              tex(r.divisao), tex(r.resultado)]) + " \\\\")
    ap += ["\\end{longtable}}", "\\fonte{elaborada pelo autor a partir de \\path{experimento/busca_primarios/extracao_40.csv}.}"]
    (AQUI / "apendice_tabela.tex").write_text("\n".join(ap) + "\n", encoding="utf-8")
    (RAIZ / "referencias_primarios.bib").write_text(bib(f), encoding="utf-8")
    for k, v in m.items():
        print(k, v)


if __name__ == "__main__":
    main()

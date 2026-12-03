"""Busca complementar no Crossref (pedido da banca, 03/12/2026).

Lê os retornos transcritos da API (resultados/banca/crossref/retornos_brutos.txt), aplica
a mesma regra do OpenAlex (todas as palavras da expressão no título), deduplica, compara
com os registros do OpenAlex e faz a triagem por título com regras fixas.
"""
from pathlib import Path
import re, json
import pandas as pd

P = Path(__file__).resolve().parent
D = P / "resultados/banca/crossref"
TERMOS = {"B1": ["phish", "detect", "review"], "B2": ["phish", "detect", "survey"], "B3": ["phish", "detect", "systematic", "review"],
          "B4": ["phish", "detect", "taxonom"], "B5": ["phish", "techni", "review"]}
# Triagem por título: fora do escopo técnico de detecção (mesmos motivos da revisão original).
FORA = [r"human factors", r"susceptib", r"personality", r"behavio", r"awareness", r"lansia", r"transaksi", r"mitigation", r"countermeasure",
        r"conceal"]


def norm(t):
    return re.sub(r"[^a-z0-9]", "", t.lower())


def main():
    linhas, q = [], None
    for l in (D / "retornos_brutos.txt").read_text(encoding="utf-8").splitlines():
        if l.startswith("## "):
            q = l.split()[1][:2]
        elif "|" in l and not l.startswith("#"):
            doi, tit, ano = [x.strip() for x in l.split("|")]
            linhas.append(dict(consulta=q, doi=doi.lower(), titulo=tit, ano=int(ano)))
    r = pd.DataFrame(linhas)
    r["casa"] = [all(t in x.lower() for t in TERMOS[c]) for c, x in zip(r.consulta, r.titulo)]
    ocorr = r[r.casa]
    por_consulta = ocorr.groupby("consulta").size().to_dict()
    u = ocorr.groupby("doi").agg(titulo=("titulo", "first"), ano=("ano", "first"), consultas=("consulta", lambda s: "+".join(sorted(set(s))))).reset_index()
    # Duplicata de versão: mesmo título normalizado com DOI diferente.
    u["tnorm"] = u.titulo.map(norm)
    dup_versao = int(u.tnorm.duplicated().sum())
    u = u.drop_duplicates("tnorm")
    oa = pd.read_csv(P / "resultados/triagem_openalex.csv")
    oa_doi = set(oa.doi.dropna().str.lower().str.replace("https://doi.org/", "", regex=False))
    oa_tit = set(oa.titulo.dropna().map(norm))
    u["no_openalex"] = u.doi.isin(oa_doi) | u.tnorm.isin(oa_tit)
    novos = u[~u.no_openalex].copy()
    novos["triagem"] = ["excluido: fora do escopo técnico" if any(re.search(p, t.lower()) for p in FORA) else "potencialmente elegível" for t in novos.titulo]
    u.drop(columns="tnorm").to_csv(D / "registros_unicos.csv", index=False)
    novos.drop(columns="tnorm").to_csv(D / "novos_triagem.csv", index=False)
    res = dict(data="2026-12-03", fonte="Crossref REST API", ocorrencias_por_consulta=por_consulta, ocorrencias=int(len(ocorr)),
               duplicatas_doi=int(len(ocorr) - ocorr.doi.nunique()), duplicatas_versao=dup_versao, unicos=int(len(u)),
               ja_no_openalex=int(u.no_openalex.sum()), novos=int(len(novos)),
               novos_excluidos=int((novos.triagem != "potencialmente elegível").sum()), novos_potencialmente_elegiveis=int((novos.triagem == "potencialmente elegível").sum()))
    (D / "resumo.json").write_text(json.dumps(res, ensure_ascii=False, indent=2))
    print(json.dumps(res, ensure_ascii=False, indent=2))
    pd.set_option("display.width", 220, "display.max_colwidth", 120)
    print(novos[["ano", "titulo", "triagem"]].to_string())
    print(u[u.no_openalex][["titulo"]].to_string())


if __name__ == "__main__":
    main()

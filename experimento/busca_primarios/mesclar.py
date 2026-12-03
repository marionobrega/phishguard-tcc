"""Junta as exportações das bases, remove duplicatas e gera a planilha de triagem.

Coloque em ``exportacoes/`` os arquivos exportados (nomes livres):
* Scopus: CSV com todos os campos (``scopus*.csv``);
* IEEE Xplore: CSV (``ieee*.csv``);
* ACM Digital Library: BibTeX (``acm*.bib``) ou, na edição gratuita (sem exportação),
  a página de resultados salva pelo navegador (``acm*.html``);
* OpenAlex: ``openalex_bruto.json`` gerado por ``buscar_openalex.py``.

Saídas: ``triagem.csv`` (um registro por estudo, com as bases de origem e colunas
vazias para as decisões) e ``registro_busca.json`` (contagens para o fluxo PRISMA).
Duplicatas são removidas por DOI e, sem DOI, por título normalizado.
"""

from __future__ import annotations

import json
import re
import unicodedata
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

AQUI = Path(__file__).resolve().parent
EXPORTACOES = AQUI / "exportacoes"
COLUNAS_DECISAO = [
    "decisao_titulo_resumo",
    "motivo_titulo_resumo",
    "decisao_texto_integral",
    "motivo_texto_integral",
    "familia_tecnica",
    "responsavel",
    "data_decisao",
]


def normalizar_doi(doi: str) -> str:
    doi = str(doi or "").strip().lower()
    return re.sub(r"^(https?://)?(dx\.)?doi\.org/", "", doi)


def normalizar_titulo(titulo: str) -> str:
    texto = (
        unicodedata.normalize("NFKD", str(titulo or ""))
        .encode("ascii", "ignore")
        .decode()
    )
    return re.sub(r"[^a-z0-9]+", " ", texto.lower()).strip()


def ler_scopus(arquivo: Path) -> pd.DataFrame:
    d = pd.read_csv(arquivo, dtype=str).fillna("")
    return pd.DataFrame(
        {
            "titulo": d.get("Title", ""),
            "autores": d.get("Authors", ""),
            "ano": d.get("Year", ""),
            "doi": d.get("DOI", ""),
            "veiculo": d.get("Source title", ""),
            "tipo": d.get("Document Type", ""),
            "resumo": d.get("Abstract", ""),
            "base": "Scopus",
        }
    )


def ler_ieee(arquivo: Path) -> pd.DataFrame:
    d = pd.read_csv(arquivo, dtype=str).fillna("")
    return pd.DataFrame(
        {
            "titulo": d.get("Document Title", ""),
            "autores": d.get("Authors", ""),
            "ano": d.get("Publication Year", ""),
            "doi": d.get("DOI", ""),
            "veiculo": d.get("Publication Title", ""),
            "tipo": d.get("Document Identifier", ""),
            "resumo": d.get("Abstract", ""),
            "base": "IEEE Xplore",
        }
    )


def campo_bib(entrada: str, nome: str) -> str:
    m = re.search(rf"\b{nome}\s*=\s*[{{\"](.*?)[}}\"]\s*,?\s*\n", entrada, re.S | re.I)
    return re.sub(r"[{}]", "", m.group(1)).strip() if m else ""


def ler_acm(arquivo: Path) -> pd.DataFrame:
    texto = arquivo.read_text(encoding="utf-8", errors="replace")
    linhas = []
    for entrada in re.split(r"\n(?=@)", "\n" + texto):
        if not entrada.strip().startswith("@"):
            continue
        linhas.append(
            {
                "titulo": campo_bib(entrada, "title"),
                "autores": campo_bib(entrada, "author"),
                "ano": campo_bib(entrada, "year"),
                "doi": campo_bib(entrada, "doi"),
                "veiculo": campo_bib(entrada, "booktitle")
                or campo_bib(entrada, "journal"),
                "tipo": re.match(r"@(\w+)", entrada.strip()).group(1),
                "resumo": campo_bib(entrada, "abstract"),
                "base": "ACM Digital Library",
            }
        )
    return pd.DataFrame(linhas)


def ler_acm_html(arquivo: Path) -> pd.DataFrame:
    """Página de resultados do ACM DL salva pelo navegador (Ctrl+S).

    Usada porque a exportação de citações e o filtro de data são recursos pagos
    na edição gratuita do ACM DL (out./2026); o período é aplicado na triagem.
    """
    from bs4 import BeautifulSoup

    sopa = BeautifulSoup(
        arquivo.read_text(encoding="utf-8", errors="replace"), "html.parser"
    )
    texto = lambda el: " ".join(el.get_text(" ", strip=True).split()) if el else ""
    linhas = []
    for item in sopa.select("div.issue-item"):
        doi = item.select_one("a.issue-item__doi")
        data = texto(item.select_one("div.bookPubDate"))
        ano = re.search(r"(19|20)\d{2}", data)
        linhas.append(
            {
                "titulo": texto(item.select_one(".issue-item__title")),
                "autores": "; ".join(
                    texto(a) for a in item.select("span.hlFld-ContribAuthor")
                ),
                "ano": ano.group(0) if ano else "",
                "doi": doi.get("href", "") if doi else "",
                "veiculo": texto(item.select_one("span.epub-section__title")),
                "tipo": texto(item.select_one("div.issue-heading")),
                "resumo": texto(item.select_one("div.issue-item__abstract")),
                "base": "ACM Digital Library",
            }
        )
    return pd.DataFrame(linhas)


def resumo_invertido(indice: dict | None) -> str:
    if not indice:
        return ""
    palavras = sorted((p, t) for t, posicoes in indice.items() for p in posicoes)
    return " ".join(t for _, t in palavras)


def ler_openalex(arquivo: Path) -> pd.DataFrame:
    dados = json.loads(arquivo.read_text(encoding="utf-8"))
    linhas = []
    for r in dados["resultados"]:
        fonte = ((r.get("primary_location") or {}).get("source") or {}).get(
            "display_name", ""
        )
        linhas.append(
            {
                "titulo": r.get("title") or "",
                "autores": "; ".join(
                    a["author"]["display_name"] for a in r.get("authorships", [])
                ),
                "ano": str(r.get("publication_year") or ""),
                "doi": r.get("doi") or "",
                "veiculo": fonte or "",
                "tipo": r.get("type") or "",
                "resumo": resumo_invertido(r.get("abstract_inverted_index")),
                "base": "OpenAlex",
            }
        )
    return pd.DataFrame(linhas)


def main() -> None:
    leitores = [
        ("scopus*.csv", ler_scopus),
        ("ieee*.csv", ler_ieee),
        ("acm*.bib", ler_acm),
        ("acm*.html", ler_acm_html),
        ("openalex_bruto.json", ler_openalex),
    ]
    quadros, por_arquivo = [], {}
    for padrao, leitor in leitores:
        for arquivo in sorted(EXPORTACOES.glob(padrao)):
            d = leitor(arquivo)
            por_arquivo[arquivo.name] = len(d)
            quadros.append(d)
    if not quadros:
        raise SystemExit("Nenhuma exportação encontrada em exportacoes/.")
    todos = pd.concat(quadros, ignore_index=True).fillna("")
    todos["doi_norm"] = todos.doi.map(normalizar_doi)
    todos["titulo_norm"] = todos.titulo.map(normalizar_titulo)
    todos["chave"] = todos.doi_norm.where(
        todos.doi_norm != "", "titulo:" + todos.titulo_norm
    )
    # Une registros sem DOI a registros com DOI quando o título normalizado coincide.
    por_titulo = (
        todos[todos.doi_norm != ""]
        .drop_duplicates("titulo_norm")
        .set_index("titulo_norm")
        .chave
    )
    sem_doi = todos.doi_norm == ""
    todos.loc[sem_doi, "chave"] = (
        todos.loc[sem_doi, "titulo_norm"]
        .map(por_titulo)
        .fillna(todos.loc[sem_doi, "chave"])
    )

    bases = todos.groupby("chave").base.agg(lambda s: "; ".join(sorted(set(s))))
    unicos = (
        todos.assign(tem_resumo=todos.resumo.str.len() > 0)
        .sort_values(["tem_resumo"], ascending=False)
        .drop_duplicates("chave")
        .assign(bases=lambda d: d.chave.map(bases))
        .sort_values(["ano", "titulo"])
        .reset_index(drop=True)
    )
    unicos.insert(0, "id", [f"S{i:04d}" for i in range(1, len(unicos) + 1)])
    for coluna in COLUNAS_DECISAO:
        unicos[coluna] = ""
    colunas = [
        "id",
        "titulo",
        "autores",
        "ano",
        "doi",
        "veiculo",
        "tipo",
        "bases",
        "resumo",
    ] + COLUNAS_DECISAO
    unicos[colunas].to_csv(AQUI / "triagem.csv", index=False)
    registro = {
        "gerado_utc": datetime.now(timezone.utc).isoformat(),
        "registros_por_arquivo": por_arquivo,
        "registros_por_base": todos.base.value_counts().to_dict(),
        "total_identificado": int(len(todos)),
        "duplicatas_removidas": int(len(todos) - len(unicos)),
        "registros_unicos": int(len(unicos)),
    }
    (AQUI / "registro_busca.json").write_text(
        json.dumps(registro, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps(registro, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

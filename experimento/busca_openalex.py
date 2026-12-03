#!/usr/bin/env python3
"""Busca bibliografica reprodutivel para a revisao sistematica.

Executa cinco consultas de titulo no OpenAlex, preserva o retorno bruto,
remove duplicatas por DOI (ou OpenAlex ID) e aplica criterios declarativos de
triagem. A selecao automatica nao substitui a leitura humana; ela registra a
etapa de identificacao e prepara a planilha de elegibilidade.
"""

from __future__ import annotations

import csv
import json
import time
import urllib.parse
import urllib.request
from pathlib import Path

DATA_BUSCA = "2026-09-15"
INICIO = "2020-01-01"
FIM = "2026-09-15"
CONSULTAS = [
    "phishing detection review",
    "phishing detection survey",
    "phishing detection systematic review",
    "phishing detection taxonomy",
    "phishing techniques review",
]

BASE = Path(__file__).resolve().parent
SAIDA = BASE / "resultados"
SAIDA.mkdir(parents=True, exist_ok=True)


def abstract_from_inverted(index: dict | None) -> str:
    if not index:
        return ""
    words: list[tuple[int, str]] = []
    for token, positions in index.items():
        words.extend((position, token) for position in positions)
    return " ".join(token for _, token in sorted(words))


def request_json(url: str, attempts: int = 4) -> dict:
    for attempt in range(attempts):
        try:
            request = urllib.request.Request(
                url,
                headers={
                    "User-Agent": "TCC-IDP-phishing/1.0 (mailto:research@example.com)"
                },
            )
            with urllib.request.urlopen(request, timeout=55) as response:
                return json.load(response)
        except Exception:
            if attempt == attempts - 1:
                raise
            time.sleep(2**attempt)
    raise RuntimeError("unreachable")


def fetch_query(query: str) -> dict:
    filters = ",".join(
        [
            f"from_publication_date:{INICIO}",
            f"to_publication_date:{FIM}",
            "type:article",
            f"title.search:{query}",
        ]
    )
    url = "https://api.openalex.org/works?" + urllib.parse.urlencode(
        {
            "filter": filters,
            "per-page": 200,
            "select": (
                "id,doi,display_name,publication_year,publication_date,language,"
                "type,authorships,primary_location,open_access,abstract_inverted_index,"
                "cited_by_count,is_retracted"
            ),
        }
    )
    payload = request_json(url)
    payload["query"] = query
    payload["url"] = url
    return payload


def normalized_key(work: dict) -> str:
    doi = (work.get("doi") or "").lower().strip()
    return doi or work["id"].lower().strip()


def authors(work: dict) -> str:
    names = []
    for authorship in work.get("authorships") or []:
        name = (authorship.get("author") or {}).get("display_name")
        if name:
            names.append(name)
    return "; ".join(names)


def journal(work: dict) -> str:
    source = (work.get("primary_location") or {}).get("source") or {}
    return source.get("display_name") or ""


def screen(work: dict) -> tuple[str, str]:
    title = (work.get("display_name") or "").lower()
    abstract = abstract_from_inverted(work.get("abstract_inverted_index"))
    combined = f"{title} {abstract.lower()}"

    if work.get("is_retracted"):
        return "excluir", "registro retratado"
    if work.get("language") not in (None, "en", "pt"):
        return "excluir", "idioma fora dos criterios"
    if "phish" not in combined:
        return "excluir", "phishing nao e o foco"
    if not any(
        term in combined for term in ("detect", "identif", "classif", "anti-phishing")
    ):
        return "excluir", "nao trata de deteccao tecnica"
    if not any(
        term in title for term in ("review", "survey", "taxonomy", "systematic")
    ):
        return "excluir", "estudo primario ou titulo sem indicacao de revisao"
    if not abstract:
        return "avaliar_texto_completo", "resumo indisponivel no indice"
    return "incluir_triagem", "atende aos criterios de titulo e resumo"


def main() -> None:
    raw = [fetch_query(query) for query in CONSULTAS]
    (SAIDA / "openalex_bruto.json").write_text(
        json.dumps(
            {
                "data_busca": DATA_BUSCA,
                "periodo": [INICIO, FIM],
                "consultas": raw,
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )

    identified = []
    for payload in raw:
        for work in payload["results"]:
            item = dict(work)
            item["consulta_origem"] = payload["query"]
            identified.append(item)

    deduplicated: dict[str, dict] = {}
    query_sets: dict[str, set[str]] = {}
    for work in identified:
        key = normalized_key(work)
        query_sets.setdefault(key, set()).add(work["consulta_origem"])
        deduplicated.setdefault(key, work)

    rows = []
    for key, work in deduplicated.items():
        decision, reason = screen(work)
        rows.append(
            {
                "chave": key,
                "openalex_id": work["id"],
                "doi": work.get("doi") or "",
                "ano": work.get("publication_year") or "",
                "titulo": work.get("display_name") or "",
                "autores": authors(work),
                "periodico": journal(work),
                "idioma": work.get("language") or "",
                "citacoes_openalex": work.get("cited_by_count") or 0,
                "open_access": (work.get("open_access") or {}).get("is_oa", False),
                "oa_url": (work.get("open_access") or {}).get("oa_url") or "",
                "consultas": " | ".join(sorted(query_sets[key])),
                "resumo": abstract_from_inverted(work.get("abstract_inverted_index")),
                "decisao_triagem": decision,
                "motivo": reason,
            }
        )

    rows.sort(
        key=lambda x: (x["decisao_triagem"], -int(x["citacoes_openalex"]), x["titulo"])
    )
    with (SAIDA / "triagem_openalex.csv").open(
        "w", encoding="utf-8", newline=""
    ) as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)

    summary = {
        "data_busca": DATA_BUSCA,
        "consultas": {payload["query"]: payload["meta"]["count"] for payload in raw},
        "registros_recuperados": len(identified),
        "duplicatas_removidas": len(identified) - len(deduplicated),
        "registros_unicos": len(deduplicated),
        "decisoes": {},
    }
    for row in rows:
        decision = row["decisao_triagem"]
        summary["decisoes"][decision] = summary["decisoes"].get(decision, 0) + 1
    (SAIDA / "resumo_busca.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

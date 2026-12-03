#!/usr/bin/env python3
"""Verifica se cada PDF recuperado corresponde ao registro bibliográfico.

O resultado é uma triagem heurística. Ele compara título, DOI e sobrenomes dos
autores com as primeiras páginas do PDF. Suspeitas exigem leitura manual.
Nenhuma decisão de elegibilidade é alterada automaticamente.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import re
import shutil
import unicodedata
from pathlib import Path

STOP = {
    "a",
    "an",
    "and",
    "of",
    "on",
    "the",
    "for",
    "to",
    "in",
    "using",
    "based",
    "review",
    "survey",
    "comprehensive",
    "detection",
    "phishing",
    "techniques",
}
CORRECOES_CONFIRMADAS = {
    "R001": "624ce6992ec40aced1698641ab238da2391ff1da3b82ad5c0b993e1f642a0788",
}


def normalized(value: str) -> str:
    value = unicodedata.normalize("NFKD", value).encode("ascii", "ignore").decode()
    return " ".join(re.findall(r"[a-z0-9]+", value.lower()))


def title_tokens(value: str) -> set[str]:
    return {
        token
        for token in normalized(value).split()
        if len(token) >= 3 and token not in STOP
    }


def doi_token(value: str) -> str:
    return normalized(value.removeprefix("https://doi.org/"))


def author_surnames(value: str) -> list[str]:
    names = []
    for author in value.split(";"):
        parts = normalized(author).split()
        if parts:
            names.append(parts[-1])
    return [name for name in names if len(name) >= 3]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifesto", required=True, type=Path)
    parser.add_argument("--cache", required=True, type=Path)
    parser.add_argument("--relatorio", required=True, type=Path)
    parser.add_argument("--metadados", type=Path)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    base = args.manifesto.parent.parent
    metadata_path = args.metadados or base / "resultados" / "triagem_openalex.csv"
    metadata = {
        f"R{i:03d}": row
        for i, row in enumerate(csv.DictReader(metadata_path.open(encoding="utf-8")), 1)
    }
    manifest = json.loads(args.manifesto.read_text(encoding="utf-8"))
    args.cache.mkdir(parents=True, exist_ok=True)
    rows = []

    for item in manifest:
        if item.get("status") != "texto_recuperado":
            continue
        rid = item["id"]
        meta = dict(metadata[rid])
        meta["titulo"] = item.get("titulo") or meta["titulo"]
        meta["doi"] = item.get("doi") or meta["doi"]
        source_pdf = base / item["arquivo_pdf"]
        source_txt = base / item["arquivo_texto"]
        cached_pdf = args.cache / f"{rid}.pdf"
        if source_pdf.exists():
            shutil.copy2(source_pdf, cached_pdf)
        text = (
            source_txt.read_text(encoding="utf-8", errors="ignore")
            if source_txt.exists()
            else ""
        )
        first_pages = "\n".join(text.split("\f")[:4])
        norm = normalized(first_pages)
        expected_tokens = title_tokens(meta["titulo"])
        found = {token for token in expected_tokens if token in norm}
        coverage = len(found) / len(expected_tokens) if expected_tokens else 0.0
        surnames = author_surnames(meta["autores"])
        matched_authors = [
            name for name in surnames if re.search(rf"\b{re.escape(name)}\b", norm)
        ]
        doi = doi_token(meta["doi"])
        doi_found = bool(doi and doi in norm)
        exact_title = normalized(meta["titulo"]) in norm

        if not text:
            status = "texto_ausente"
        elif (
            exact_title
            or coverage >= 0.80
            or (coverage >= 0.60 and (doi_found or matched_authors))
        ):
            status = "compativel"
        elif coverage < 0.60 and not doi_found and not matched_authors:
            status = "suspeita_forte"
        else:
            status = "suspeita_moderada"

        current_hash = (
            hashlib.sha256(source_pdf.read_bytes()).hexdigest()
            if source_pdf.exists()
            else ""
        )
        corrected = CORRECOES_CONFIRMADAS.get(rid) == current_hash
        rows.append(
            {
                "id": rid,
                "titulo_esperado": meta["titulo"],
                "doi_esperado": meta["doi"],
                "arquivo_cache": (
                    str(source_pdf.relative_to(base)) if source_pdf.exists() else ""
                ),
                "cobertura_titulo": f"{coverage:.3f}",
                "titulo_exato": str(exact_title).lower(),
                "doi_localizado": str(doi_found).lower(),
                "autores_localizados": "; ".join(matched_authors),
                "classificacao_heuristica": status,
                "decisao_manual": "nao_realizada_nesta_execucao",
                "observacao_manual": (
                    "Hash corresponde à correção histórica registrada; não equivale a nova conferência manual."
                    if corrected
                    else "Compatibilidade automática não comprova elegibilidade nem validação da extração."
                ),
            }
        )

    with args.relatorio.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    counts = {}
    for row in rows:
        key = row["classificacao_heuristica"]
        counts[key] = counts.get(key, 0) + 1
    print(
        json.dumps(
            {"entradas": len(rows), "classificacoes": counts},
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()

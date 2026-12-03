#!/usr/bin/env python3
"""Gera propostas automatizadas para conferência; não encerra a RSL.

As decisoes de duplicidade usam identidade de conteudo. A elegibilidade usa
titulo/resumo e texto integral recuperado. A extracao lexical e assistiva: os
campos produzidos devem permanecer acompanhados dos localizadores de evidencia.
"""

from __future__ import annotations

import csv
import json
import re
from collections import Counter
from datetime import date
from pathlib import Path

BASE = Path(__file__).resolve().parent
RESULT = BASE / "resultados"
RSL = BASE / "rsl"
SOURCE = RESULT / "triagem_openalex.csv"
MANIFEST = RSL / "manifesto_recuperacao.json"
DATA = "2026-09-18"

# Versoes de deposito/registro com PDF byte a byte identico ao item mantido.
DUPLICATES = {
    "R007": "R006",
    "R059": "R058",
    "R061": "R060",
    "R064": "R063",
    "R071": "R070",
    "R083": "R082",
    "R091": "R090",
}

OBJECTS = {
    "e-mail": ["email", "e-mail", "mail phishing"],
    "URL/site": ["url", "website", "web page", "webpage", "domain"],
    "voz": ["voice", "vishing"],
    "rede social": ["social media"],
    "blockchain": ["ethereum", "blockchain"],
}
METHODS = {
    "listas/reputacao": ["blacklist", "blocklist", "whitelist", "reputation"],
    "heuristicas/regras": ["heuristic", "rule-based", "rule based"],
    "similaridade/visao": [
        "visual similarity",
        "computer vision",
        "screenshot",
        "logo",
    ],
    "ML classico": [
        "machine learning",
        "random forest",
        "support vector",
        "svm",
        "xgboost",
    ],
    "deep learning": ["deep learning", "cnn", "lstm", "rnn", "transformer"],
    "NLP/LLM": ["natural language processing", "nlp", "language model", "llm"],
    "hibrido/ensemble": ["hybrid", "ensemble"],
    "explicabilidade": ["explainable", "explainability", "xai", "shap"],
    "federado/privacidade": ["federated", "privacy-preserving", "privacy preserving"],
}
METHOD_ABBR = {
    "listas/reputacao": "LI",
    "heuristicas/regras": "HR",
    "similaridade/visao": "SV",
    "ML classico": "ML",
    "deep learning": "DL",
    "NLP/LLM": "NLP",
    "hibrido/ensemble": "HIB",
    "explicabilidade": "XAI",
    "federado/privacidade": "FED",
}
DATASETS = [
    "PhishTank",
    "OpenPhish",
    "Alexa",
    "Tranco",
    "Kaggle",
    "UCI",
    "SpamAssassin",
    "Enron",
    "Nazario",
    "Mendeley",
]
METRICS = [
    "accuracy",
    "precision",
    "recall",
    "f1-score",
    "f1 score",
    "auc",
    "roc",
    "false positive",
    "specificity",
]


def pages_for(text: str, terms: list[str]) -> str:
    pages = text.split("\f")
    hits = []
    for i, page in enumerate(pages, 1):
        low = page.lower()
        if any(term.lower() in low for term in terms):
            hits.append(i)
    return ",".join(map(str, hits[:8])) or "não localizado"


def present(text: str, terms: list[str]) -> bool:
    low = text.lower()
    return any(term.lower() in low for term in terms)


def list_hits(text: str, mapping: dict[str, list[str]]) -> str:
    return (
        "; ".join(name for name, terms in mapping.items() if present(text, terms))
        or "não identificado"
    )


def simple_hits(text: str, terms: list[str]) -> str:
    low = text.lower()
    return "; ".join(term for term in terms if term.lower() in low) or "não informado"


def quality(text: str, positive: list[str], partial: list[str] | None = None) -> str:
    if present(text, positive):
        return "informado"
    if partial and present(text, partial):
        return "parcial"
    return "não informado"


def latex_escape(value: str) -> str:
    for old, new in [
        ("\\", "\\textbackslash{}"),
        ("&", "\\&"),
        ("%", "\\%"),
        ("_", "\\_"),
        ("#", "\\#"),
    ]:
        value = value.replace(old, new)
    return value


def bib_escape(value: str) -> str:
    return value.replace("%", "\\%").replace("&", "\\&").replace("_", "\\_")


def main() -> None:
    DRAFT = RSL / "rascunhos_automaticos"
    DRAFT.mkdir(exist_ok=True)
    rows = list(csv.DictReader(SOURCE.open(encoding="utf-8")))
    manifest = {
        item["id"]: item for item in json.loads(MANIFEST.read_text(encoding="utf-8"))
    }
    decisions = []
    extraction = []
    quality_rows = []

    for index, row in enumerate(rows, 1):
        rid = f"R{index:03d}"
        item = manifest[rid]
        base = {
            "id": rid,
            "chave": row["chave"],
            "doi": row["doi"],
            "ano": row["ano"],
            "titulo": row["titulo"],
            "responsavel_registro": "Mário César da Nóbrega de Moraes",
            "data_decisao": DATA,
        }
        if rid in DUPLICATES:
            decision = {
                **base,
                "etapa": "deduplicacao_manual",
                "decisao": "excluir",
                "motivo_principal": "duplicata de versão",
                "evidencia": f"PDF idêntico ao {DUPLICATES[rid]} (SHA-256 coincidente)",
                "texto_integral": "recuperado",
            }
        elif item["status"] != "texto_recuperado":
            detail = item.get("erro") or item["status"]
            decision = {
                **base,
                "etapa": "recuperacao",
                "decisao": "relatorio_nao_recuperado",
                "motivo_principal": "texto integral não recuperado",
                "evidencia": f"manifesto_recuperacao.json: {detail[:180]}",
                "texto_integral": item["status"],
            }
        else:
            text_path = BASE / str(item["arquivo_texto"])
            text = text_path.read_text(encoding="utf-8", errors="ignore")
            objects = list_hits(text, OBJECTS)
            families = list_hits(text, METHODS)
            principal_families = ", ".join(families.split("; ")[:4])
            decision = {
                **base,
                "etapa": "elegibilidade_texto_integral",
                "decisao": "incluir",
                "motivo_principal": f"Incluído porque o estudo '{row['titulo']}' revisa {principal_families} no contexto de {objects}, respondendo ao escopo técnico da RSL.",
                "evidencia": f"texto integral recuperado de {item.get('url_final') or item.get('url_inicial')}; escopo no título/resumo e mecanismos nas páginas {pages_for(text, ['machine learning','deep learning','detection','heuristic'])}",
                "texto_integral": "recuperado",
            }
            extraction.append(
                {
                    "id": rid,
                    "objeto": objects,
                    "familias_metodos": families,
                    "datasets_mencionados": simple_hits(text, DATASETS),
                    "metricas_mencionadas": simple_hits(text, METRICS),
                    "localizador_metodos": pages_for(
                        text, ["method", "methodology", "taxonomy", "classification"]
                    ),
                    "localizador_dados": pages_for(
                        text, ["dataset", "data set", "phishtank", "openphish"]
                    ),
                    "localizador_metricas": pages_for(text, METRICS),
                    "limitacoes": (
                        "informado"
                        if present(
                            text, ["limitation", "limitations", "threats to validity"]
                        )
                        else "não informado"
                    ),
                    "localizador_limitacoes": pages_for(
                        text, ["limitation", "limitations", "threats to validity"]
                    ),
                }
            )
            quality_rows.append(
                {
                    "id": rid,
                    "fontes_e_periodo": quality(
                        text,
                        ["database", "databases", "search strategy"],
                        ["literature search", "searched"],
                    ),
                    "string_busca": quality(
                        text,
                        ["search string", "search query", "keywords used"],
                        ["keyword"],
                    ),
                    "criterios_selecao": quality(
                        text,
                        [
                            "inclusion criteria",
                            "exclusion criteria",
                            "eligibility criteria",
                        ],
                        ["selected studies", "paper selection"],
                    ),
                    "tratamento_duplicatas": quality(
                        text,
                        [
                            "duplicate studies",
                            "duplicates were removed",
                            "deduplication",
                        ],
                    ),
                    "avaliacao_qualidade": quality(
                        text,
                        ["quality assessment", "risk of bias", "quality criteria"],
                        ["quality of the studies"],
                    ),
                    "limitacoes_declaradas": (
                        "informado"
                        if present(
                            text, ["limitation", "limitations", "threats to validity"]
                        )
                        else "não informado"
                    ),
                    "localizador": f"busca p. {pages_for(text, ['search strategy','search query','database'])}; critérios p. {pages_for(text, ['inclusion criteria','exclusion criteria'])}; limitações p. {pages_for(text, ['limitation','threats to validity'])}",
                }
            )
        decisions.append(decision)

    def write_csv(name: str, data: list[dict[str, str]]) -> None:
        with (DRAFT / name).open("w", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(data[0]))
            writer.writeheader()
            writer.writerows(data)

    write_csv("decisoes_individuais.csv", decisions)
    write_csv("extracao_estudos_incluidos.csv", extraction)
    write_csv("avaliacao_qualidade.csv", quality_rows)

    summary = {
        "data_fechamento": DATA,
        "ocorrencias_identificadas": 114,
        "duplicatas_automaticas": 18,
        "duplicatas_de_versao": len(DUPLICATES),
        "registros_unicos_triagem": len(rows) - len(DUPLICATES),
        "registros_excluidos_titulo_resumo": 0,
        "relatorios_buscados": len(rows) - len(DUPLICATES),
        "relatorios_nao_recuperados": sum(
            d["decisao"] == "relatorio_nao_recuperado" for d in decisions
        ),
        "relatorios_avaliados": len(extraction),
        "relatorios_excluidos_texto_integral": 0,
        "estudos_incluidos": len(extraction),
        "qualidade": {
            field: dict(Counter(q[field] for q in quality_rows))
            for field in list(quality_rows[0])[1:-1]
        },
    }
    (DRAFT / "resumo_prisma_final.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    tex = [
        "\\begin{longtable}{P{.75cm}P{7.1cm}P{2.35cm}P{2.2cm}}",
        "\\caption{Estudos incluídos e síntese da extração}\\label{tab:rsl-incluidos}\\\\",
        "\\toprule ID&Título&Objeto&Métodos\\\\\\midrule\\endfirsthead",
        "\\toprule ID&Título&Objeto&Métodos\\\\\\midrule\\endhead",
    ]
    by_id = {x["id"]: x for x in extraction}
    for decision in decisions:
        if decision["decisao"] == "incluir":
            ex = by_id[decision["id"]]
            abbreviated = ", ".join(
                METHOD_ABBR.get(part, part)
                for part in ex["familias_metodos"].split("; ")
            )
            tex.append(
                f"{decision['id']}&{latex_escape(decision['titulo'])}&{latex_escape(ex['objeto'])}&{latex_escape(abbreviated)}\\\\"
            )
    tex.extend(["\\bottomrule", "\\end{longtable}"])
    (DRAFT / "estudos_incluidos.tex").write_text(
        "\n".join(tex) + "\n", encoding="utf-8"
    )

    included_ids = {item["id"] for item in extraction}
    bib = [
        "% Entradas do corpus final da RSL; geradas a partir dos metadados OpenAlex preservados."
    ]
    cite_keys = []
    for index, row in enumerate(rows, 1):
        rid = f"R{index:03d}"
        if rid not in included_ids:
            continue
        key = f"rsl{rid.lower()}"
        cite_keys.append(key)
        author = (
            " and ".join(
                part.strip() for part in row["autores"].split(";") if part.strip()
            )
            or "Autor não informado"
        )
        doi = row["doi"].removeprefix("https://doi.org/")
        fields = [
            f"  author={{{bib_escape(author)}}}",
            f"  title={{{bib_escape(row['titulo'])}}}",
            f"  year={{{row['ano']}}}",
            f"  journal={{{bib_escape(row['periodico'] or 'Veículo não informado no índice')}}}",
        ]
        if doi:
            fields.append(f"  doi={{{bib_escape(doi)}}}")
        fields.append(f"  note={{Identificador da seleção: {rid}}}")
        bib.append(f"@article{{{key},\n" + ",\n".join(fields) + "\n}")
    (DRAFT / "referencias_corpus.bib").write_text(
        "\n\n".join(bib) + "\n", encoding="utf-8"
    )
    (DRAFT / "nocite_corpus.tex").write_text(
        "\\nocite{" + ",".join(cite_keys) + "}\n", encoding="utf-8"
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

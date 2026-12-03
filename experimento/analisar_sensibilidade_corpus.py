#!/usr/bin/env python3
"""Compara o corpus ampliado com um núcleo editorial conservador.

O núcleo não é um ranking de qualidade. Ele contém somente estudos publicados
por IEEE, Springer Nature ou Frontiers, critério simples e verificável usado
para testar se as principais famílias desaparecem quando o recorte é estreito.
"""

from __future__ import annotations

import csv
import json
from collections import Counter
from pathlib import Path

BASE = Path(__file__).resolve().parent
RSL = BASE / "rsl"
CORE_IDS = {"R001", "R014", "R015", "R017", "R018", "R021", "R034"}


def counts(rows: list[dict[str, str]], field: str) -> Counter[str]:
    result: Counter[str] = Counter()
    for row in rows:
        for item in row[field].split("; "):
            if item not in {"não identificado", "não informado"}:
                result[item] += 1
    return result


def main() -> None:
    rows = list(
        csv.DictReader((RSL / "extracao_estudos_incluidos.csv").open(encoding="utf-8"))
    )
    core = [row for row in rows if row["id"] in CORE_IDS]
    method_all = counts(rows, "familias_metodos")
    method_core = counts(core, "familias_metodos")
    object_all = counts(rows, "objeto")
    object_core = counts(core, "objeto")

    output = []
    for category in sorted(set(method_all) | set(method_core)):
        output.append(
            {
                "tipo": "método",
                "categoria": category,
                "corpus_ampliado_n": method_all[category],
                "corpus_ampliado_total": len(rows),
                "nucleo_n": method_core[category],
                "nucleo_total": len(core),
            }
        )
    for category in sorted(set(object_all) | set(object_core)):
        output.append(
            {
                "tipo": "objeto",
                "categoria": category,
                "corpus_ampliado_n": object_all[category],
                "corpus_ampliado_total": len(rows),
                "nucleo_n": object_core[category],
                "nucleo_total": len(core),
            }
        )

    with (RSL / "sensibilidade_corpus.csv").open(
        "w", encoding="utf-8", newline=""
    ) as stream:
        writer = csv.DictWriter(stream, fieldnames=list(output[0]))
        writer.writeheader()
        writer.writerows(output)

    summary = {
        "criterio_nucleo": "publicação por IEEE, Springer Nature ou Frontiers",
        "corpus_ampliado": len(rows),
        "nucleo": len(core),
        "ids_nucleo": sorted(CORE_IDS),
        "metodos_presentes_nos_dois": sorted(set(method_all) & set(method_core)),
        "metodos_ausentes_no_nucleo": sorted(set(method_all) - set(method_core)),
    }
    (RSL / "sensibilidade_corpus.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    tex = [
        "\\begin{table}[H]\\centering",
        "\\caption{Sensibilidade das famílias ao recorte editorial}",
        "\\label{tab:sensibilidade-corpus}",
        "\\begin{tabular}{lrrrr}",
        "\\toprule Família&Ampliado (n=50)&\\%&Núcleo (n=7)&\\%\\\\\\midrule",
    ]
    labels = {
        "listas/reputacao": "Listas/reputação",
        "heuristicas/regras": "Heurísticas/regras",
        "similaridade/visao": "Similaridade/visão",
        "ML classico": "ML clássico",
        "deep learning": "Deep Learning",
        "NLP/LLM": "NLP/LLM",
        "hibrido/ensemble": "Híbrido/ensemble",
        "explicabilidade": "Explicabilidade",
        "federado/privacidade": "Federado/privacidade",
    }
    for key, label in labels.items():
        a, c = method_all[key], method_core[key]
        tex.append(
            f"{label}&{a}&{100*a/len(rows):.1f}\\%&{c}&{100*c/len(core):.1f}\\%\\\\".replace(
                ".", ","
            )
        )
    tex.extend(
        [
            "\\bottomrule",
            "\\end{tabular}",
            "\\fonte{Elaborada pelo autor a partir de \\path{sensibilidade_corpus.csv}.}",
            "\\end{table}",
        ]
    )
    (RSL / "sensibilidade_corpus.tex").write_text(
        "\n".join(tex) + "\n", encoding="utf-8"
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

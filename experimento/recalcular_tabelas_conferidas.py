"""Recalcula inventário e sensibilidade sem refazer a codificação contextual."""

from pathlib import Path
import csv, json, subprocess, sys, collections

p = Path(__file__).resolve().parent
r = p / "rsl"
rows = list(
    csv.DictReader((r / "extracao_estudos_incluidos.csv").open(encoding="utf-8"))
)
assert len(rows) == 50 and len({x["id"] for x in rows}) == 50
assert all(
    x["incluido_sintese"] == "sim" and x["validacao"].startswith("revisado")
    for x in rows
)
m = {x["id"]: x for x in json.loads((r / "manifesto_recuperacao.json").read_text())}
short = {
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


def esc(s):
    return s.replace("&", r"\&").replace("%", r"\%").replace("_", r"\_")


s = (
    r"\begin{longtable}{P{.95cm}P{6.9cm}P{2.35cm}P{2.2cm}}"
    + "\n"
    + r"\caption{Revisões incluídas após conferência contextual}\label{tab:rsl-incluidos}\\"
    + "\n"
    + r"\toprule ID&Título&Objeto&Métodos\\\midrule\endfirsthead"
    + "\n"
    + r"\toprule ID&Título&Objeto&Métodos\\\midrule\endhead"
    + "\n"
)
for x in rows:
    s += (
        f"{x['id']}&{esc(m[x['id']]['titulo'])}&{esc(x['objeto'])}&{', '.join(short[t.strip()] for t in x['familias_metodos'].split(';'))}"
        + r"\\"
        + "\n"
    )
s += (
    r"\bottomrule"
    + "\n"
    + r"\end{longtable}"
    + "\n"
)
(r / "estudos_incluidos.tex").write_text(s, encoding="utf-8")
subprocess.run(
    [sys.executable, str(p / "analisar_sensibilidade_corpus.py")], check=True
)
print(
    "Objetos:",
    dict(collections.Counter(t.strip() for x in rows for t in x["objeto"].split(";"))),
)

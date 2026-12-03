"""Prepara fontes adicionais; não treina nem abre teste final.
A coleta de negativos visita apenas sementes institucionais declaradas e respeita robots.txt.
Nenhuma URL de phishing é visitada. Links coletados são candidatos, não rótulos certificados.
"""

from pathlib import Path
import csv, json, hashlib, urllib.request, urllib.robotparser
from urllib.parse import urljoin, urlsplit
from html.parser import HTMLParser
from zipfile import ZipFile
from datetime import datetime, timezone
import pandas as pd

P = Path(__file__).resolve().parent
D = P / "dados/ampliacao"
D.mkdir(exist_ok=True)
NOW = datetime.now(timezone.utc).isoformat()


class Links(HTMLParser):
    def __init__(self):
        super().__init__()
        self.links = []

    def handle_starttag(self, tag, attrs):
        if tag == "a":
            self.links += [v for k, v in attrs if k == "href" and v]


def save(name, rows):
    if not rows:
        return
    with (D / name).open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=rows[0])
        w.writeheader()
        w.writerows(rows)


positivos = []
with (D / "fonte_PhishTank.bin").open() as f:
    for r in csv.DictReader(f):
        if r["verified"] == "yes" and r["online"] == "yes":
            positivos.append(
                dict(
                    url=r["url"],
                    rotulo=1,
                    fonte="PhishTank",
                    coleta_utc=NOW,
                    primeira_data_fonte=r["submission_time"],
                    status="verificado pela fonte; não acessado",
                )
            )
for u in (D / "fonte_OpenPhish.bin").read_text().splitlines():
    if u.startswith(("http://", "https://")):
        positivos.append(
            dict(
                url=u,
                rotulo=1,
                fonte="OpenPhish",
                coleta_utc=NOW,
                primeira_data_fonte="",
                status="rotulado pela fonte; não acessado",
            )
        )
a = pd.DataFrame(positivos)
a.to_csv(D / "positivos_fontes.csv", index=False)
shared = a.groupby("url").fonte.nunique()
overlap = int((shared > 1).sum())
with ZipFile(P / "dados/tranco.zip") as z:
    with z.open(z.namelist()[0]) as f:
        tr = pd.read_csv(f, header=None, names=["rank", "domain"])
parts = []
for lo, hi in [(1, 1000), (1001, 100000), (100001, 1000000)]:
    b = tr[tr["rank"].between(lo, hi)]
    parts.append(b.sample(min(100, len(b)), random_state=42).assign(faixa=f"{lo}-{hi}"))
b = tr[tr.domain.str.endswith(".br")]
parts.append(b.sample(min(100, len(b)), random_state=42).assign(faixa="brasileiros"))
x = pd.concat(parts).drop_duplicates("domain")
x["status"] = "candidato de popularidade; legitimidade não certificada"
x.to_csv(D / "amostra_tranco.csv", index=False)
seeds = [
    "https://www.gov.br/",
    "https://www.bcb.gov.br/",
    "https://www.ibge.gov.br/",
    "https://www.nic.br/",
]
neg = []
log = []
for u in seeds:
    try:
        req = urllib.request.Request(
            urljoin(u, "robots.txt"), headers={"User-Agent": "TCCResearch/1.0"}
        )
        with urllib.request.urlopen(req, timeout=12) as f:
            robots = f.read().decode("utf-8", "replace")
        rp = urllib.robotparser.RobotFileParser()
        rp.parse(robots.splitlines())
        if not rp.can_fetch("TCCResearch", u):
            log.append(dict(url=u, status="não permitido por robots"))
            continue
        with urllib.request.urlopen(
            urllib.request.Request(u, headers={"User-Agent": "TCCResearch/1.0"}),
            timeout=15,
        ) as f:
            html = f.read(2000000).decode("utf-8", "replace")
        parser = Links()
        parser.feed(html)
        urls = sorted(set(urljoin(u, s).split("#")[0] for s in parser.links))
        urls = [
            s
            for s in urls
            if urlsplit(s).scheme == "https"
            and urlsplit(s).hostname == urlsplit(u).hostname
            and len(urlsplit(s).path) > 1
            and not urlsplit(s).path.endswith((".pdf", ".jpg", ".png"))
        ][:100]
        for s in urls:
            neg.append(
                dict(
                    url=s,
                    fonte=u,
                    coleta_utc=NOW,
                    status="candidato negativo por origem institucional; página interna não visitada",
                    rotulo_confirmado="pendente",
                )
            )
        log.append(dict(url=u, status="links extraídos", n=len(urls)))
    except Exception as e:
        log.append(dict(url=u, status=str(e)))
save("negativos_paginas_internas_candidatos.csv", neg)
(D / "registro_coleta.json").write_text(
    json.dumps(
        dict(
            coleta_utc=NOW,
            positivos_registros=len(a),
            positivos_urls_unicas=a.url.nunique(),
            urls_em_ambas_fontes=overlap,
            tranco_candidatos=len(x),
            negativos_internos_candidatos=len(neg),
            log_negativos=log,
            avaliacao_final_executada=False,
            nota="Nova coleta reservada à preparação; não alonga retrospectivamente a janela para oito semanas.",
        ),
        ensure_ascii=False,
        indent=2,
    )
)
print((D / "registro_coleta.json").read_text())

"""Coleta diária do teste intocado. Não carrega modelo nem calcula métrica.

Rodar UMA vez por dia, entre as datas de ``protocolo.json``, no computador do
autor (precisa de acesso à internet). Cada execução:

* baixa os feeds do OpenPhish e do PhishTank (só as listas de URLs; nenhuma URL
  de phishing é visitada) e guarda as URLs ainda não vistas no desenvolvimento;
* visita alguns domínios legítimos reservados (``sementes_futuras.csv``, que não
  participaram do desenvolvimento) e guarda a página inicial E até duas páginas
  internas de cada um, para que URLs com e sem caminho existam nas duas classes.

As regras de validação das páginas legítimas são as do conjunto ampliado
(``validar_ampliacao.py``): robots.txt, HTTP 200, HTML, título, texto mínimo,
sem redirecionamento externo e domínio ausente dos feeds.
"""

from __future__ import annotations

import csv
import hashlib
import io
import json
import re
import sys
import time
import urllib.request
from datetime import date, datetime, timezone
from pathlib import Path
from urllib.parse import urldefrag, urljoin, urlsplit, urlunsplit
from urllib.robotparser import RobotFileParser

import pandas as pd
from bs4 import BeautifulSoup

AQUI = Path(__file__).resolve().parent
EXPERIMENTO = AQUI.parent
sys.path.insert(0, str(EXPERIMENTO))
from validar_ampliacao import BAD, domain, fetch  # noqa: E402

PROTOCOLO = json.loads((AQUI / "protocolo.json").read_text(encoding="utf-8"))
RESERVA = EXPERIMENTO / "resultados/ampliado"
DADOS = AQUI / "coletas"
FEEDS = {
    "OpenPhish": "https://openphish.com/feed.txt",
    "PhishTank": "https://data.phishtank.com/data/online-valid.csv",
}
TITULO_INVALIDO = re.compile(
    r"just a moment|access denied|captcha|domain for sale|buy this domain|page not found",
    re.I,
)
EXTENSOES = re.compile(r"\.(pdf|zip|png|jpe?g|gif|svg|exe|mp4|mp3|css|js)$", re.I)


def canonico(url: str) -> str:
    s = urlsplit(str(url).strip())
    return urlunsplit((s.scheme.lower(), s.netloc.lower(), s.path or "/", s.query, ""))


def resumo_hash(url: str) -> str:
    return hashlib.sha256(canonico(url).encode()).hexdigest()


def baixar_feeds(agora: str, conhecidas: set[str]) -> tuple[list[dict], list[dict]]:
    positivos, eventos = [], []
    for fonte, endereco in FEEDS.items():
        try:
            pedido = urllib.request.Request(
                endereco, headers={"User-Agent": "TCCResearch/1.0"}
            )
            with urllib.request.urlopen(pedido, timeout=60) as resposta:
                bruto = resposta.read(60_000_000)
            texto = bruto.decode("utf-8", "replace")
            if fonte == "OpenPhish":
                linhas = [
                    {"url": u}
                    for u in texto.splitlines()
                    if u.startswith(("http://", "https://"))
                ]
            else:
                linhas = [
                    r
                    for r in csv.DictReader(io.StringIO(texto))
                    if r.get("verified") == "yes" and r.get("online") == "yes"
                ]
            BAD.update(domain(r["url"]) for r in linhas)
            novos = 0
            for r in linhas:
                if resumo_hash(r["url"]) in conhecidas:
                    continue
                positivos.append(
                    {
                        "url": r["url"],
                        "label": 1,
                        "fonte": fonte,
                        "dominio": domain(r["url"]),
                        "coleta_utc": agora,
                        "data_fonte": r.get("submission_time", ""),
                    }
                )
                novos += 1
            eventos.append(
                {
                    "fonte": fonte,
                    "status": "recuperado",
                    "linhas": len(linhas),
                    "novas": novos,
                    "sha256": hashlib.sha256(bruto).hexdigest(),
                }
            )
        except (
            Exception
        ) as erro:  # registra e segue: a falha de um feed não invalida o dia
            eventos.append({"fonte": fonte, "status": "falha", "erro": str(erro)[:200]})
    return positivos, eventos


def pagina_valida(url: str, dominio: str) -> tuple[dict | None, str]:
    codigo, tipo, final, corpo = fetch(url, dominio)
    sopa = BeautifulSoup(corpo, "html.parser")
    titulo = sopa.title.get_text(" ", strip=True) if sopa.title else ""
    for el in sopa(["script", "style", "noscript", "nav", "footer"]):
        el.decompose()
    texto = sopa.get_text(" ", strip=True)
    if (
        codigo != 200
        or "html" not in tipo
        or len(texto) < 200
        or not titulo
        or TITULO_INVALIDO.search(titulo)
    ):
        return None, "excluido_conteudo_ou_status"
    return {
        "url": final,
        "titulo": titulo[:200],
        "sha256_html": hashlib.sha256(corpo).hexdigest(),
    }, "aceito"


def coletar_dominio(semente: dict, agora: str) -> tuple[list[dict], list[dict]]:
    base = "https://" + semente["domain"] + "/"
    dom = domain(base)
    aceitos, registro = [], []

    def anotar(url: str, status: str, **extra) -> None:
        registro.append(
            {
                "url": url,
                "dominio": dom,
                "faixa": semente["faixa"],
                "status": status,
                **extra,
            }
        )

    if dom in BAD:
        anotar(base, "excluido_dominio_em_feed")
        return aceitos, registro
    try:
        codigo, tipo, _, corpo = fetch(urljoin(base, "robots.txt"), dom)
        if codigo == 200 and "html" in tipo:
            anotar(base, "robots_html_ambiguo")
            return aceitos, registro
        if codigo not in (200, 404, 410):
            anotar(base, "robots_indisponivel", http=codigo)
            return aceitos, registro
        robots = RobotFileParser()
        robots.parse(
            corpo.decode("utf8", "replace").splitlines() if codigo == 200 else []
        )
        if not robots.can_fetch("TCCResearch/1.0", base):
            anotar(base, "robots_proibe")
            return aceitos, registro
        raiz, status = pagina_valida(base, dom)
        anotar(base, status)
        if raiz is None:
            return aceitos, registro
        aceitos.append({**raiz, "tipo_pagina": "inicial"})
        codigo, tipo, inicio, corpo = fetch(base, dom)
        links = []
        for a in BeautifulSoup(corpo, "html.parser").find_all("a", href=True):
            u = urldefrag(urljoin(inicio, a["href"]))[0]
            s = urlsplit(u)
            if (
                s.scheme in ("http", "https")
                and s.netloc == urlsplit(inicio).netloc
                and domain(u) == dom
                and s.path.strip("/")
                and not s.query
                and not EXTENSOES.search(s.path)
                and robots.can_fetch("TCCResearch/1.0", u)
                and u not in links
            ):
                links.append(u)
        for u in sorted(links)[: PROTOCOLO["paginas_internas_por_dominio"]]:
            time.sleep(0.2)
            try:
                pagina, status = pagina_valida(u, dom)
                anotar(u, status)
                if pagina and urlsplit(pagina["url"]).path.strip("/"):
                    aceitos.append({**pagina, "tipo_pagina": "interna"})
            except Exception as erro:
                anotar(u, "falha_interna", erro=str(erro)[:180])
    except Exception as erro:
        anotar(base, "falha_recuperacao", erro=str(erro)[:180])
    for item in aceitos:
        item.update(
            label=0,
            fonte="Tranco reservado",
            dominio=dom,
            faixa=semente["faixa"],
            coleta_utc=agora,
        )
    return aceitos, registro


def main() -> None:
    hoje = datetime.now(timezone.utc).date()
    inicio = date.fromisoformat(PROTOCOLO["coleta_inicio"])
    fim = date.fromisoformat(PROTOCOLO["coleta_fim"])
    if not inicio <= hoje <= fim:
        raise SystemExit(
            f"Fora da janela de coleta ({inicio} a {fim}). Nada foi coletado."
        )
    destino = DADOS / hoje.isoformat()
    if destino.exists():
        raise SystemExit("A coleta de hoje já foi feita; nada foi sobrescrito.")
    destino.mkdir(parents=True)
    agora = datetime.now(timezone.utc).isoformat()

    conhecidas = set((RESERVA / "urls_conhecidas_sha256.txt").read_text().split())
    for anterior in DADOS.glob("*/positivos.csv"):
        conhecidas.update(resumo_hash(u) for u in pd.read_csv(anterior).url)
    positivos, eventos = baixar_feeds(agora, conhecidas)

    sementes = pd.read_csv(RESERVA / "sementes_futuras.csv")
    dia = (hoje - inicio).days
    por_dia = PROTOCOLO["sementes_por_faixa_por_dia"]
    negativos, registro = [], []
    for _, faixa in sementes.groupby("faixa", sort=True):
        for semente in faixa.iloc[dia * por_dia : (dia + 1) * por_dia].to_dict(
            "records"
        ):
            aceitos, log = coletar_dominio(semente, agora)
            negativos += aceitos
            registro += log

    pd.DataFrame(positivos).to_csv(destino / "positivos.csv", index=False)
    pd.DataFrame(negativos).to_csv(destino / "negativos.csv", index=False)
    pd.DataFrame(registro).to_csv(destino / "registro_negativos.csv", index=False)
    (destino / "registro.json").write_text(
        json.dumps(
            {
                "coleta_utc": agora,
                "feeds": eventos,
                "positivos_novos": len(positivos),
                "negativos": len(negativos),
                "nota": "Nenhum modelo foi carregado e nenhuma métrica foi calculada.",
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    print(
        f"Coleta de {hoje} salva: {len(positivos)} positivos novos, {len(negativos)} negativos."
    )


if __name__ == "__main__":
    main()

"""Busca de estudos primários no OpenAlex (rodar no computador do autor).

Consulta em título e resumo, de 2020 até a data da execução, e preserva o
retorno bruto em ``exportacoes/openalex_bruto.json`` com a data, a consulta e o
total informado pela API. Não faz triagem: isso é feito por ``mesclar.py`` e
pela leitura do autor.
"""

from __future__ import annotations

import json
import os
import time
import urllib.parse
import urllib.request
from datetime import date, datetime, timezone
from pathlib import Path

AQUI = Path(__file__).resolve().parent
SAIDA = AQUI / "exportacoes"
CONSULTA = (
    'phishing AND (URL OR URLs OR website OR "web page") AND '
    '(detection OR classification) AND ("machine learning" OR "deep learning" '
    'OR "neural network" OR lexical OR features)'
)
INICIO = "2020-01-01"


def pedir(url: str) -> dict:
    for tentativa in range(5):
        try:
            pedido = urllib.request.Request(
                url, headers={"User-Agent": "TCC-IDP-phishing/1.0"}
            )
            with urllib.request.urlopen(pedido, timeout=60) as resposta:
                return json.load(resposta)
        except Exception:
            if tentativa == 4:
                raise
            time.sleep(2**tentativa)
    raise RuntimeError("inalcançável")


def main() -> None:
    SAIDA.mkdir(exist_ok=True)
    hoje = date.today().isoformat()
    filtro = (
        f"title_and_abstract.search:{CONSULTA},"
        f"from_publication_date:{INICIO},to_publication_date:{hoje},"
        "type:article"
    )
    # Desde 2026 o OpenAlex exige chave gratuita para paginar (openalex.org/settings/api).
    # A chave vem da variável de ambiente e nunca é gravada na saída.
    chave = os.environ.get("OPENALEX_API_KEY", "").strip()
    resultados, cursor, total = [], "*", None
    while cursor:
        parametros = {"filter": filtro, "per-page": 200, "cursor": cursor}
        if chave:
            parametros["api_key"] = chave
        url = "https://api.openalex.org/works?" + urllib.parse.urlencode(parametros)
        pagina = pedir(url)
        total = pagina["meta"]["count"]
        resultados += pagina["results"]
        cursor = pagina["meta"].get("next_cursor")
        print(f"{len(resultados)} de {total}", flush=True)
        if not pagina["results"]:
            break
    (SAIDA / "openalex_bruto.json").write_text(
        json.dumps(
            {
                "executado_utc": datetime.now(timezone.utc).isoformat(),
                "consulta": CONSULTA,
                "filtro": filtro,
                "total_informado": total,
                "com_chave_api": bool(chave),
                "resultados": resultados,
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    print(
        f"OpenAlex: {len(resultados)} registros salvos em exportacoes/openalex_bruto.json"
    )


if __name__ == "__main__":
    main()

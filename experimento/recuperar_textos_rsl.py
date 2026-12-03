#!/usr/bin/env python3
"""Recupera textos abertos dos registros da busca da RSL.

O script nunca acessa URLs de phishing. Ele visita apenas enderecos editoriais
e repositorios registrados pelo OpenAlex, preservando o resultado de cada
tentativa para auditoria.
"""

from __future__ import annotations

import csv
import hashlib
import json
import re
import subprocess
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from urllib.parse import urljoin, urlparse
from urllib.request import Request, urlopen

BASE = Path(__file__).resolve().parent
CSV = BASE / "resultados" / "triagem_openalex.csv"
OUT = BASE / "rsl" / "textos"
OUT.mkdir(parents=True, exist_ok=True)
USER_AGENT = "Mozilla/5.0 (compatible; TCC-IDP-phishing-review/1.0)"


def safe_name(index: int, title: str) -> str:
    slug = re.sub(r"[^a-z0-9]+", "-", title.lower()).strip("-")[:70]
    return f"R{index:03d}-{slug}"


def fetch(url: str, timeout: int = 35) -> tuple[bytes, str, str]:
    req = Request(
        url,
        headers={
            "User-Agent": USER_AGENT,
            "Accept": "application/pdf,text/html;q=0.9,*/*;q=0.1",
        },
    )
    with urlopen(req, timeout=timeout) as response:
        data = response.read(30_000_000)
        return data, response.headers.get_content_type(), response.geturl()


def pdf_links(html: str, base: str) -> list[str]:
    candidates = []
    for match in re.findall(r"""(?:href|content)=["']([^"']+)["']""", html, flags=re.I):
        absolute = urljoin(base, match.replace("&amp;", "&"))
        low = absolute.lower()
        if ".pdf" in low or "download" in low or "/files/" in low:
            candidates.append(absolute)
    # Zenodo and some journal landing pages expose a predictable download link.
    if "zenodo.org/records/" in base:
        candidates.extend(
            re.findall(r'https://zenodo\.org/records/\d+/files/[^" ]+', html)
        )
    return list(dict.fromkeys(candidates))[:12]


def attempt(index: int, row: dict[str, str]) -> dict[str, object]:
    stem = safe_name(index, row["titulo"])
    result: dict[str, object] = {
        "id": f"R{index:03d}",
        "titulo": row["titulo"],
        "doi": row["doi"],
        "url_inicial": row["oa_url"],
        "status": "nao_disponivel",
        "erro": "",
    }
    if not row["oa_url"]:
        result["erro"] = "OpenAlex sem URL de acesso aberto"
        return result
    try:
        data, kind, final = fetch(row["oa_url"])
        if data.startswith(b"%PDF"):
            pdf_data, pdf_url = data, final
        else:
            html = data.decode("utf-8", "ignore")
            pdf_data = b""
            pdf_url = ""
            for candidate in pdf_links(html, final):
                try:
                    content, _, resolved = fetch(candidate)
                    if content.startswith(b"%PDF"):
                        pdf_data, pdf_url = content, resolved
                        break
                except Exception:
                    continue
            if not pdf_data:
                result.update(status="pagina_sem_pdf", url_final=final)
                return result
        pdf_path = OUT / f"{stem}.pdf"
        txt_path = OUT / f"{stem}.txt"
        pdf_path.write_bytes(pdf_data)
        process = subprocess.run(
            ["pdftotext", "-layout", str(pdf_path), str(txt_path)],
            text=True,
            capture_output=True,
            timeout=45,
        )
        text_size = txt_path.stat().st_size if txt_path.exists() else 0
        result.update(
            status=(
                "texto_recuperado"
                if process.returncode == 0 and text_size > 500
                else "pdf_sem_texto_util"
            ),
            url_final=pdf_url,
            arquivo_pdf=str(pdf_path.relative_to(BASE)),
            arquivo_texto=str(txt_path.relative_to(BASE)) if txt_path.exists() else "",
            bytes_pdf=len(pdf_data),
            bytes_texto=text_size,
            sha256=hashlib.sha256(pdf_data).hexdigest(),
            erro=process.stderr.strip()[:500],
        )
    except Exception as exc:
        result["erro"] = f"{type(exc).__name__}: {exc}"[:500]
    return result


def main() -> None:
    rows = list(csv.DictReader(CSV.open(encoding="utf-8")))
    results = []
    with ThreadPoolExecutor(max_workers=8) as pool:
        futures = {pool.submit(attempt, i, row): i for i, row in enumerate(rows, 1)}
        for future in as_completed(futures):
            results.append(future.result())
    results.sort(key=lambda item: item["id"])
    manifest = BASE / "rsl" / "manifesto_recuperacao.json"
    manifest.write_text(
        json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    counts: dict[str, int] = {}
    for item in results:
        counts[item["status"]] = counts.get(item["status"], 0) + 1
    print(json.dumps(counts, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

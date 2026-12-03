"""Coleta e valida tecnicamente negativos candidatos. Nunca visita URLs dos feeds.
Rótulos negativos são aproximações por proveniência, não certificação humana.
Robots, redirecionamentos, conteúdo, colisões e exclusões são registrados.
"""

from pathlib import Path
from urllib.parse import urlsplit, urljoin, urldefrag
from urllib.robotparser import RobotFileParser
from datetime import datetime, timezone
from concurrent.futures import ThreadPoolExecutor, as_completed
import requests, pandas as pd, tldextract, hashlib, json, re, time
from bs4 import BeautifulSoup

P = Path(__file__).resolve().parent
D = P / "dados/ampliacao"
OUT = D / "validacao"
OUT.mkdir(exist_ok=True)
EXT = tldextract.TLDExtract(
    suffix_list_urls=((P / "dados/public_suffix_list.dat").as_uri(),),
    cache_dir=str(P / "dados/cache_psl"),
    include_psl_private_domains=True,
)


def domain(u):
    h = urlsplit(u if "://" in u else "https://" + u).hostname or ""
    e = EXT(h)
    return e.top_domain_under_public_suffix or h


POS = pd.read_csv(D / "positivos_fontes.csv").url.dropna()
BAD = {domain(u) for u in POS}
UA = "TCCResearch/1.0"
NOW = datetime.now(timezone.utc).isoformat()


def fetch(u, rootdom):
    for _ in range(4):
        if domain(u) != rootdom or domain(u) in BAD:
            raise ValueError("redirecionamento externo ou domínio em feed")
        r = requests.get(
            u,
            headers={"User-Agent": UA},
            timeout=(20, 25),
            allow_redirects=False,
            stream=True,
        )
        if r.status_code in (301, 302, 303, 307, 308):
            u = urljoin(u, r.headers.get("Location", ""))
            r.close()
            continue
        b = b""
        for chunk in r.iter_content(32768):
            b += chunk
            if len(b) > 1000000:
                break
        r.close()
        return r.status_code, r.headers.get("Content-Type", ""), u, b
    raise ValueError("redirecionamentos excedidos")


def one(row):
    host = row["domain"]
    base = "https://" + host + "/"
    g = domain(base)
    logs = []
    ok = []

    def record(u, status, **kw):
        logs.append(
            dict(
                url=u,
                dominio=g,
                faixa=row["faixa"],
                rank=row["rank"],
                coleta_utc=NOW,
                status=status,
                **kw
            )
        )

    if g in BAD:
        record(base, "excluido_dominio_em_feed")
        return ok, logs
    try:
        code, ct, ru, rb = fetch(urljoin(base, "robots.txt"), g)
        if code == 200 and "html" in ct:
            record(base, "robots_html_ambiguo")
            return ok, logs
        rp = RobotFileParser()
        rp.parse(rb.decode("utf8", "replace").splitlines() if code == 200 else [])
        if code not in (200, 404, 410):
            record(base, "robots_indisponivel", http=code)
            return ok, logs
        if code == 200 and not rp.can_fetch(UA, base):
            record(base, "robots_proibe")
            return ok, logs
        code, ct, home, b = fetch(base, g)
        if code != 200 or "html" not in ct:
            record(base, "raiz_sem_html_200", http=code)
            return ok, logs
        soup = BeautifulSoup(b, "html.parser")
        links = []
        for a in soup.find_all("a", href=True):
            u = urldefrag(urljoin(home, a["href"]))[0]
            s = urlsplit(u)
            if (
                s.scheme not in ("http", "https")
                or s.netloc != urlsplit(home).netloc
                or domain(u) != g
                or not s.path.strip("/")
                or s.query
            ):
                continue
            if re.search(
                r"\.(pdf|zip|png|jpe?g|gif|svg|exe|mp4|mp3|css|js)$", s.path, re.I
            ):
                continue
            if code == 200 and not rp.can_fetch(UA, u):
                continue
            if u not in links:
                links.append(u)
        # Ordem lexical predefinida e máximo de 3 tentativas internas por domínio.
        for u in sorted(links)[:3]:
            time.sleep(0.15)
            try:
                c, t, v, bb = fetch(u, g)
                ss = BeautifulSoup(bb, "html.parser")
                title = ss.title.get_text(" ", strip=True) if ss.title else ""
                for el in ss(["script", "style", "noscript", "nav", "footer"]):
                    el.decompose()
                txt = ss.get_text(" ", strip=True)
                if (
                    c != 200
                    or "html" not in t
                    or not urlsplit(v).path.strip("/")
                    or len(txt) < 200
                    or not title
                    or re.search(
                        r"just a moment|access denied|captcha|domain for sale|buy this domain|page not found",
                        title,
                        re.I,
                    )
                ):
                    record(u, "excluido_conteudo_ou_status", http=c, titulo=title[:200])
                    continue
                item = dict(
                    url=v,
                    label=0,
                    dominio=g,
                    fonte="Tranco+página interna",
                    faixa=row["faixa"],
                    rank=row["rank"],
                    brasileiro=g.endswith(".br"),
                    coleta_utc=NOW,
                    titulo=title[:200],
                    evidencia=txt[:250],
                    http=c,
                    sha256_html=hashlib.sha256(bb).hexdigest(),
                    validacao="tecnica_por_proveniencia",
                    revisao_humana="nao_registrada_nesta_coleta",
                )
                ok.append(item)
                record(v, "aceito_provisorio", http=c, titulo=title[:200])
            except Exception as e:
                record(u, "falha_interna", erro=str(e)[:180])
        if not links:
            record(base, "sem_links_internos_elegiveis")
    except Exception as e:
        record(base, "falha_recuperacao", erro=str(e)[:180])
    return ok, logs


if __name__ == "__main__":
    seeds = pd.read_csv(D / "amostra_tranco.csv").to_dict("records")
    seeds += [
        dict(domain="nic.br", faixa="institucional_br", rank=0),
        dict(domain="ibge.gov.br", faixa="institucional_br", rank=0),
        dict(domain="bcb.gov.br", faixa="institucional_br", rank=0),
    ]
    allok = []
    alllog = []
    if (OUT / "log_validacao_parcial.csv").exists():
        alllog = (
            pd.read_csv(OUT / "log_validacao_parcial.csv").fillna("").to_dict("records")
        )
        done = {r["dominio"] for r in alllog}
        seeds = [r for r in seeds if domain(r["domain"]) not in done]
    if (OUT / "negativos_parciais.csv").exists() and (
        OUT / "negativos_parciais.csv"
    ).stat().st_size > 5:
        allok = (
            pd.read_csv(OUT / "negativos_parciais.csv").fillna("").to_dict("records")
        )
    with ThreadPoolExecutor(max_workers=24) as ex:
        jobs = [ex.submit(one, r) for r in seeds]
        for i, f in enumerate(as_completed(jobs), 1):
            a, b = f.result()
            allok += a
            alllog += b
            if i % 5 == 0:
                pd.DataFrame(alllog).to_csv(
                    OUT / "log_validacao_parcial.csv", index=False
                )
                pd.DataFrame(allok).to_csv(OUT / "negativos_parciais.csv", index=False)
                print(i, "sementes processadas;", len(allok), "negativos", flush=True)
    pd.DataFrame(alllog).to_csv(OUT / "log_validacao.csv", index=False)
    neg = pd.DataFrame(allok)
    if neg.empty:
        raise RuntimeError("Nenhum negativo elegível; consultar log_validacao.csv")
    neg = neg.drop_duplicates("url").sort_values("url")
    neg.to_csv(OUT / "negativos_verificados.csv", index=False)
    pd.DataFrame(alllog).to_csv(OUT / "log_validacao.csv", index=False)
    report = dict(
        coleta_utc=NOW,
        sementes_planejadas=403,
        sementes_processadas=len({r["dominio"] for r in alllog}),
        negativos=len(neg),
        dominios=int(neg.dominio.nunique()),
        brasileiros=int(neg.brasileiro.sum()),
        faixas=neg.faixa.value_counts().to_dict(),
        status=pd.Series([x["status"] for x in alllog]).value_counts().to_dict(),
        rotulo="aproximacao por proveniencia e disponibilidade; nao certificacao de seguranca",
        psl_sha256=hashlib.sha256(
            (P / "dados/public_suffix_list.dat").read_bytes()
        ).hexdigest(),
    )
    (OUT / "resumo.json").write_text(json.dumps(report, ensure_ascii=False, indent=2))
    print(json.dumps(report, ensure_ascii=False, indent=2))

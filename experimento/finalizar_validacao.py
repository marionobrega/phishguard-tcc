"""Confere robots por origem das páginas recuperadas e consolida exclusões."""

from pathlib import Path
from urllib.parse import urlsplit
from urllib.robotparser import RobotFileParser
from concurrent.futures import ThreadPoolExecutor
import pandas as pd, json
from validar_ampliacao import fetch, domain, UA

P = Path(__file__).resolve().parent
D = P / "dados/ampliacao/validacao"


def check(item):
    origin, part = item
    u = origin + "/robots.txt"
    accepted = []
    logs = []
    try:
        code, ct, final, b = fetch(u, domain(u))
        rp = RobotFileParser()
        if code == 200:
            if "html" in ct:
                raise ValueError("robots retorna HTML; política não confirmada")
            rp.parse(b.decode("utf8", "replace").splitlines())
        elif code not in (404, 410):
            raise ValueError("robots HTTP" + str(code))
        for _, r in part.iterrows():
            ok = code in (404, 410) or rp.can_fetch(UA, r.url)
            logs.append(
                dict(
                    url=r.url,
                    origem=origin,
                    http_robots=code,
                    aceito=ok,
                    motivo="permitido ou robots ausente" if ok else "restricao_robots",
                )
            )
            if ok:
                accepted.append(r.to_dict())
    except Exception as e:
        logs = [
            dict(url=r.url, origem=origin, aceito=False, motivo=str(e))
            for _, r in part.iterrows()
        ]
    return accepted, logs


if __name__ == "__main__":
    raw = D / "negativos_recuperados.csv"
    if not raw.exists():
        raw.write_bytes((D / "negativos_verificados.csv").read_bytes())
    d = pd.read_csv(raw)
    d["origem"] = d.url.map(lambda u: urlsplit(u).scheme + "://" + urlsplit(u).netloc)
    out = []
    log = []
    with ThreadPoolExecutor(16) as ex:
        for a, b in ex.map(check, list(d.groupby("origem"))):
            out += a
            log += b
    pd.DataFrame(out).drop(columns="origem", errors="ignore").to_csv(
        D / "negativos_verificados.csv", index=False
    )
    pd.DataFrame(log).to_csv(D / "robots_por_origem.csv", index=False)
    z = pd.DataFrame(out)
    report = json.loads((D / "resumo.json").read_text())
    report.update(
        negativos_antes_robots=len(d),
        negativos=len(z),
        dominios=z.dominio.nunique(),
        brasileiros=int(z.brasileiro.sum()),
        faixas=z.faixa.value_counts().to_dict(),
        exclusoes_robots_origem=len(d) - len(z),
    )
    (D / "resumo.json").write_text(json.dumps(report, ensure_ascii=False, indent=2))
    print(json.dumps(report, ensure_ascii=False, indent=2))

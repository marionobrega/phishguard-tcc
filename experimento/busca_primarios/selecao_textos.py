"""Monta a amostra para leitura integral a partir dos textos obtidos.

Regra (registrada em 18/10/2026, antes da leitura integral): em cada família,
percorre-se a ordem do sorteio; estudo com resumo não elegível
(``confirmacao_sorteio.csv``), sem texto integral obtido (``textos/<id>.*``) ou
excluído na leitura integral (``exclusoes_texto.csv``) é registrado e o
próximo assume a vaga, até a cota da família.

Exceção (31/10/2026): S2963 e S3023, incluídos em 20/10, foram excluídos depois por tipo de
documento (depósitos no Zenodo sem publicação confirmada). Por decisão do autor, suas vagas
não foram repostas (coluna ``repor = não`` em ``exclusoes_texto.csv``), e a amostra final
passou de 40 para 38 estudos.
"""

from pathlib import Path

import pandas as pd

AQUI = Path(__file__).resolve().parent


def main() -> None:
    ordem = pd.read_csv(AQUI / "ordem_sorteio.csv", dtype=str).fillna("")
    ordem["ordem_sorteio"] = ordem.ordem_sorteio.astype(int)
    leitura = pd.read_csv(AQUI / "confirmacao_sorteio.csv", dtype=str).fillna("").set_index("id")
    ex = pd.read_csv(AQUI / "exclusoes_texto.csv", dtype=str).fillna("").set_index("id")
    excl, sem_repor = ex.motivo, set(ex.index[ex.get("repor", "") == "não"])
    textos = {p.stem for p in (AQUI / "textos").iterdir() if p.suffix in (".pdf", ".docx")}
    linhas, final = [], []
    for fam, g in ordem.groupby("familia_tecnica", sort=True):
        cota, aceitos = int(g.cota_familia.iloc[0]), 0
        for _, r in g.sort_values("ordem_sorteio").iterrows():
            if aceitos == cota:
                break
            if r.id not in leitura.index:
                if r.id in textos:
                    raise SystemExit(f"{r.id}: há texto, mas falta a leitura do resumo")
                situacao = "texto integral não obtido (resumo não lido)"
            elif leitura.decisao[r.id] != "incluir":
                situacao = "excluído pelo resumo: " + leitura.motivo[r.id]
            elif r.id not in textos:
                situacao = "texto integral não obtido"
            elif r.id in excl.index:
                situacao = "excluído no texto integral: " + excl[r.id]
                if r.id in sem_repor:
                    cota -= 1
                    situacao += " (vaga não reposta)"
            else:
                situacao = "incluído"
                aceitos += 1
                final.append(r.to_dict())
            linhas.append({**r.to_dict(), "situacao": situacao})
    reg = pd.DataFrame(linhas)
    cols = ["id", "familia_tecnica", "ordem_sorteio", "cota_familia", "titulo", "ano", "doi", "situacao"]
    reg[cols].to_csv(AQUI / "registro_leitura_integral.csv", index=False)
    pd.DataFrame(final)[cols[:-1]].to_csv(AQUI / "amostra_final.csv", index=False)
    print(reg.groupby(["familia_tecnica", "situacao"]).size().to_string())
    print("\nincluídos:", len(final))


if __name__ == "__main__":
    main()

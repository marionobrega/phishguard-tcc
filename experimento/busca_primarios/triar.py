"""Triagem por regras de título e resumo + sorteio dos 40 estudos (semente 42).

As regras traduzem os critérios do LEIA-ME (fixados em 15/10/2026, antes da
busca) em termos verificáveis no título e no resumo. Elas são validadas contra
uma amostra aleatória lida pelo autor (``validacao_triagem.csv``). Nenhuma
decisão depende de resultado de estudo; só do que o registro descreve.

Saídas: ``triagem_regras.csv`` (decisão e motivo por registro),
``amostra_40.csv`` (sorteio estratificado) e ``registro_triagem.json``.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

AQUI = Path(__file__).resolve().parent
SEMENTE = 42
N_LEITURA = 40

REVISAO = r"\b(review|survey|overview|bibliometric|systematic (literature|mapping)|meta-analysis|state[- ]of[- ]the[- ]art|literature analysis)\b"
URL = r"\burls?\b|uniform resource locators?|\bhyperlinks?\b|\blinks?\b|domain names?|\bdomains?\b"
SITE = r"websites?|web ?sites?|web ?pages?|webpages?"
METRICA = r"accuracy|precision|recall|\bf1\b|f-?score|f-?measure|\bauc\b|roc|false positive|true positive|detection rate|\bmcc\b|dataset|data set|benchmark|experiment|evaluat|outperform"
DETECCAO = r"detect|classif|identif|predict|recogni|discriminat|filter"
SO_EMAIL = r"e-?mails?|spam|sms|smishing|vishing|voice|message"
SO_IMAGEM = r"screenshot|logo|visual similarity|image|favicon|qr code|quishing"
ALVO_MENSAGEM = r"e-?mail|electronic mail|\bsms\b|smishing|text message|instant message|spam"
TITULO_COM_URL = r"\burls?\b|\blinks?\b|web ?sites?|web ?pages?|webpages?|uniform resource|domain|\bsites?\b"
OUTRO_ALVO = r"ethereum|blockchain|crypto|smart contract|\bqr\b|qr code|quishing|youtube|social bot|voice|vishing"
MALICIOSO = r"phish|malicious (urls?|links?|web ?sites?|web ?pages?|domains?)|fraudulent (urls?|web ?sites?)"
FORA_ESCOPO = r"awareness|user study|training program|susceptib|education|human factors|questionnaire|survey of users|game-based|simulation campaign"

FAMILIAS = [
    ("híbrido com conteúdo", r"html|\bdom\b|page content|web ?page content|content-based|screenshot|visual|image|javascript|multimodal|multi-modal|textual content|content features|whois|dns|certificate|graph neural|\bgnn\b"),
    ("transformer/LLM", r"transformer|\bbert\b|roberta|distilbert|electra|\bgpt|large language model|\bllms?\b|deberta|xlnet"),
    ("sequência/CNN-RNN", r"\bcnns?\b|convolutional|\blstm|bilstm|\bgru\b|bigru|recurrent|\brnn|character[- ]level|char[- ]level|tcn|temporal convolution|capsule|autoencoder"),
]


def contem(serie: pd.Series, padrao: str) -> pd.Series:
    return serie.str.contains(padrao, regex=True, flags=re.I)


def familia(texto: str) -> str:
    for nome, padrao in FAMILIAS:
        if re.search(padrao, texto, re.I):
            return nome
    return "atributos manuais/ML clássico"


def decidir(t: pd.DataFrame) -> pd.DataFrame:
    titulo = t.titulo.fillna("")
    texto = (titulo + " . " + t.resumo.fillna("")).str.lower()
    ano = pd.to_numeric(t.ano, errors="coerce")
    tem_url = contem(texto, URL)
    tem_site = contem(texto, SITE)
    regras = [
        ("excluir", "fora do período (antes de 2020)", ano < 2020),
        ("excluir", "revisão ou survey (lista separada)", contem(titulo, REVISAO)),
        ("incerto", "sem resumo no registro", t.resumo.fillna("").str.len() < 50),
        ("excluir", "não trata de phishing nem de URL maliciosa", ~contem(texto, MALICIOSO)),
        ("excluir", "outro alvo (blockchain, QR code, SMS de voz, redes sociais)", contem(titulo, OUTRO_ALVO)),
        ("excluir", "alvo é e-mail/mensagem, não a URL (título)", contem(titulo, ALVO_MENSAGEM) & ~contem(titulo, TITULO_COM_URL)),
        ("excluir", "não é estudo de detecção (fatores humanos, treinamento etc.)", contem(texto, FORA_ESCOPO) & ~contem(texto, DETECCAO)),
        ("excluir", "detecção só de e-mail/mensagem, sem URL", contem(texto, SO_EMAIL) & ~tem_url & ~tem_site),
        ("excluir", "detecção só por imagem, sem URL", contem(texto, SO_IMAGEM) & ~tem_url),
        ("excluir", "não usa URL nem site como entrada", ~tem_url & ~tem_site),
        ("incerto", "resumo não descreve avaliação experimental", ~contem(texto, METRICA)),
        ("incerto", "cita site mas não a URL explicitamente", ~tem_url),
    ]
    decisao = pd.Series("elegível provável", index=t.index)
    motivo = pd.Series("", index=t.index)
    livre = pd.Series(True, index=t.index)
    for dec, mot, cond in regras:
        aplica = livre & cond.fillna(False)
        decisao[aplica], motivo[aplica] = dec, mot
        livre &= ~aplica
    return t.assign(
        decisao_regra=decisao,
        motivo_regra=motivo,
        familia_tecnica=[familia(x) for x in texto],
    )


def sortear(elegiveis: pd.DataFrame) -> pd.DataFrame:
    """Alocação proporcional por família (maiores restos), ordem aleatória fixa."""
    rng = np.random.default_rng(SEMENTE)
    tamanhos = elegiveis.familia_tecnica.value_counts().sort_index()
    cota = tamanhos / tamanhos.sum() * N_LEITURA
    base = np.floor(cota).astype(int)
    for nome in (cota - base).sort_values(ascending=False).index[: N_LEITURA - base.sum()]:
        base[nome] += 1
    partes = []
    for nome, n in base.items():
        grupo = elegiveis[elegiveis.familia_tecnica == nome].sort_values("id")
        ordem = grupo.iloc[rng.permutation(len(grupo))].copy()
        ordem["ordem_sorteio"] = range(1, len(ordem) + 1)
        ordem["cota_familia"] = n
        partes.append(ordem)
    return pd.concat(partes)


def montar_amostra(ordem: pd.DataFrame) -> pd.DataFrame:
    """Percorre a ordem sorteada de cada família e aplica a leitura do resumo
    (``confirmacao_sorteio.csv``) até preencher a cota; excluídos são repostos
    pelo próximo da mesma família."""
    arquivo = AQUI / "confirmacao_sorteio.csv"
    if not arquivo.exists():
        return pd.DataFrame()
    leitura = pd.read_csv(arquivo, dtype=str).fillna("").set_index("id")
    escolhidos, lidos, excluidos = [], 0, {}
    for nome, grupo in ordem.groupby("familia_tecnica", sort=True):
        cota = int(grupo.cota_familia.iloc[0])
        aceitos = 0
        for _, r in grupo.sort_values("ordem_sorteio").iterrows():
            if aceitos == cota:
                break
            if r.id not in leitura.index:
                raise SystemExit(f"Falta a leitura de {r.id} ({nome}) em confirmacao_sorteio.csv")
            lidos += 1
            if leitura.decisao[r.id] == "incluir":
                aceitos += 1
                escolhidos.append({**r.to_dict(), "nota_leitura": leitura.motivo[r.id]})
            else:
                excluidos[r.id] = leitura.motivo[r.id]
    amostra = pd.DataFrame(escolhidos)
    amostra["link"] = "https://doi.org/" + amostra.doi.str.replace(r"^https?://(dx\.)?doi\.org/", "", regex=True)
    amostra.loc[amostra.doi == "", "link"] = ""
    amostra.insert(0, "codigo", [f"Q{i:02d}" for i in range(1, len(amostra) + 1)])
    colunas = ["codigo", "id", "familia_tecnica", "ordem_sorteio", "titulo", "autores",
               "ano", "veiculo", "doi", "link", "bases", "nota_leitura"]
    amostra[colunas].to_csv(AQUI / "amostra_40.csv", index=False)
    amostra.attrs.update(lidos=lidos, excluidos=excluidos)
    return amostra


def resumo_validacao() -> dict:
    arquivo = AQUI / "validacao_triagem.csv"
    if not arquivo.exists():
        return {}
    v = pd.read_csv(arquivo, dtype=str)
    saida = {}
    for amostra, g in v.groupby("amostra"):
        eleg = g[g.leitura == "elegível"]
        nao = g[g.leitura == "não elegível"]
        saida[amostra] = {
            "n": int(len(g)),
            "elegiveis_lidos": int(len(eleg)),
            "elegiveis_mantidos_pela_regra": int((eleg.decisao_regra == "elegível provável").sum()),
            "elegiveis_excluidos_pela_regra": int((eleg.decisao_regra == "excluir").sum()),
            "nao_elegiveis_lidos": int(len(nao)),
            "nao_elegiveis_aceitos_pela_regra": int((nao.decisao_regra == "elegível provável").sum()),
        }
    return saida


def main() -> None:
    t = pd.read_csv(AQUI / "triagem.csv", dtype=str).fillna("")
    t = decidir(t)
    t.drop(columns=[c for c in ("familia_tecnica_x",) if c in t]).to_csv(
        AQUI / "triagem_regras.csv", index=False
    )
    elegiveis = t[t.decisao_regra == "elegível provável"]
    ordem = sortear(elegiveis)
    ordem.to_csv(AQUI / "ordem_sorteio.csv", index=False)
    confirmados = montar_amostra(ordem)
    validacao = resumo_validacao()
    registro = {
        "registros_triados": int(len(t)),
        "decisoes": t.decisao_regra.value_counts().to_dict(),
        "motivos_exclusao": t[t.decisao_regra == "excluir"].motivo_regra.value_counts().to_dict(),
        "motivos_incerto": t[t.decisao_regra == "incerto"].motivo_regra.value_counts().to_dict(),
        "elegiveis_por_familia": elegiveis.familia_tecnica.value_counts().to_dict(),
        "cotas_40": ordem.groupby("familia_tecnica").cota_familia.first().to_dict(),
        "semente": SEMENTE,
        "lidos_na_confirmacao": int(confirmados.attrs.get("lidos", 0)),
        "excluidos_na_confirmacao": confirmados.attrs.get("excluidos", {}),
        "amostra_final": int(len(confirmados)),
        "validacao_regras": validacao,
    }
    (AQUI / "registro_triagem.json").write_text(
        json.dumps(registro, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps(registro, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

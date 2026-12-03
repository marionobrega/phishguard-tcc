"""Inferência local com LR lexical treinada no conjunto ampliado.
Não acessa a URL nem altera políticas. Não utilizar com URLs reservadas ao teste.
"""

from pathlib import Path
from urllib.parse import urlsplit
import argparse, json, hashlib
import pandas as pd, joblib
from atributos_ampliados import url_features

P = Path(__file__).resolve().parent
R = P / "resultados/ampliado"


def validate_url(raw):
    """Valida a sintaxe sem nenhuma consulta de rede (mesma regra do protótipo do piloto)."""
    if not raw or len(raw) > 8192 or any(c.isspace() or ord(c) < 32 for c in raw):
        raise ValueError("Entrada vazia, extensa demais ou com caracteres de controle.")
    candidate = raw if "://" in raw else "https://" + raw
    parsed = urlsplit(candidate)
    if parsed.scheme.lower() not in ("http", "https") or not parsed.hostname:
        raise ValueError("Use somente endereço HTTP(S) com host.")
    _ = parsed.port  # Detecta porta inválida sem consulta de rede.
    return candidate


def carregar_modelo():
    cfg = json.loads((R / "congelamento.json").read_text())
    b = (R / "phishguard_ampliado.joblib").read_bytes()
    if hashlib.sha256(b).hexdigest() != cfg["modelo_sha256"]:
        raise SystemExit("Modelo difere do manifesto de congelamento.")
    return joblib.load(R / "phishguard_ampliado.joblib"), cfg


def sinais_auxiliares(attributes):
    """Regras descritivas exibidas ao usuário; não explicam causalmente a decisão do modelo."""
    regras = [
        (attributes["path_length"] <= 1, "Sem caminho: o modelo tende a pontuar mais alto URLs curtas, inclusive páginas iniciais legítimas."),
        (attributes["at_signs"] > 0, "Arroba presente: verificar a interpretação do host."),
        (attributes["punycode"] > 0, "Host contém punycode; isso não prova fraude."),
        (attributes["suspicious_terms"] > 0, "Termos de autenticação ou conta presentes."),
    ]
    return [m for presente, m in regras if presente]


def analyze(raw, modelo=None, cfg=None):
    candidate = validate_url(raw)
    if modelo is None:
        modelo, cfg = carregar_modelo()
    attributes = url_features(candidate)
    score = float(modelo.predict_proba(pd.DataFrame([attributes]))[0, 1])
    alerta = score >= cfg["limiar"]
    return dict(
        modelo="LR lexical — desenvolvimento ampliado",
        url_normalizada=candidate,
        score_nao_calibrado=score,
        classe_demonstrativa="phishing" if alerta else "nao_phishing",
        acao_simulada="encaminhar_para_revisao" if alerta else "sem_alerta_modelo",
        sinais_auxiliares=sinais_auxiliares(attributes),
        aviso="Classificação experimental; não é laudo de segurança. Nenhuma URL foi acessada ou bloqueada.",
    )


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("url")
    args = a.parse_args()
    try:
        resultado = analyze(args.url)
    except ValueError as erro:
        raise SystemExit(f"Entrada inválida: {erro}")
    print(json.dumps(resultado, ensure_ascii=False, indent=2))

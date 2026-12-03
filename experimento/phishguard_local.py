"""Demonstração acadêmica offline. Não visita, libera nem bloqueia endereços."""

import argparse
import json
from urllib.parse import urlsplit

import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from experimento_urls import SEED, load_dataset, url_features


def validate_url(raw):
    if not raw or len(raw) > 8192 or any(c.isspace() or ord(c) < 32 for c in raw):
        raise ValueError("Entrada vazia, extensa demais ou com caracteres de controle.")
    candidate = raw if "://" in raw else "https://" + raw
    parsed = urlsplit(candidate)
    if parsed.scheme.lower() not in ("http", "https") or not parsed.hostname:
        raise ValueError("Use somente endereço HTTP(S) com host.")
    _ = parsed.port  # Detecta porta inválida sem qualquer consulta de rede.
    return candidate


def analyze(raw):
    candidate = validate_url(raw)
    attributes = url_features(candidate)
    dataset = load_dataset()
    names = [c for c in dataset if c not in ("url", "label")]
    xtrain, _, ytrain, _ = train_test_split(
        dataset[names],
        dataset.label,
        test_size=0.25,
        stratify=dataset.label,
        random_state=SEED,
    )
    model = make_pipeline(
        StandardScaler(), LogisticRegression(max_iter=3000, random_state=SEED)
    )
    model.fit(xtrain, ytrain)
    score = float(model.predict_proba(pd.DataFrame([attributes])[names])[0, 1])
    signals = []
    for present, message in [
        (
            attributes["path_length"] > 1,
            "Caminho interno: pode ocorrer em páginas legítimas.",
        ),
        (
            attributes["at_signs"] > 0,
            "Arroba presente: verificar a interpretação do host.",
        ),
        (attributes["punycode"] > 0, "Host contém punycode; isso não prova fraude."),
        (
            attributes["suspicious_terms"] > 0,
            "Termos de autenticação ou conta presentes.",
        ),
    ]:
        if present:
            signals.append(message)
    return {
        "modelo": "Regressao Logistica; semente 42; treino original",
        "score_nao_calibrado": round(score, 6),
        "classe_demonstrativa": "phishing" if score >= 0.5 else "nao_phishing",
        "acao_simulada": (
            "encaminhar_para_revisao" if score >= 0.5 else "sem_alerta_modelo"
        ),
        "sinais_heuristicos_independentes": signals,
        "aviso": "Nao e laudo de seguranca. Score nao e probabilidade real de fraude. Sinais nao explicam causalmente o modelo. Nenhuma URL foi acessada ou bloqueada.",
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "url", help="Prefira endereços fictícios .test para a apresentação."
    )
    args = parser.parse_args()
    try:
        result = analyze(args.url)
    except ValueError as exc:
        parser.error(str(exc))
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

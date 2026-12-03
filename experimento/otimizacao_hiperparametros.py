"""Otimização de hiperparâmetros com validação aninhada agrupada por domínio (análise complementar).

Compara, para regressão logística, SVM RBF e Random Forest, a configuração fixada no protocolo
com três buscas: GridSearchCV, RandomizedSearchCV e otimização bayesiana (BayesSearchCV, skopt).
- Laço externo: as mesmas 15 partições do conjunto ampliado (StratifiedGroupKFold 5x, sementes 42-44).
- Laço interno: StratifiedGroupKFold(3) por domínio, só com os dados de treino da partição externa.
- Configuração fixada = a do protocolo (experimento_ampliado.py); a LR usa o solver padrão (lbfgs, L2),
  porque o liblinear não converge em algumas partições internas.
- Métrica de seleção: F1. O modelo congelado do protótipo e o teste intocado não são alterados.
Saídas em resultados/otimizacao/. Requer requirements-otimizacao.txt.
"""

from pathlib import Path
import json, time, warnings

import numpy as np
import pandas as pd
from scipy.stats import loguniform, randint
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, average_precision_score, f1_score, precision_score, recall_score, confusion_matrix
from sklearn.model_selection import GridSearchCV, RandomizedSearchCV, StratifiedGroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from skopt import BayesSearchCV
from skopt.space import Categorical, Integer, Real

from atributos_ampliados import url_features

warnings.filterwarnings("ignore")
P = Path(__file__).resolve().parent
SAIDA = P / "resultados/otimizacao"
SEMENTES = [42, 43, 44]
N_ITER = 15  # avaliações por busca aleatória e bayesiana


def lr(**k):
    return Pipeline([("esc", StandardScaler()), ("clf", LogisticRegression(max_iter=3000, random_state=42, **k))])


def svm(**k):
    return Pipeline([("esc", StandardScaler()), ("clf", SVC(random_state=42, **k))])


def rf(**k):
    base = dict(n_estimators=400, class_weight="balanced", random_state=42, n_jobs=2)
    base.update(k)
    return RandomForestClassifier(**base)


MODELOS = {
    "Regressão logística": dict(
        fixo=lr(), estimador=lr(),
        grade={"clf__C": [0.001, 0.01, 0.1, 1, 10, 100, 1000], "clf__class_weight": [None, "balanced"]},
        aleatorio={"clf__C": loguniform(1e-3, 1e3), "clf__class_weight": [None, "balanced"]},
        bayes={"clf__C": Real(1e-3, 1e3, prior="log-uniform"), "clf__class_weight": Categorical([None, "balanced"])},
    ),
    "SVM RBF": dict(
        fixo=svm(), estimador=svm(),
        grade={"clf__C": [0.1, 1, 10, 100], "clf__gamma": ["scale", 0.001, 0.01, 0.1, 1]},
        aleatorio={"clf__C": loguniform(1e-1, 1e2), "clf__gamma": loguniform(1e-3, 1)},
        bayes={"clf__C": Real(1e-1, 1e2, prior="log-uniform"), "clf__gamma": Real(1e-3, 1, prior="log-uniform")},
    ),
    "Random Forest": dict(
        fixo=rf(min_samples_leaf=2), estimador=rf(),
        grade={"max_depth": [None, 10, 20], "min_samples_leaf": [1, 2, 5], "max_features": ["sqrt", 0.5]},
        aleatorio={"max_depth": [None, 5, 10, 15, 20, 30], "min_samples_leaf": randint(1, 11), "max_features": ["sqrt", "log2", 0.3, 0.5, 0.8]},
        bayes={"max_depth": Integer(3, 40), "min_samples_leaf": Integer(1, 10), "max_features": Real(0.1, 1.0)},
    ),
}


def score(modelo, X):
    if hasattr(modelo, "predict_proba") and not isinstance(getattr(modelo, "steps", [[None, None]])[-1][1], SVC):
        return modelo.predict_proba(X)[:, 1]
    return modelo.decision_function(X)


def metricas(y, p, s):
    tn, fp, fn, tp = confusion_matrix(y, p, labels=[0, 1]).ravel()
    return dict(acuracia=accuracy_score(y, p), precisao=precision_score(y, p, zero_division=0), recall=recall_score(y, p),
                f1=f1_score(y, p), fpr=fp / (fp + tn), ap=average_precision_score(y, s), tn=tn, fp=fp, fn=fn, tp=tp)


def main():
    dados = pd.read_csv(P / "dados/ampliacao/dataset_ampliado.csv")
    X = pd.DataFrame([url_features(u) for u in dados.url]).to_numpy(float)
    y = dados.label.to_numpy(int)
    g = dados.dominio.to_numpy()
    SAIDA.mkdir(parents=True, exist_ok=True)
    parcial = SAIDA / "parcial.jsonl"  # permite retomar uma execução interrompida
    feitos = [json.loads(l) for l in parcial.read_text().splitlines()] if parcial.exists() else []
    chaves = {(f["modelo"], f["repeticao"], f["dobra"]) for f in feitos}
    linhas = [l for f in feitos for l in f["linhas"]]
    params = [q for f in feitos for q in f["params"]]
    for nome, cfg in MODELOS.items():
        for rep, semente in enumerate(SEMENTES, 1):
            externas = list(StratifiedGroupKFold(5, shuffle=True, random_state=semente).split(X, y, g))
            for dobra, (tr, te) in enumerate(externas, 1):
                if (nome, rep, dobra) in chaves:
                    continue
                novas, novos = [], []
                interna = list(StratifiedGroupKFold(3, shuffle=True, random_state=semente).split(X[tr], y[tr], g[tr]))
                buscas = {
                    "Configuração fixada": None,
                    "Grid Search": GridSearchCV(cfg["estimador"], cfg["grade"], scoring="f1", cv=interna, n_jobs=1),
                    "Randomized Search": RandomizedSearchCV(cfg["estimador"], cfg["aleatorio"], n_iter=N_ITER, scoring="f1", cv=interna, random_state=semente, n_jobs=1),
                    "Otimização bayesiana": BayesSearchCV(cfg["estimador"], cfg["bayes"], n_iter=N_ITER, scoring="f1", cv=interna, random_state=semente, n_jobs=1),
                }
                for metodo, busca in buscas.items():
                    t0 = time.perf_counter()
                    if busca is None:
                        modelo = cfg["fixo"].fit(X[tr], y[tr]); melhores = {}
                    else:
                        busca.fit(X[tr], y[tr])
                        melhores = dict(busca.best_params_)
                        modelo = busca.best_estimator_
                    tempo = time.perf_counter() - t0
                    m = metricas(y[te], modelo.predict(X[te]), score(modelo, X[te]))
                    novas.append(dict(modelo=nome, metodo=metodo, repeticao=rep, dobra=dobra, tempo_s=tempo, **{k: float(v) for k, v in m.items()}))
                    novos.append(dict(modelo=nome, metodo=metodo, repeticao=rep, dobra=dobra, parametros=json.dumps(melhores, default=str)))
                linhas += novas; params += novos
                with parcial.open("a") as arq:
                    arq.write(json.dumps(dict(modelo=nome, repeticao=rep, dobra=dobra, linhas=novas, params=novos)) + "\n")
                print(nome, rep, dobra, flush=True)
    pd.DataFrame(linhas).to_csv(SAIDA / "por_dobra.csv", index=False)
    pd.DataFrame(params).to_csv(SAIDA / "melhores_parametros.csv", index=False)
    parcial.unlink()
    tabelas()


def rotulo(k, v):
    k = k.replace("clf__", "")
    if isinstance(v, float):
        v = f"{v:.3g}".replace(".", ",")
    return f"{k.replace('_', chr(92) + '_')}={v}"


def tabelas():
    """Gera resumo.csv e as tabelas LaTeX a partir de por_dobra.csv e melhores_parametros.csv."""
    df = pd.read_csv(SAIDA / "por_dobra.csv")
    res = df.groupby(["modelo", "metodo"], sort=False).agg(
        acuracia=("acuracia", "mean"), precisao=("precisao", "mean"), recall=("recall", "mean"),
        f1=("f1", "mean"), f1_dp=("f1", "std"), fpr=("fpr", "mean"), ap=("ap", "mean"), tempo_total_s=("tempo_s", "sum")).reset_index()
    res.to_csv(SAIDA / "resumo.csv", index=False)
    f = lambda v, d=3: f"{v:.{d}f}".replace(".", ",")
    corpo = []
    for nome in MODELOS:
        sub = res[res.modelo == nome]
        for i, r in enumerate(sub.itertuples()):
            corpo.append(f"{nome if i == 0 else ''} & {r.metodo} & {f(r.acuracia)} & {f(r.precisao)} & {f(r.recall)} & {f(r.f1)} ({f(r.f1_dp)}) & {f(r.fpr)} & {f(r.tempo_total_s, 1)} \\\\")
        corpo.append("\\midrule")
    corpo = corpo[:-1]
    (SAIDA / "tabela.tex").write_text(
        "% Gerado por experimento/otimizacao_hiperparametros.py\n"
        "\\begin{table}[H]\\centering\\footnotesize\n"
        "\\caption{Otimização de hiperparâmetros com validação aninhada agrupada por domínio (médias nas 15 partições externas)}\\label{tab:otimizacao}\n"
        "\\setlength{\\tabcolsep}{4pt}\\begin{tabular}{p{.13\\textwidth}p{.19\\textwidth}rrrrrr}\\toprule\n"
        "Modelo & Configuração & Acurácia & Precisão & Recall & F1 (DP) & FPR & Tempo (s) \\\\\\midrule\n"
        + "\n".join(corpo) + "\n\\bottomrule\\end{tabular}\n"
        "\\fonte{Elaborada pelo autor a partir de \\path{experimento/resultados/otimizacao/resumo.csv}. Tempo: soma das 15 buscas, em segundos.}\n\\end{table}\n",
        encoding="utf-8")
    # hiperparâmetros escolhidos: configuração mais frequente entre as 15 partições externas
    pr = pd.read_csv(SAIDA / "melhores_parametros.csv")
    pr = pr[pr.metodo != "Configuração fixada"]
    linhas = []
    for nome in MODELOS:
        for metodo in ["Grid Search", "Randomized Search", "Otimização bayesiana"]:
            sub = pr[(pr.modelo == nome) & (pr.metodo == metodo)].parametros
            if metodo == "Grid Search":
                moda = sub.value_counts()
                txt = ", ".join(rotulo(k, v) for k, v in json.loads(moda.index[0]).items()) + f" ({moda.iloc[0]} de {len(sub)})"
            else:
                dic = [json.loads(x) for x in sub]
                partes = []
                for k in dic[0]:
                    vals = [d[k] for d in dic]
                    vals = [float(v) if isinstance(v, str) and v.replace(".", "", 1).isdigit() else v for v in vals]  # inteiros numpy gravados como texto
                    nome_k = k.replace("clf__", "").replace("_", chr(92) + "_")
                    if all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in vals):
                        partes.append(f"{nome_k}: mediana {np.median(vals):.3g}".replace(".", ","))
                    else:
                        cont = pd.Series([str(v) for v in vals]).value_counts()
                        partes.append(f"{nome_k}={cont.index[0]} ({cont.iloc[0]} de {len(vals)})")
                txt = "; ".join(partes)
            linhas.append(f"{nome if metodo == 'Grid Search' else ''} & {metodo} & {txt} \\\\")
        linhas.append("\\midrule")
    (SAIDA / "tabela_parametros.tex").write_text(
        "% Gerado por experimento/otimizacao_hiperparametros.py\n"
        "\\begin{table}[H]\\centering\\footnotesize\n"
        "\\caption{Hiperparâmetros escolhidos pelas buscas nas 15 partições externas}\\label{tab:otimizacao-parametros}\n"
        "\\begin{tabular}{p{.16\\textwidth}p{.2\\textwidth}>{\\raggedright\\arraybackslash}p{.54\\textwidth}}\\toprule\n"
        "Modelo & Busca & Hiperparâmetros escolhidos \\\\\\midrule\n" + "\n".join(linhas[:-1]) + "\n\\bottomrule\\end{tabular}\n"
        "\\fonte{Elaborada pelo autor a partir de \\path{experimento/resultados/otimizacao/melhores_parametros.csv}. Grid Search: configuração mais frequente e em quantas partições foi escolhida; buscas aleatória e bayesiana: mediana dos valores contínuos e valor mais frequente dos categóricos.}\n\\end{table}\n",
        encoding="utf-8")
    print(res.to_string(index=False))


if __name__ == "__main__":
    import sys
    tabelas() if "--tabelas" in sys.argv else main()

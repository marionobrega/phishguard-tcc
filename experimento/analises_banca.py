"""Análises pedidas pela banca (03/12/2026), feitas depois da defesa.

Nada aqui altera o modelo congelado, o extrator ou os arquivos de teste_intocado/.
Os resultados ficam em resultados/banca/ e são exploratórios: o teste intocado já
tinha sido aberto em 31/10/2026, então nenhum número daqui substitui o resultado
principal.

1. F2 e métricas por limiar a partir das predições fora da dobra (OOF) já salvas.
2. Limiares escolhidos SOMENTE nas predições OOF do desenvolvimento e aplicados
   depois, sem ajuste, às predições já salvas do teste intocado.
3. Stacking (LR, RF, SVM e LR n-gramas, com meta-LR) na mesma validação cruzada
   3x5 agrupada por domínio, com as mesmas sementes.
4. RF e stacking treinados no conjunto ampliado e aplicados ao teste intocado,
   como comparação exploratória (o PhishGuard congelado não muda).
5. Teste desbalanceado: (a) reamostragem do teste intocado em prevalências de
   10%, 5% e 1%; (b) teste ampliado com páginas iniciais de domínios Tranco não
   usados em nenhuma etapa, pontuadas pelo modelo congelado, com 5% de phishing.
6. Análise dos falsos positivos do teste intocado.
"""

from pathlib import Path
from urllib.parse import urlsplit
import io, json, zipfile, warnings

import numpy as np, pandas as pd, joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.base import clone
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.metrics import (
    confusion_matrix,
    precision_recall_curve,
    average_precision_score,
)
import tldextract
from atributos_ampliados import url_features

warnings.filterwarnings("ignore", category=UserWarning)
P = Path(__file__).resolve().parent
# Mesma função domain() de validar_ampliacao.py, copiada para não importar aquele
# módulo, que lê os feeds brutos (não publicados) ao ser carregado.
_EXT = tldextract.TLDExtract(suffix_list_urls=((P / "dados/public_suffix_list.dat").as_uri(),),
                             cache_dir=str(P / "dados/cache_psl"), include_psl_private_domains=True)


def domain(u):
    h = urlsplit(u if "://" in u else "https://" + u).hostname or ""
    e = _EXT(h)
    return e.top_domain_under_public_suffix or h


R = P / "resultados/ampliado"
T = P / "teste_intocado"
O = P / "resultados/banca"
O.mkdir(exist_ok=True)
FIG = P.parent / "figuras"
FIG.mkdir(exist_ok=True)
SEEDS = [42, 43, 44]
GRADE = np.round(np.arange(0.05, 0.951, 0.01), 2)


def met(y, s, t=0.5):
    y = np.asarray(y, int)
    z = np.asarray(s) >= t
    tn, fp, fn, tp = confusion_matrix(y, z, labels=[0, 1]).ravel()
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    fb = lambda b: (1 + b * b) * p * r / (b * b * p + r) if p + r else 0.0
    return dict(
        precisao=p, recall=r, f1=fb(1), f2=fb(2), fpr=fp / (fp + tn) if fp + tn else 0.0,
        tp=int(tp), fp=int(fp), fn=int(fn), tn=int(tn),
    )


def base_models():
    return {
        "LR lexical": make_pipeline(StandardScaler(), LogisticRegression(max_iter=3000, random_state=42)),
        "Random Forest": RandomForestClassifier(
            n_estimators=400, min_samples_leaf=2, class_weight="balanced", random_state=42, n_jobs=2
        ),
        "SVM RBF": make_pipeline(StandardScaler(), SVC(probability=True, random_state=42)),
        "LR n-gramas": make_pipeline(
            TfidfVectorizer(analyzer="char", ngram_range=(3, 5), min_df=2, max_features=30000, sublinear_tf=True),
            LogisticRegression(max_iter=3000, random_state=42),
        ),
    }


def entrada(nome, X, urls):
    return urls if nome == "LR n-gramas" else X


class Stacking:
    """Empilhamento com OOF interno agrupado por domínio (evita vazamento entre níveis)."""

    def fit(self, X, urls, y, g):
        self.bases = base_models()
        meta = np.zeros((len(y), len(self.bases)))
        inner = StratifiedGroupKFold(5, shuffle=True, random_state=7).split(X, y, g)
        for tr, te in inner:
            for j, (n, m) in enumerate(self.bases.items()):
                xx = entrada(n, X, urls)
                meta[te, j] = clone(m).fit(xx.iloc[tr], y[tr]).predict_proba(xx.iloc[te])[:, 1]
        self.meta = LogisticRegression(max_iter=3000, random_state=42).fit(meta, y)
        self.fitted = {n: clone(m).fit(entrada(n, X, urls), y) for n, m in self.bases.items()}
        return self

    def predict_proba(self, X, urls):
        z = np.column_stack([m.predict_proba(entrada(n, X, urls))[:, 1] for n, m in self.fitted.items()])
        return self.meta.predict_proba(z)[:, 1]


def main():
    df = pd.read_csv(P / "dados/ampliacao/dataset_ampliado.csv")
    X = pd.DataFrame([url_features(u) for u in df.url])
    y = df.label.to_numpy(int)
    g = df.dominio.to_numpy()
    urls = df.url
    oof = pd.read_csv(R / "predicoes_oof.csv")
    res = {}

    # 3. Stacking na mesma validação cruzada 3x5 agrupada.
    linhas = []
    for rep, seed in enumerate(SEEDS, 1):
        s = np.zeros(len(df))
        dob = np.zeros(len(df), int)
        for k, (tr, te) in enumerate(StratifiedGroupKFold(5, shuffle=True, random_state=seed).split(X, y, g), 1):
            assert not set(g[tr]) & set(g[te])
            m = Stacking().fit(X.iloc[tr], urls.iloc[tr], y[tr], g[tr])
            s[te] = m.predict_proba(X.iloc[te], urls.iloc[te])
            dob[te] = k
        linhas += [dict(modelo="Stacking", repeticao=rep, linha=i, dobra=int(dob[i]), label=int(y[i]), score=float(s[i])) for i in range(len(df))]
        print("stacking rep", rep, met(y, s)["f1"], flush=True)
    oof = pd.concat([oof, pd.DataFrame(linhas)], ignore_index=True)
    oof[oof.modelo == "Stacking"].to_csv(O / "predicoes_oof_stacking.csv", index=False)

    # 1. Métricas a 0,5 (mesma agregação da Tabela 6: F1 média das 15 dobras;
    # demais médias das 3 repetições), agora com F2.
    cv = []
    for nome, z in oof.groupby("modelo", sort=False):
        porrep = [met(w.label, w.score) for _, w in z.groupby("repeticao")]
        f1dob = [met(w.label, w.score)["f1"] for _, w in z.groupby(["repeticao", "dobra"])]
        f2dob = [met(w.label, w.score)["f2"] for _, w in z.groupby(["repeticao", "dobra"])]
        ap = np.mean([average_precision_score(w.label, w.score) for _, w in z.groupby("repeticao")])
        cv.append(dict(modelo=nome, precisao=np.mean([m["precisao"] for m in porrep]), recall=np.mean([m["recall"] for m in porrep]),
                       f1=np.mean(f1dob), f1_dp=np.std(f1dob, ddof=1), f2=np.mean(f2dob), f2_dp=np.std(f2dob, ddof=1),
                       fpr=np.mean([m["fpr"] for m in porrep]), ap=ap))
    cv = pd.DataFrame(cv)
    cv.to_csv(O / "cv_com_f2.csv", index=False)
    res["cv"] = cv.to_dict("records")
    print(cv.round(3).to_string(index=False), flush=True)

    # 2. Limiar escolhido apenas nas OOF do PhishGuard (LR lexical).
    lr = oof[oof.modelo == "LR lexical"]
    grade = []
    for t in GRADE:
        ms = [met(w.label, w.score, t) for _, w in lr.groupby("repeticao")]
        grade.append(dict(limiar=t, **{k: np.mean([m[k] for m in ms]) for k in ["precisao", "recall", "f1", "f2", "fpr"]}))
    grade = pd.DataFrame(grade)
    grade.to_csv(O / "limiares_oof_lr.csv", index=False)
    t_f2 = float(grade.loc[grade.f2.idxmax(), "limiar"])
    # Menor limiar que mantém FPR <= 5% nas OOF: corta alarmes falsos e preserva o máximo de recall.
    t_fp = float(grade[grade.fpr <= 0.05].limiar.min())
    t_f1 = float(grade.loc[grade.f1.idxmax(), "limiar"])
    res["limiares"] = dict(padrao=0.5, max_f2=t_f2, fpr_5=t_fp, max_f1=t_f1)
    teste = pd.read_csv(T / "predicoes.csv")
    yt, st = teste.label.to_numpy(int), teste.score.to_numpy()
    pontos = []
    for rot, t in [("0,5 (protocolo)", 0.5), ("máx. F2 nas OOF", t_f2), ("FPR ≤ 5% nas OOF", t_fp), ("máx. F1 nas OOF", t_f1)]:
        g0 = grade.iloc[(grade.limiar - t).abs().argmin()]
        pontos.append(dict(criterio=rot, limiar=t, oof_precisao=g0.precisao, oof_recall=g0.recall, oof_f2=g0.f2, oof_fpr=g0.fpr,
                           **{"teste_" + k: v for k, v in met(yt, st, t).items()}))
    pontos = pd.DataFrame(pontos)
    pontos.to_csv(O / "limiares_aplicados_teste.csv", index=False)
    res["limiares_teste"] = pontos.to_dict("records")
    res["teste_ap"] = float(average_precision_score(yt, st))
    print(pontos.round(3).to_string(index=False), flush=True)

    # 4. RF e stacking no teste intocado (exploratório, depois da abertura do teste).
    Xt = pd.DataFrame([url_features(u) for u in teste.url])
    comp = {"PhishGuard (LR congelada)": st}
    rf = clone(base_models()["Random Forest"]).fit(X, y)
    comp["Random Forest"] = rf.predict_proba(Xt)[:, 1]
    comp["Stacking"] = Stacking().fit(X, urls, y, g).predict_proba(Xt, teste.url)
    cam = teste.tem_caminho.to_numpy(bool)
    expl = []
    for n, s in comp.items():
        expl.append(dict(modelo=n, **met(yt, s), ap=average_precision_score(yt, s),
                         recall_com_caminho=met(yt[cam], s[cam])["recall"], recall_sem_caminho=met(yt[~cam], s[~cam])["recall"]))
    expl = pd.DataFrame(expl)
    expl.to_csv(O / "teste_intocado_comparacao_exploratoria.csv", index=False)
    res["teste_comparacao"] = expl.to_dict("records")
    print(expl.round(3).to_string(index=False), flush=True)

    # 5a. Reamostragem do teste intocado em prevalências realistas (todos os 472 negativos).
    rng = np.random.default_rng(42)
    pos, neg = np.where(yt == 1)[0], np.where(yt == 0)[0]
    desb = []
    for prev in [0.5, 0.10, 0.05, 0.01]:
        npos = len(neg) if prev == 0.5 else max(1, round(len(neg) * prev / (1 - prev)))
        amostras = []
        for _ in range(2000):
            idx = np.concatenate([rng.choice(pos, npos, replace=False) if npos <= len(pos) else pos, neg])
            amostras.append(met(yt[idx], st[idx]))
        a = pd.DataFrame(amostras)
        r_, f_ = met(yt, st)["recall"], met(yt, st)["fpr"]
        prec_teor = r_ * prev / (r_ * prev + f_ * (1 - prev))
        desb.append(dict(prevalencia=prev, n_pos=npos, n_neg=len(neg), precisao=a.precisao.mean(), precisao_ic=list(a.precisao.quantile([.025, .975])),
                         precisao_teorica=prec_teor, recall=a.recall.mean(), f1=a.f1.mean(), f2=a.f2.mean(),
                         alarmes_falsos_por_1000=1000 * (1 - prev) * f_, golpes_detectados_por_1000=1000 * prev * r_))
    desb = pd.DataFrame(desb)
    desb.to_csv(O / "teste_desbalanceado_reamostragem.csv", index=False)
    res["desbalanceado_reamostragem"] = desb.to_dict("records")
    print(desb.round(3).to_string(index=False), flush=True)

    # 5b. Teste ampliado: páginas iniciais de domínios Tranco nunca usados.
    salvo = O / "tranco_extra_pontuado_sem_www.csv"
    if not (P / "dados/ampliacao/positivos_fontes.csv").exists() and salvo.exists():
        # Cópia pública: sem os feeds brutos, reutiliza a amostra sorteada na execução original.
        extra = pd.read_csv(salvo)[["rank", "dominio", "faixa"]]
        res["tranco_extra_composicao"] = extra.faixa.value_counts().to_dict()
    else:
        with zipfile.ZipFile(P / "dados/tranco.zip") as z:
            tr = pd.read_csv(io.BytesIO(z.read("top-1m.csv")), header=None, names=["rank", "dominio"])
        usados = set(pd.read_csv(R / "dominios_desenvolvimento.csv").dominio) | set(teste.dominio)
        usados |= set(pd.read_csv(P / "dados/ampliacao/amostra_tranco.csv").iloc[:, -1].astype(str))
        for arq in sorted((T / "coletas").glob("*/registro_negativos.csv")):
            usados |= set(pd.read_csv(arq).dominio.astype(str))
        feeds = set()
        for arq in sorted((T / "coletas").glob("*/positivos.csv")):
            feeds |= set(pd.read_csv(arq).dominio.astype(str))
        feeds |= set(pd.read_csv(P / "dados/ampliacao/positivos_fontes.csv").url.map(lambda u: str(urlsplit(str(u)).hostname)))
        tr = tr[~tr.dominio.isin(usados) & ~tr.dominio.isin(feeds)].copy()
        tr["faixa"] = np.select([tr.dominio.str.endswith(".br"), tr["rank"] <= 1000, tr["rank"] <= 100000], ["brasileiros", "1-1000", "1001-100000"], "100001-1000000")
        prop = teste[teste.label == 0].faixa.value_counts(normalize=True)
        alvo = round(len(pos) * 19) - len(neg)  # 5% de phishing no conjunto final
        quer = {f: round(alvo * p) for f, p in prop.items()}
        # A faixa 1-1000 tem poucos domínios livres; o que faltar vem da faixa 1001-100000.
        falta = max(0, quer["1-1000"] - (tr.faixa == "1-1000").sum())
        quer["1-1000"] -= falta
        quer["1001-100000"] += falta
        partes = [tr[tr.faixa == f].sample(n=n, random_state=42) for f, n in quer.items()]
        extra = pd.concat(partes, ignore_index=True)
        res["tranco_extra_composicao"] = {f: int(n) for f, n in quer.items()}
    modelo = joblib.load(R / "phishguard_ampliado.joblib")
    # A Tranco lista só o domínio; a forma escrita da URL muda o escore (o "www" baixa o risco).
    # Por isso as duas formas são avaliadas e relatadas como limites.
    amp, faixas = [], []
    for forma, pref in [("sem www", "https://"), ("com www", "https://www.")]:
        e = extra.copy()
        e["url"] = pref + e.dominio + "/"
        e["score"] = modelo.predict_proba(pd.DataFrame([url_features(u) for u in e.url]))[:, 1]
        e.to_csv(O / f"tranco_extra_pontuado_{forma.replace(' ', '_')}.csv", index=False)
        yb = np.concatenate([yt, np.zeros(len(e), int)])
        sb = np.concatenate([st, e.score.to_numpy()])
        for rot, t in [("0,5", 0.5), ("máx. F2 nas OOF", t_f2), ("FPR ≤ 5% nas OOF", t_fp)]:
            amp.append(dict(forma=forma, criterio=rot, limiar=t, n=len(yb), positivos=int(yb.sum()), prevalencia=yb.mean(), **met(yb, sb, t),
                            fpr_so_tranco_extra=float((e.score >= t).mean()), alarmes_falsos_por_1000=1000 * float((sb[yb == 0] >= t).mean()) * (1 - yb.mean()),
                            ap=float(average_precision_score(yb, sb))))
        faixas += [dict(forma=forma, faixa=f, n=int(len(z)), fpr=float((z.score >= 0.5).mean())) for f, z in e.groupby("faixa")]
    amp = pd.DataFrame(amp)
    amp.to_csv(O / "teste_desbalanceado_ampliado.csv", index=False)
    res["desbalanceado_ampliado"] = amp.to_dict("records")
    res["tranco_extra_fpr_por_faixa"] = faixas
    print(amp.round(3).to_string(index=False), flush=True)

    # 6. Falsos positivos do teste intocado: contribuição de cada atributo na LR congelada.
    sc, lrm = modelo.named_steps["standardscaler"], modelo.named_steps["logisticregression"]
    contrib = pd.DataFrame(sc.transform(Xt) * lrm.coef_[0], columns=Xt.columns)
    fp = teste[(yt == 0) & (st >= 0.5)].copy()
    fp["porta_explicita"] = fp.url.str.contains(r"://[^/]+:\d+")
    fp["principais_atributos"] = [", ".join(contrib.loc[i].sort_values(ascending=False).head(3).index) for i in fp.index]
    fp.sort_values("score", ascending=False).to_csv(O / "falsos_positivos_teste.csv", index=False)
    negt = teste[yt == 0]
    res["fp"] = dict(
        total=int(len(fp)), dominios=int(fp.dominio.nunique()),
        por_faixa=fp.faixa.value_counts().to_dict(), negativos_por_faixa=negt.faixa.value_counts().to_dict(),
        por_tipo=fp.tipo_pagina.value_counts().to_dict(), negativos_por_tipo=negt.tipo_pagina.value_counts().to_dict(),
        porta_443_negativos=int(negt.url.str.contains(":443").sum()), porta_443_fp=int(fp.url.str.contains(":443").sum()),
        atributo_mais_frequente=pd.Series(", ".join(fp.principais_atributos).split(", ")).value_counts().head(8).to_dict(),
        media_contrib_fp=contrib.loc[fp.index].mean().sort_values(ascending=False).head(6).to_dict(),
        media_contrib_vn=contrib.loc[teste[(yt == 0) & (st < 0.5)].index].mean().sort_values(ascending=False).head(6).to_dict(),
    )
    fn = teste[(yt == 1) & (st < 0.5)]
    res["fn"] = dict(total=int(len(fn)), com_caminho=int(fn.tem_caminho.sum()), por_fonte=fn.fonte.value_counts().to_dict())

    # Figura: curva precisão x recall (OOF e teste) e métricas por limiar.
    from matplotlib.ticker import FuncFormatter
    plt.rcParams.update({"font.size": 10, "axes.labelsize": 10.5, "legend.fontsize": 8.5})
    virgula = FuncFormatter(lambda v, _: f"{v:.1f}".replace(".", ","))
    fig, ax = plt.subplots(1, 2, figsize=(8.6, 3.7))
    cores = {"LR lexical": "#1f5fa8", "Random Forest": "#888888", "Stacking": "#d9822b"}
    for n, c in cores.items():
        z = oof[(oof.modelo == n) & (oof.repeticao == 1)]
        p_, r_, _ = precision_recall_curve(z.label, z.score)
        ax[0].plot(r_, p_, color=c, lw=1.4, ls="--" if n != "LR lexical" else "-",
                   label=("PhishGuard" if n == "LR lexical" else n) + " (validação cruzada)")
    p_, r_, _ = precision_recall_curve(yt, st)
    ax[0].plot(r_, p_, color="#1f5fa8", lw=2.2, ls=":", label="PhishGuard (teste intocado)")
    for t, mk in [(0.5, "o"), (t_f2, "s"), (t_fp, "^")]:
        m_ = met(yt, st, t)
        ax[0].plot(m_["recall"], m_["precisao"], mk, color="#1f5fa8", ms=7, mfc="white", mew=1.6)
    ax[0].set(xlabel="Recall", ylabel="Precisão", xlim=(0, 1.01), ylim=(0.45, 1.01))
    ax[0].legend(loc="lower left", framealpha=.9)
    ax[0].grid(alpha=.25)
    for k, c, rot in [("recall", "#1f5fa8", "Recall"), ("precisao", "#2e8b57", "Precisão"), ("f2", "#d9822b", "F2"), ("fpr", "#b22222", "FPR")]:
        ax[1].plot(grade.limiar, grade[k], color=c, label=rot, lw=1.6)
    for t, ls in [(0.5, "-"), (t_f2, "--"), (t_fp, ":")]:
        ax[1].axvline(t, color="k", ls=ls, lw=.9)
    ax[1].set(xlabel="Limiar de decisão", ylabel="Valor na validação cruzada", ylim=(0, 1.01))
    ax[1].legend(loc="center right", framealpha=.9)
    for a_ in ax:
        a_.xaxis.set_major_formatter(virgula)
        a_.yaxis.set_major_formatter(virgula)
    ax[1].grid(alpha=.25)
    fig.tight_layout()
    fig.savefig(FIG / "banca_pr_limiar.pdf")
    plt.close(fig)

    (O / "resumo.json").write_text(json.dumps(res, ensure_ascii=False, indent=2, default=float), encoding="utf-8")


if __name__ == "__main__":
    main()

"""Redesenha as figuras de curvas com vírgula decimal e rótulos acentuados.

Usa apenas previsões e tabelas já salvas (primeira repetição, fora da dobra);
não treina modelos nem recalcula métricas reportadas. As configurações das
curvas (seis grupos por quantis na calibração, 101 limiares) são as mesmas de
``avaliacao_repetida.py`` e ``experimento_ampliado.py``.
"""

from pathlib import Path

import matplotlib
import pandas as pd
from sklearn.calibration import calibration_curve
from sklearn.metrics import precision_recall_curve

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.ticker import FuncFormatter  # noqa: E402

BASE = Path(__file__).resolve().parent
RES = BASE / "resultados"
FIG = BASE.parent / "figuras"
ROTULOS = {"precisao": "Precisão", "recall": "Recall", "f1": "F1", "fpr": "FPR"}
VIRGULA = FuncFormatter(lambda v, _: f"{v:.1f}".replace(".", ","))


def formatar(ax) -> None:
    ax.xaxis.set_major_formatter(VIRGULA)
    ax.yaxis.set_major_formatter(VIRGULA)


def pr_calibracao(previsoes: Path, coluna_rotulo: str, destino: Path, titulos: bool) -> None:
    dados = pd.read_csv(previsoes)
    dados = dados[dados.repeticao == 1].sort_values("linha")
    fig, (ax_pr, ax_cal) = plt.subplots(1, 2, figsize=(10, 4))
    for nome, grupo in dados.groupby("modelo", sort=False):
        y, s = grupo[coluna_rotulo].to_numpy(), grupo.score.to_numpy()
        precisao, recall, _ = precision_recall_curve(y, s)
        ax_pr.plot(recall, precisao, label=nome)
        frac, media = calibration_curve(y, s, n_bins=6, strategy="quantile")
        ax_cal.plot(media, frac, "o-", label=nome)
    ax_pr.set(xlabel="Recall", ylabel="Precisão", ylim=(0, 1.03))
    ax_cal.plot([0, 1], [0, 1], "k--", linewidth=1)
    ax_cal.set(xlabel="Score médio previsto", ylabel="Fração observada de phishing")
    if titulos:
        ax_pr.set_title("Precisão–recall")
        ax_cal.set_title("Calibração")
    ax_pr.legend(fontsize=7)
    for ax in (ax_pr, ax_cal):
        formatar(ax)
    fig.tight_layout()
    fig.savefig(destino)
    plt.close(fig)


def limiares(tabela: Path, modelos: list[str], destino: Path) -> None:
    dados = pd.read_csv(tabela)
    fig, eixos = plt.subplots(
        1, len(modelos), figsize=(4 * len(modelos) if len(modelos) > 1 else 6, 3.5)
    )
    eixos = eixos if len(modelos) > 1 else [eixos]
    for ax, nome in zip(eixos, modelos):
        linhas = dados[dados.modelo == nome]
        for coluna, rotulo in ROTULOS.items():
            ax.plot(linhas.limiar, linhas[coluna], label=rotulo)
        ax.axvline(0.5, color="grey", linestyle=":", linewidth=1)
        ax.set(title=nome, xlabel="Limiar", ylabel="Valor da métrica", ylim=(-0.02, 1.03))
        ax.legend(fontsize=7)
        formatar(ax)
    fig.tight_layout()
    fig.savefig(destino)
    plt.close(fig)


def main() -> None:
    pr_calibracao(
        RES / "avaliacao_repetida/predicoes_oof.csv", "rotulo", FIG / "pr_calibracao.pdf", False
    )
    limiares(
        RES / "avaliacao_repetida/limiares.csv",
        ["Regressão Logística", "Random Forest", "SVM (RBF)"],
        FIG / "curvas_limiares.pdf",
    )
    pr_calibracao(
        RES / "ampliado/predicoes_oof.csv", "label", FIG / "ampliado_pr_calibracao.pdf", True
    )
    limiares(RES / "ampliado/limiares.csv", ["LR lexical"], FIG / "ampliado_limiares.pdf")


if __name__ == "__main__":
    main()

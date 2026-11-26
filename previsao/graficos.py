"""Gráficos do README em docs/, feitos só a partir dos CSVs de saidas/."""
from pathlib import Path
from statistics import NormalDist

import matplotlib

matplotlib.use("Agg")  # só grava arquivo, sem abrir janela
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

RAIZ = Path(__file__).resolve().parent.parent
SAIDAS, DOCS = RAIZ / "saidas", RAIZ / "docs"
NOMES = {"modelo": "Modelo", "media4": "Média das 4 últimas",
         "ultima": "Última semana", "ano_anterior": "Mesma semana do ano anterior"}
AZUL, LARANJA, CINZA = "#257de0", "#f47230", "#b8b8b8"
TEXTO, TEXTO2, GRADE = "#191919", "#666666", "#e6e6e6"
MESES = "jan fev mar abr mai jun jul ago set out nov dez".split()
PRODUTO_EXEMPLO = "22423"  # REGENCY CAKESTAND 3 TIER, o de maior receita

plt.rcParams.update({
    "font.size": 11, "text.color": TEXTO, "axes.labelcolor": TEXTO2,
    "xtick.color": TEXTO2, "ytick.color": TEXTO2, "axes.edgecolor": GRADE,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.titlesize": 12, "axes.titleweight": "bold", "axes.titlelocation": "left",
    "figure.facecolor": "white", "savefig.dpi": 160, "savefig.bbox": "tight",
})


def pct(x):
    return f"{x:.1%}".replace(".", ",")


def barras(ax, valores: pd.Series, titulo: str, fmt, meta: float | None = None):
    """Uma barra por método, o modelo em destaque e o valor escrito na ponta."""
    v = valores.reindex(list(NOMES))[::-1]
    ax.barh(range(len(v)), v.values, height=0.55,
            color=[AZUL if m == "modelo" else CINZA for m in v.index])
    ax.set_yticks(range(len(v)), [NOMES[m] for m in v.index])
    for y, x in enumerate(v.values):
        ax.annotate(fmt(x), (x, y), xytext=(5 if x >= 0 else -5, 0), textcoords="offset points",
                    ha="left" if x >= 0 else "right", va="center",
                    bbox={"fc": "white", "ec": "none", "pad": 1})  # o rótulo fica por cima da linha da meta
    ax.axvline(0, color=TEXTO2, lw=0.8)
    if meta is not None:
        ax.axvline(meta, color=TEXTO, lw=1, ls="--")
        ax.annotate(f"meta: até {pct(meta).replace(',0', '')}", (meta, -0.45), xytext=(4, 0),
                    textcoords="offset points", va="top", fontsize=10, color=TEXTO2)
    ax.set_title(titulo, fontsize=11)
    ax.tick_params(left=False)
    ax.xaxis.set_visible(False)
    ax.spines[["bottom", "left"]].set_visible(False)
    ax.margins(x=0.25)


def comparar(painel1, painel2, titulo: str, destino: Path):
    fig, (a, b) = plt.subplots(1, 2, figsize=(10, 3.2), sharey=True)
    barras(a, *painel1)
    barras(b, *painel2)
    b.tick_params(labelleft=False)
    fig.suptitle(titulo, x=0.01, ha="left", fontweight="bold", fontsize=13)
    fig.tight_layout()
    fig.savefig(destino)
    plt.close(fig)


def faixa(bt: pd.DataFrame, previsao: pd.DataFrame, metodo="modelo", cobertura=0.90):
    """Faixa da previsão: ± z × RMSE do backtest no mesmo produto e horizonte."""
    z = NormalDist().inv_cdf(0.5 + cobertura / 2)
    rmse = ((bt[metodo] - bt["real"]) ** 2).groupby([bt["codigo"], bt["h"]]).mean() ** 0.5
    r = previsao.join(rmse.rename("rmse"), on=["codigo", "h"])["rmse"]
    return (previsao[metodo] - z * r).clip(lower=0), previsao[metodo] + z * r


def serie(ax, demanda, bt, previsao, codigo, nome):
    hist = demanda[demanda["codigo"] == codigo].set_index("semana")["demanda"].iloc[-40:]
    b1 = bt[(bt["codigo"] == codigo) & (bt["h"] == 1)].set_index("alvo")
    fut = previsao[previsao["codigo"] == codigo]
    baixo, alto = faixa(bt, fut)

    ax.plot(hist.index, hist.values, color=TEXTO, lw=2, label="Real")
    ax.plot(b1.index, b1["media4"], color=LARANJA, lw=2, label="Média das 4 últimas (1 semana à frente)")
    ax.plot(b1.index, b1["modelo"], color=AZUL, lw=2, label="Modelo (1 semana à frente)")
    ax.fill_between(fut["alvo"], baixo, alto, color=AZUL, alpha=0.15, lw=0,
                    label="Faixa de 90% do modelo")
    ax.plot(fut["alvo"], fut["modelo"], color=AZUL, lw=2, ls="--", marker="o", ms=4,
            label="Modelo: próximas 4 semanas")
    ax.axvline(hist.index[-1], color=TEXTO2, lw=0.8, ls=":")
    ax.annotate("última semana\ncom dados", (hist.index[-1], ax.get_ylim()[1]), xytext=(-4, -4),
                textcoords="offset points", ha="right", va="top", fontsize=9, color=TEXTO2)
    natal = fut[fut["alvo"].dt.isocalendar().week == 52]
    if len(natal):
        ax.annotate("Natal: loja fechada\nnos anos anteriores", (natal["alvo"].iat[0], natal["modelo"].iat[0]),
                    xytext=(-50, 20), textcoords="offset points", ha="right", fontsize=9, color=TEXTO2,
                    arrowprops={"arrowstyle": "-", "color": TEXTO2, "lw": 0.8})
    ax.set_title(f"{nome.capitalize()}: real, previsões do backtest e próximas 4 semanas", fontsize=12)
    ax.set_ylabel("unidades por semana")
    ax.grid(axis="y", color=GRADE)
    ax.xaxis.set_major_locator(mdates.MonthLocator())
    ax.xaxis.set_major_formatter(lambda x, _: (d := mdates.num2date(x)) and f"{MESES[d.month - 1]}/{d:%y}")
    ax.legend(loc="upper left", bbox_to_anchor=(0, -0.08), ncol=3, frameon=False, fontsize=9)


def main(destino: Path = DOCS):
    ler = lambda nome, **kw: pd.read_csv(SAIDAS / f"{nome}.csv", dtype={"codigo": str}, **kw)
    m = ler("metricas").set_index("metodo")
    estoque = ler("estoque")
    produtos = ler("produtos").set_index("codigo")
    bt = ler("backtest", parse_dates=["origem", "alvo"])
    previsao = ler("previsao", parse_dates=["origem", "alvo"])
    demanda = ler("demanda_semanal", parse_dates=["semana"])
    destino.mkdir(exist_ok=True)

    comparar((m["wape"], "WAPE (menor é melhor)", pct),
             (m["vies"], "Viés (negativo = previu abaixo)", pct),
             "Erro de previsão no backtest: 13 semanas, set a nov/2011, 50 produtos",
             destino / "01_metodos.png")

    fig, ax = plt.subplots(figsize=(10, 4.6))
    serie(ax, demanda, bt, previsao, PRODUTO_EXEMPLO, produtos.loc[PRODUTO_EXEMPLO, "descricao"])
    fig.tight_layout()
    fig.savefig(destino / "02_previsao.png")
    plt.close(fig)

    total = estoque.groupby("metodo").agg(valor=("valor_seguranca", "sum"),
                                          nivel=("nivel_atingido", "mean"))
    comparar((total["valor"] / 1000, "Estoque de segurança parado (£ mil)",
              lambda x: f"£{x:.1f} mil".replace(".", ",")),
             (1 - total["nivel"], "Janelas em que faltou produto", pct, 0.05),
             "Estoque de segurança para 95% com reposição em 2 semanas, 50 produtos",
             destino / "03_estoque.png")


if __name__ == "__main__":
    main()

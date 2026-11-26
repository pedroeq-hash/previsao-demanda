"""Roda tudo a partir de dados/vendas.parquet e grava os CSVs de saidas/."""
from pathlib import Path

import pandas as pd

from previsao.avaliar import metricas
from previsao.baixar import baixar
from previsao.limpar import limpar
from previsao.modelos import backtest
from previsao.semanal import escolher_produtos, semanal

SAIDAS = Path(__file__).resolve().parent.parent / "saidas"


def main():
    vendas = limpar(pd.read_parquet(baixar()))
    demanda = semanal(vendas)
    produtos = escolher_produtos(vendas, demanda)
    demanda = demanda[demanda["codigo"].isin(produtos["codigo"])]
    Y = demanda.pivot(index="semana", columns="codigo", values="demanda")
    bt = backtest(Y)

    SAIDAS.mkdir(exist_ok=True)
    produtos.to_csv(SAIDAS / "produtos.csv", index=False)
    demanda.to_csv(SAIDAS / "demanda_semanal.csv", index=False)
    bt.round(2).to_csv(SAIDAS / "backtest.csv", index=False)
    for nome, por in [("metricas", []), ("metricas_horizonte", ["h"]),
                      ("metricas_produto", ["codigo"])]:
        metricas(bt, por).round(4).to_csv(SAIDAS / f"{nome}.csv", index=False)

    print(metricas(bt).to_string(index=False))
    print(metricas(bt, ["h"]).pivot(index="h", columns="metodo", values="wape").round(3))


if __name__ == "__main__":
    main()

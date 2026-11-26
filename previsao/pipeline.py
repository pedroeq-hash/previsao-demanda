"""Roda tudo a partir de dados/vendas.parquet e grava os CSVs de saidas/."""
from pathlib import Path

import pandas as pd

from previsao import graficos
from previsao.avaliar import metricas
from previsao.baixar import baixar
from previsao.estoque import estoque_seguranca, ponto_pedido
from previsao.limpar import limpar
from previsao.modelos import METODOS, backtest, prever
from previsao.semanal import escolher_produtos, semanal

SAIDAS = Path(__file__).resolve().parent.parent / "saidas"


def main():
    vendas = limpar(pd.read_parquet(baixar()))
    demanda = semanal(vendas)
    produtos = escolher_produtos(vendas, demanda)
    demanda = demanda[demanda["codigo"].isin(produtos["codigo"])]
    Y = demanda.pivot(index="semana", columns="codigo", values="demanda")
    bt = backtest(Y)
    # Previsão de verdade: a partir da última semana, para o ponto de pedido de hoje.
    previsao = prever(Y, Y.index[-1])[["origem", "codigo", "h", "alvo", *METODOS]]
    unidades = vendas.groupby("codigo")["quantidade"].sum()
    produtos["preco_medio"] = (produtos["receita"] / produtos["codigo"].map(unidades)).round(2)
    estoque = ponto_pedido(previsao, estoque_seguranca(bt)).merge(
        produtos[["codigo", "preco_medio"]], on="codigo")
    estoque["valor_seguranca"] = estoque["estoque_seguranca"] * estoque["preco_medio"]

    SAIDAS.mkdir(exist_ok=True)
    previsao.round(2).to_csv(SAIDAS / "previsao.csv", index=False)
    estoque.drop(columns=["origem", "preco_medio"]).round(3).to_csv(
        SAIDAS / "estoque.csv", index=False)
    produtos.to_csv(SAIDAS / "produtos.csv", index=False)
    demanda.to_csv(SAIDAS / "demanda_semanal.csv", index=False)
    bt.round(2).to_csv(SAIDAS / "backtest.csv", index=False)
    for nome, por in [("metricas", []), ("metricas_horizonte", ["h"]),
                      ("metricas_produto", ["codigo"])]:
        metricas(bt, por).round(6).to_csv(SAIDAS / f"{nome}.csv", index=False)

    print(metricas(bt).to_string(index=False))
    print(metricas(bt, ["h"]).pivot(index="h", columns="metodo", values="wape").round(3))
    print(estoque.groupby("metodo").agg(
        estoque_seguranca=("estoque_seguranca", "sum"), valor_seguranca=("valor_seguranca", "sum"),
        nivel_atingido=("nivel_atingido", "mean")).round(3))
    graficos.main()


if __name__ == "__main__":
    main()

"""Demanda semanal por produto, só dos produtos com venda regular."""
import pandas as pd

N_PRODUTOS = 50
MIN_SEMANAS_COM_VENDA = 0.8


def semanal(vendas: pd.DataFrame) -> pd.DataFrame:
    """Uma linha por produto e semana (começando na segunda), com zero onde não houve venda.

    A primeira e a última semana da base são parciais e saem.
    """
    v = vendas.assign(semana=vendas["data"].dt.to_period("W-SUN").dt.start_time)
    semanas = pd.date_range(v["semana"].min(), v["semana"].max(), freq="W-MON")[1:-1]
    q = v.groupby(["codigo", "semana"])["quantidade"].sum()
    grade = pd.MultiIndex.from_product([q.index.levels[0], semanas], names=["codigo", "semana"])
    return q.reindex(grade, fill_value=0).rename("demanda").reset_index()


def escolher_produtos(vendas: pd.DataFrame, demanda: pd.DataFrame,
                      n: int = N_PRODUTOS, minimo: float = MIN_SEMANAS_COM_VENDA) -> pd.DataFrame:
    """Os n produtos de maior receita entre os que venderam em pelo menos `minimo` das semanas."""
    regular = demanda.groupby("codigo")["demanda"].apply(lambda s: (s > 0).mean()) >= minimo
    receita = (vendas["quantidade"] * vendas["preco"]).groupby(vendas["codigo"]).sum()
    top = receita[regular[regular].index].nlargest(n)
    nomes = vendas[vendas["codigo"].isin(top.index)].groupby("codigo")["descricao"].agg(
        lambda s: s.mode().iat[0])
    return pd.DataFrame({"codigo": top.index, "descricao": nomes[top.index].values,
                         "receita": top.values.round(2)})

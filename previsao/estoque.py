"""Estoque de segurança e ponto de pedido a partir do erro do backtest.

Só pandas e biblioteca padrão: o app recalcula isto sem scikit-learn.
"""
from statistics import NormalDist

import numpy as np
import pandas as pd

PRAZO = 2      # semanas entre fazer o pedido e a mercadoria chegar
NIVEL = 0.95   # chance de não faltar durante o prazo


def no_prazo(prev: pd.DataFrame, prazo: int = PRAZO) -> pd.DataFrame:
    """Previsão (e real, se houver) somada nas `prazo` semanas após cada origem, por método.

    Só janelas completas: a origem precisa ter todos os horizontes de 1 a `prazo`.
    """
    p = prev[prev["h"] <= prazo].drop(columns=["h", "alvo"])
    g = p.groupby(["origem", "codigo"])
    soma = g.sum()[g.size() == prazo].reset_index()
    ids = [c for c in ["origem", "codigo", "real"] if c in soma]
    return soma.melt(id_vars=ids, var_name="metodo", value_name="previsto")


def estoque_seguranca(bt: pd.DataFrame, prazo: int = PRAZO, nivel: float = NIVEL) -> pd.DataFrame:
    """Por método e produto: estoque de segurança = z × RMSE do erro no prazo.

    `nivel_atingido` é a fração das janelas do backtest em que o real coube em
    previsão + estoque de segurança. São as mesmas janelas usadas para calibrar:
    isso testa a aproximação normal, não o futuro.
    """
    z = NormalDist().inv_cdf(nivel)
    j = no_prazo(bt, prazo)
    j["erro"] = j["real"] - j["previsto"]
    es = z * np.sqrt((j["erro"] ** 2).groupby([j["metodo"], j["codigo"]]).mean())
    j = j.join(es.rename("es"), on=["metodo", "codigo"])
    atingido = (j["erro"] <= j["es"]).groupby([j["metodo"], j["codigo"]]).mean()
    return pd.DataFrame({"estoque_seguranca": es, "nivel_atingido": atingido}).reset_index()


def faixa(bt: pd.DataFrame, previsao: pd.DataFrame, metodo="modelo", cobertura=0.90):
    """Faixa da previsão: ± z × RMSE do backtest no mesmo produto e horizonte."""
    z = NormalDist().inv_cdf(0.5 + cobertura / 2)
    rmse = ((bt[metodo] - bt["real"]) ** 2).groupby([bt["codigo"], bt["h"]]).mean() ** 0.5
    r = previsao.join(rmse.rename("rmse"), on=["codigo", "h"])["rmse"]
    return (previsao[metodo] - z * r).clip(lower=0), previsao[metodo] + z * r


def ponto_pedido(previsao: pd.DataFrame, es: pd.DataFrame, prazo: int = PRAZO) -> pd.DataFrame:
    """Ponto de pedido = previsão no prazo + estoque de segurança (pedir quando o estoque chegar nele)."""
    p = no_prazo(previsao, prazo).merge(es, on=["metodo", "codigo"])
    return p.assign(ponto_pedido=p["previsto"] + p["estoque_seguranca"])

import numpy as np
import pandas as pd
import pytest

from previsao.avaliar import metricas
from previsao.modelos import backtest, exemplos, prever


def demanda(semanas=70, produtos=3, semente=0):
    rng = np.random.default_rng(semente)
    idx = pd.date_range("2010-01-04", periods=semanas, freq="W-MON", name="semana")
    cols = pd.Index([f"P{i}" for i in range(produtos)], name="codigo")
    return pd.DataFrame(rng.poisson(20, (semanas, produtos)).astype(float), idx, cols)


def test_modelo_nao_ve_o_futuro():
    Y = demanda()
    origem = Y.index[50]
    futuro_mudado = Y.copy()
    futuro_mudado.loc[futuro_mudado.index > origem] *= 1000
    a, b = prever(Y, origem), prever(futuro_mudado, origem)
    cols = ["ultima", "media4", "ano_anterior", "modelo"]
    pd.testing.assert_frame_equal(a[cols].reset_index(drop=True), b[cols].reset_index(drop=True))
    assert (a["alvo"] > origem).all()


def test_bases_calculadas_a_mao():
    Y = pd.DataFrame({"P0": np.arange(60.0)},
                     pd.date_range("2010-01-04", periods=60, freq="W-MON", name="semana"))
    Y.columns.name = "codigo"
    ex = exemplos(Y).set_index(["origem", "h"])
    o = Y.index[55]  # valor 55
    assert ex.loc[(o, 1), "ultima"] == 55
    assert ex.loc[(o, 1), "media4"] == (52 + 53 + 54 + 55) / 4
    assert ex.loc[(o, 1), "ano_anterior"] == 56 - 52  # alvo é a semana 56
    assert ex.loc[(o, 3), "ano_anterior"] == 58 - 52
    assert ex.loc[(o, 3), "real"] == 58


def test_backtest_cobre_so_as_semanas_de_teste():
    Y = demanda()
    bt = backtest(Y, semanas_teste=5)
    assert set(bt["alvo"]) == set(Y.index[-5:])
    assert (bt["origem"] < bt["alvo"]).all()
    assert len(bt) == 3 * (5 + 4 + 3 + 2)  # h=1 tem 5 alvos, h=4 só 2


def test_wape_e_vies_a_mao():
    bt = pd.DataFrame({"origem": 0, "codigo": "P0", "h": 1, "alvo": [1, 2, 3],
                       "real": [10, 0, 10], "ultima": [8, 2, 13], "media4": 0,
                       "ano_anterior": 0, "modelo": 0})
    m = metricas(bt).set_index("metodo")
    assert m.loc["ultima", "wape"] == pytest.approx(7 / 20)
    assert m.loc["ultima", "vies"] == pytest.approx(3 / 20)

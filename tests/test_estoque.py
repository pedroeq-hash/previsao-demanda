import pandas as pd
import pytest

from previsao.estoque import estoque_seguranca, no_prazo, ponto_pedido

Z95 = 1.6448536  # NormalDist().inv_cdf(0.95)


def backtest_a_mao():
    """4 origens, prazo 2. Erros no prazo (real - previsto): 6, 0, 0, 0 → RMSE = 3."""
    linhas = []
    for o, real_h1 in enumerate([16, 10, 10, 10]):
        linhas += [{"origem": o, "codigo": "P0", "h": 1, "alvo": o + 1, "real": real_h1, "m": 10},
                   {"origem": o, "codigo": "P0", "h": 2, "alvo": o + 2, "real": 10, "m": 10}]
    linhas.append({"origem": 9, "codigo": "P0", "h": 1, "alvo": 10, "real": 99, "m": 0})  # janela incompleta
    return pd.DataFrame(linhas)


def test_soma_no_prazo_ignora_janela_incompleta():
    j = no_prazo(backtest_a_mao())
    assert list(j["origem"]) == [0, 1, 2, 3]
    assert list(j["real"]) == [26, 20, 20, 20]
    assert (j["previsto"] == 20).all()


def test_estoque_de_seguranca_e_nivel_atingido():
    es = estoque_seguranca(backtest_a_mao()).iloc[0]
    assert es["estoque_seguranca"] == pytest.approx(Z95 * 3)   # 4,93 unidades
    assert es["nivel_atingido"] == 0.75                        # o erro de 6 não coube


def test_ponto_de_pedido():
    es = estoque_seguranca(backtest_a_mao())
    futuro = pd.DataFrame({"origem": 20, "codigo": "P0", "h": [1, 2, 3],
                           "alvo": [21, 22, 23], "m": [10, 12, 50]})
    pp = ponto_pedido(futuro, es).iloc[0]
    assert pp["ponto_pedido"] == pytest.approx(22 + Z95 * 3)   # semana 3 fica fora do prazo

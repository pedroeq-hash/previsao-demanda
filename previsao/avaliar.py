"""Métricas do backtest: WAPE e viés, por método e pelo recorte que se quiser."""
import pandas as pd

from previsao.modelos import METODOS


def metricas(bt: pd.DataFrame, por: list[str] = ()) -> pd.DataFrame:
    """WAPE = soma do erro absoluto / soma do real. Viés > 0: previsão acima do real."""
    longo = bt.melt(id_vars=["origem", "codigo", "h", "alvo", "real"], value_vars=METODOS,
                    var_name="metodo", value_name="previsao")
    longo = longo.assign(erro=longo["previsao"] - longo["real"])
    g = longo.assign(erro_abs=longo["erro"].abs()).groupby(["metodo", *por])
    soma = g[["real", "erro", "erro_abs"]].sum()
    return pd.DataFrame({"wape": soma["erro_abs"] / soma["real"],
                         "vies": soma["erro"] / soma["real"]}).reset_index()

"""Previsão semanal por produto: três bases simples e um HistGradientBoosting global."""
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor

HORIZONTES = (1, 2, 3, 4)
SEMANAS_TESTE = 13
BASES = ["ultima", "media4", "ano_anterior"]
METODOS = BASES + ["modelo"]
VARIAVEIS = ["produto", "h", "semana_ano", "lag1", "lag2", "lag3", "lag4",
             "media4", "media13", "ano_anterior"]


def exemplos(Y: pd.DataFrame, horizontes=HORIZONTES) -> pd.DataFrame:
    """Uma linha por (origem, produto, horizonte) com o que se sabia na origem.

    Y tem as semanas nas linhas e os produtos nas colunas. `real` é a demanda
    da semana-alvo (origem + h), vazia quando ela passa do fim de Y.
    """
    partes = []
    for h in horizontes:
        f = {f"lag{k}": Y.shift(k - 1) for k in range(1, 5)}
        f["media4"] = Y.rolling(4).mean()
        f["media13"] = Y.rolling(13).mean()
        f["ano_anterior"] = Y.shift(52 - h)  # mesma semana do ano anterior à semana-alvo
        f["real"] = Y.shift(-h)
        d = pd.concat(f, axis=1).stack(future_stack=True).reset_index()
        partes.append(d.rename(columns={d.columns[0]: "origem"}).assign(h=h))
    ex = pd.concat(partes, ignore_index=True)
    ex["alvo"] = ex["origem"] + pd.to_timedelta(7 * ex["h"], unit="D")
    ex["semana_ano"] = ex["alvo"].dt.isocalendar().week.astype(int)
    ex["produto"] = pd.Categorical(ex["codigo"], categories=Y.columns)
    ex["ultima"] = ex["lag1"]
    return ex


def prever(Y: pd.DataFrame, origem: pd.Timestamp, semente: int = 0) -> pd.DataFrame:
    """Previsões de 1 a 4 semanas à frente feitas na `origem`, vendo só o histórico até ela."""
    ex = exemplos(Y.loc[:origem])
    treino = ex.dropna(subset=["real"])
    alvo = ex[ex["origem"] == origem].drop(columns="real")
    # Poisson: demanda é contagem, não negativa e com variância que cresce com o nível.
    modelo = HistGradientBoostingRegressor(loss="poisson", categorical_features="from_dtype",
                                           random_state=semente)
    modelo.fit(treino[VARIAVEIS], treino["real"])
    return alvo.assign(modelo=modelo.predict(alvo[VARIAVEIS]))


def backtest(Y: pd.DataFrame, semanas_teste: int = SEMANAS_TESTE) -> pd.DataFrame:
    """Origem móvel: as previsões das últimas `semanas_teste` semanas, com o real ao lado."""
    origens = Y.index[-semanas_teste - 1:-1]
    prev = pd.concat([prever(Y, o) for o in origens], ignore_index=True)
    real = Y.stack().rename("real")
    prev = prev.join(real, on=["alvo", "codigo"], how="inner")
    return prev[["origem", "codigo", "h", "alvo", "real", *METODOS]]

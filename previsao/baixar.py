"""Baixa o Online Retail II (UCI, CC BY 4.0) e guarda as vendas em dados/vendas.parquet."""
import io
import urllib.request
import zipfile
from pathlib import Path

import pandas as pd

URL = "https://archive.ics.uci.edu/static/public/502/online+retail+ii.zip"
DADOS = Path(__file__).resolve().parent.parent / "dados"
COLUNAS = {"Invoice": "fatura", "StockCode": "codigo", "Description": "descricao",
           "Quantity": "quantidade", "InvoiceDate": "data", "Price": "preco",
           "Customer ID": "cliente", "Country": "pais"}


def sem_sobreposicao(ano1: pd.DataFrame, ano2: pd.DataFrame) -> list[pd.DataFrame]:
    """As duas abas repetem os dias 01 a 09/12/2010: fica só a versão da segunda."""
    return [ano1[ano1["InvoiceDate"] < ano2["InvoiceDate"].min()], ano2]


def baixar() -> Path:
    destino = DADOS / "vendas.parquet"
    if destino.exists():
        return destino
    DADOS.mkdir(exist_ok=True)
    zip_path = DADOS / "online_retail_II.zip"
    if not zip_path.exists():
        urllib.request.urlretrieve(URL, zip_path)
    with zipfile.ZipFile(zip_path) as z:
        xlsx = next(n for n in z.namelist() if n.endswith(".xlsx"))
        abas = pd.read_excel(io.BytesIO(z.read(xlsx)), sheet_name=None,
                             dtype={"Invoice": str, "StockCode": str, "Description": str})
    vendas = pd.concat(sem_sobreposicao(*abas.values()), ignore_index=True).rename(columns=COLUNAS)
    vendas.to_parquet(destino, index=False)
    return destino


if __name__ == "__main__":
    print(baixar())

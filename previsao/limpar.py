"""Regras de limpeza: o que sobra é demanda de produto (pedidos que aconteceram)."""
import pandas as pd

# Produto = 5 dígitos, às vezes com letras de variação (85123A). Fica de fora:
# frete (POST, DOT, C2), taxas, ajustes, descontos, vales-presente e testes.
CODIGO_PRODUTO = r"^\d{5}[A-Za-z]*$"
JANELA_ERRO = pd.Timedelta("1D")


def pedidos_desfeitos(vendas: pd.DataFrame, canc: pd.DataFrame) -> pd.Index:
    """Índices das vendas canceladas em até 24 h (mesmo cliente, produto e quantidade).

    Isso é erro de pedido, não demanda. Devolução depois de 24 h não entra:
    a venda aconteceu, e a devolução é outro fluxo.
    """
    pares = canc.assign(q=-canc["quantidade"]).reset_index().merge(
        vendas.reset_index(), left_on=["cliente", "codigo", "q"],
        right_on=["cliente", "codigo", "quantidade"], suffixes=("_c", "_v"))
    gap = pares["data_c"] - pares["data_v"]
    pares = pares[(gap >= pd.Timedelta(0)) & (gap <= JANELA_ERRO)].assign(gap=gap)
    # Cada cancelamento desfaz no máximo uma venda: a mais próxima antes dele.
    pares = pares.sort_values("gap").drop_duplicates("index_c").drop_duplicates("index_v")
    return pd.Index(pares["index_v"])


def limpar(bruto: pd.DataFrame) -> pd.DataFrame:
    produto = bruto["codigo"].str.match(CODIGO_PRODUTO)
    cancelado = bruto["fatura"].str.startswith("C")
    canc = bruto[produto & cancelado]
    # Quantidade ou preço <= 0 fora de cancelamento: ajuste de estoque (avaria, perda), não venda.
    vendas = bruto[produto & ~cancelado & (bruto["quantidade"] > 0) & (bruto["preco"] > 0)]
    return vendas.drop(pedidos_desfeitos(vendas, canc))

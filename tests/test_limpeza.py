import pandas as pd

from previsao.baixar import sem_sobreposicao
from previsao.limpar import limpar
from previsao.semanal import escolher_produtos, semanal


def linha(fatura, codigo, qtd, data, preco=1.0, cliente=1.0):
    return {"fatura": fatura, "codigo": codigo, "descricao": "X", "quantidade": qtd,
            "data": pd.Timestamp(data), "preco": preco, "cliente": cliente, "pais": "UK"}


def test_tira_o_que_nao_e_produto_e_ajustes():
    bruto = pd.DataFrame([
        linha("1", "85123A", 6, "2010-01-04"),          # produto com variação: fica
        linha("2", "POST", 1, "2010-01-04"),            # frete
        linha("3", "gift_0001_20", 1, "2010-01-04"),    # vale-presente
        linha("4", "22197", -9200, "2010-01-04", 0),    # ajuste de estoque
        linha("5", "22197", 10, "2010-01-04", 0),       # preço zero
    ])
    assert list(limpar(bruto)["fatura"]) == ["1"]


def test_pedido_desfeito_em_24h_sai_e_devolucao_tardia_fica():
    bruto = pd.DataFrame([
        linha("10", "23843", 80995, "2011-12-09 09:15"),
        linha("C11", "23843", -80995, "2011-12-09 09:27"),   # erro de pedido: some com a venda
        linha("20", "21212", 24, "2011-01-03"),
        linha("C21", "21212", -24, "2011-01-20"),            # devolução: a venda fica
        linha("30", "21212", 24, "2011-01-03", cliente=2.0), # outro cliente: não casa
        linha("C31", "21212", -24, "2011-01-03 10:00", cliente=3.0),
    ])
    assert sorted(limpar(bruto)["fatura"]) == ["20", "30"]


def test_um_cancelamento_desfaz_so_uma_venda():
    bruto = pd.DataFrame([
        linha("1", "21212", 12, "2011-01-03 09:00"),
        linha("2", "21212", 12, "2011-01-03 10:00"),
        linha("C3", "21212", -12, "2011-01-03 11:00"),
    ])
    assert list(limpar(bruto)["fatura"]) == ["1"]


def test_abas_sem_sobreposicao():
    a = pd.DataFrame({"InvoiceDate": pd.to_datetime(["2010-11-30", "2010-12-01", "2010-12-09"])})
    b = pd.DataFrame({"InvoiceDate": pd.to_datetime(["2010-12-01", "2010-12-09", "2011-01-05"])})
    assert sum(len(x) for x in sem_sobreposicao(a, b)) == 4


def test_semanal_preenche_zeros_e_tira_semanas_parciais():
    vendas = pd.DataFrame([
        linha("1", "A", 5, "2010-01-01"),   # sexta: semana parcial do início, sai
        linha("2", "A", 3, "2010-01-05"),   # semana de 04/01
        linha("3", "A", 2, "2010-01-10"),   # domingo: ainda semana de 04/01
        linha("4", "B", 7, "2010-01-12"),   # semana de 11/01
        linha("5", "B", 1, "2010-01-25"),   # última semana, parcial: sai
    ])
    d = semanal(vendas).set_index(["codigo", "semana"])["demanda"]
    assert d.to_dict() == {
        ("A", pd.Timestamp("2010-01-04")): 5, ("A", pd.Timestamp("2010-01-11")): 0,
        ("A", pd.Timestamp("2010-01-18")): 0, ("B", pd.Timestamp("2010-01-04")): 0,
        ("B", pd.Timestamp("2010-01-11")): 7, ("B", pd.Timestamp("2010-01-18")): 0,
    }


def test_escolhe_so_produtos_regulares_por_receita():
    vendas = pd.DataFrame([linha("1", "A", 1, "2010-01-05", 100), linha("2", "B", 1, "2010-01-05", 5),
                           linha("3", "B", 1, "2010-01-12", 5), linha("4", "C", 1, "2010-01-12", 1),
                           linha("5", "C", 1, "2010-01-05", 1)])
    demanda = pd.DataFrame({"codigo": list("AABBCC"), "semana": [1, 2] * 3, "demanda": [1, 0, 1, 1, 1, 1]})
    assert list(escolher_produtos(vendas, demanda, n=1, minimo=0.8)["codigo"]) == ["B"]

"""Demo: previsão de demanda semanal e ponto de pedido (Online Retail II). Lê só saidas/."""
import sys
from pathlib import Path

import altair as alt
import pandas as pd
import streamlit as st

RAIZ = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(RAIZ))  # o Streamlit roda a partir de app/; o pacote está na raiz
from previsao.estoque import estoque_seguranca, faixa, ponto_pedido  # noqa: E402

SAIDAS = RAIZ / "saidas"
NOMES = {"modelo": "Modelo", "media4": "Média das 4 últimas",
         "ultima": "Última semana", "ano_anterior": "Mesma semana do ano anterior"}
AZUL, LARANJA, TEXTO, TEXTO2 = "#257de0", "#f47230", "#191919", "#666666"
MESES = "['jan','fev','mar','abr','mai','jun','jul','ago','set','out','nov','dez']"

st.set_page_config(page_title="Previsão de demanda", page_icon=":material/inventory_2:", layout="wide")


@st.cache_data
def ler(nome: str, datas=()) -> pd.DataFrame:
    return pd.read_csv(SAIDAS / f"{nome}.csv", dtype={"codigo": str}, parse_dates=list(datas))


def num(x: float, casas: int = 0) -> str:
    return f"{x:,.{casas}f}".replace(",", "_").replace(".", ",").replace("_", ".")


def pct(x: float) -> str:
    return num(100 * x, 1) + "%"


produtos = ler("produtos")
nome = dict(zip(produtos["codigo"], produtos["descricao"].str.capitalize()))
demanda = ler("demanda_semanal", ["semana"])
bt = ler("backtest", ["origem", "alvo"])
previsao = ler("previsao", ["origem", "alvo"])
metricas = ler("metricas").set_index("metodo")
metricas_produto = ler("metricas_produto")
melhor_base = metricas.drop("modelo")["wape"].idxmin()


def grafico(codigo: str):
    hist = demanda[demanda["codigo"] == codigo].iloc[-40:]
    b1 = bt[(bt["codigo"] == codigo) & (bt["h"] == 1)]
    fut = previsao[previsao["codigo"] == codigo].copy()
    fut["baixo"], fut["alto"] = faixa(bt, fut)
    fut["semana"] = fut["alvo"]
    series = {"Real": TEXTO, f"{NOMES[melhor_base]} (1 semana à frente)": LARANJA,
              "Modelo (1 semana à frente)": AZUL, "Modelo: próximas 4 semanas": AZUL}
    rotulos = list(series)
    linhas = pd.concat([
        pd.DataFrame({"semana": hist["semana"], "valor": hist["demanda"], "serie": rotulos[0]}),
        pd.DataFrame({"semana": b1["alvo"], "valor": b1[melhor_base], "serie": rotulos[1]}),
        pd.DataFrame({"semana": b1["alvo"], "valor": b1["modelo"], "serie": rotulos[2]}),
        pd.DataFrame({"semana": fut["alvo"], "valor": fut["modelo"], "serie": rotulos[3]}),
    ])
    x = alt.X("semana:T", title=None,
              axis=alt.Axis(labelExpr=f"{MESES}[month(datum.value)] + '/' + timeFormat(datum.value, '%y')",
                            tickCount="month", grid=False))
    linha = alt.Chart(linhas).mark_line(strokeWidth=2).encode(
        x=x, y=alt.Y("valor:Q", title="unidades por semana"),
        color=alt.Color("serie:N", scale=alt.Scale(domain=rotulos, range=list(series.values())),
                        legend=alt.Legend(orient="bottom", title=None, columns=2, labelLimit=400)),
        strokeDash=alt.StrokeDash("serie:N", scale=alt.Scale(domain=rotulos, range=[[1, 0]] * 3 + [[6, 4]]),
                                  legend=None),
        tooltip=[alt.Tooltip("semana:T", title="Semana", format="%d/%m/%Y"),
                 alt.Tooltip("serie:N", title="Série"),
                 alt.Tooltip("valor:Q", title="Unidades", format=",.0f")])
    pontos = alt.Chart(linhas[linhas["serie"] == rotulos[3]]).mark_point(
        filled=True, size=50, color=AZUL).encode(x=x, y="valor:Q")
    banda = alt.Chart(fut).mark_area(opacity=0.18, color=AZUL).encode(
        x=x, y="baixo:Q", y2="alto:Q",
        tooltip=[alt.Tooltip("semana:T", title="Semana", format="%d/%m/%Y"),
                 alt.Tooltip("baixo:Q", title="Faixa de 90%: de", format=",.0f"),
                 alt.Tooltip("alto:Q", title="até", format=",.0f")])
    hoje = alt.Chart(pd.DataFrame({"semana": [hist["semana"].iat[-1]]})).mark_rule(
        color=TEXTO2, strokeDash=[2, 3]).encode(x=x)
    st.altair_chart((banda + linha + pontos + hoje).properties(height=400), use_container_width=True)


def pagina_previsao():
    st.title("Quanto vou vender de cada produto?")
    c = st.columns(4)
    c[0].metric("WAPE do modelo", pct(metricas.loc["modelo", "wape"]))
    c[1].metric(f"WAPE da melhor base ({NOMES[melhor_base].lower()})", pct(metricas.loc[melhor_base, "wape"]))
    c[2].metric("Viés do modelo", pct(metricas.loc["modelo", "vies"]))
    c[3].metric(f"Viés da {NOMES[melhor_base].lower()}", pct(metricas.loc[melhor_base, "vies"]))
    st.caption("Backtest com origem móvel em 13 semanas (set a nov/2011), previsões de 1 a 4 semanas à frente. "
               "WAPE = erro absoluto somado / venda real somada. Viés negativo = previu abaixo do real. "
               "O modelo empata com a melhor base no erro e quase não tem viés.")

    codigo = st.selectbox("Produto (em ordem de receita)", produtos["codigo"],
                          format_func=lambda c: f"{nome[c]} ({c})")
    grafico(codigo)
    mp = metricas_produto[metricas_produto["codigo"] == codigo].set_index("metodo")["wape"]
    st.caption(f"Neste produto: WAPE do modelo {pct(mp['modelo'])}, "
               f"da {NOMES[melhor_base].lower()} {pct(mp[melhor_base])}. "
               "Faixa de 90% = previsão ± 1,645 × o erro típico (RMSE) do backtest no produto e horizonte. "
               "Previsão perto de zero no fim de dezembro: a loja ficou fechada no Natal nos anos anteriores.")


def pagina_reposicao():
    st.title("Quando preciso repor?")
    c1, c2, c3 = st.columns(3)
    prazo = c1.slider("Prazo de reposição (semanas)", 1, 4, 2,
                      help="Tempo entre fazer o pedido e a mercadoria chegar.")
    nivel = c2.slider("Nível de serviço", 80, 99, 95, format="%d%%",
                      help="Chance de não faltar produto durante o prazo.") / 100
    metodo = c3.selectbox("Método de previsão", list(NOMES), format_func=NOMES.get)

    es = estoque_seguranca(bt, prazo, nivel)
    pp = ponto_pedido(previsao, es, prazo).merge(produtos, on="codigo")
    pp["valor"] = pp["estoque_seguranca"] * pp["preco_medio"]
    resumo = pp.groupby("metodo").agg(valor=("valor", "sum"), nivel=("nivel_atingido", "mean"))

    c = st.columns(4)
    for col, m in zip(c[::2], ["modelo", melhor_base]):
        col.metric(f"Estoque parado: {NOMES[m].lower()}", f"£{num(resumo.loc[m, 'valor'])}")
    for col, m in zip(c[1::2], ["modelo", melhor_base]):
        col.metric(f"Janelas com falta: {NOMES[m].lower()}", pct(1 - resumo.loc[m, "nivel"]),
                   help=f"Meta: até {pct(1 - nivel)}.")
    st.caption(f"Soma dos 50 produtos, prazo de {prazo} semana(s) e meta de {pct(nivel)}. "
               "Janelas com falta: no backtest, vezes em que a demanda passou da previsão + estoque de segurança. "
               "São as mesmas janelas usadas para calcular o estoque, então isso testa a fórmula, não o futuro.")

    st.subheader(f"Ponto de pedido por produto: {NOMES[metodo].lower()}")
    tabela = pp[pp["metodo"] == metodo].sort_values("valor", ascending=False)
    st.dataframe(
        pd.DataFrame({"Produto": tabela["codigo"].map(nome),
                      "Previsão no prazo (un.)": tabela["previsto"],
                      "Estoque de segurança (un.)": tabela["estoque_seguranca"],
                      "Ponto de pedido (un.)": tabela["ponto_pedido"],
                      "Falta no backtest": 100 * (1 - tabela["nivel_atingido"]),
                      "Valor parado (£)": tabela["valor"]}),
        hide_index=True, use_container_width=True, height=420,
        column_config={c: st.column_config.NumberColumn(format="%.0f")
                       for c in ["Previsão no prazo (un.)", "Estoque de segurança (un.)",
                                 "Ponto de pedido (un.)", "Valor parado (£)"]}
        | {"Falta no backtest": st.column_config.NumberColumn(format="%.0f%%")})
    st.caption("Ponto de pedido = previsão para o prazo (a partir da semana de 28/11/2011) + estoque de segurança: "
               "quando o estoque do produto chegar nesse número, é hora de pedir. "
               "Estoque de segurança = z × RMSE do erro do backtest somado no prazo.")


st.navigation([
    st.Page(pagina_previsao, title="Previsão x real", icon=":material/show_chart:", url_path="previsao"),
    st.Page(pagina_reposicao, title="Reposição", icon=":material/inventory_2:", url_path="reposicao"),
]).run()
st.sidebar.caption("50 produtos de um atacadista online de presentes do Reino Unido, "
                   "semanas de dez/2009 a nov/2011. Dados: Online Retail II (UCI, CC BY 4.0).")
st.sidebar.caption("[Código no GitHub](https://github.com/pedroeq-hash/previsao-demanda)")

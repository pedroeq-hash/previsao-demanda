# Previsão de demanda e ponto de pedido

Quanto um atacadista online vai vender de cada produto nas próximas semanas, e quando ele precisa repor para não faltar. Projeto em Python (pandas e scikit-learn), com backtest, cálculo de estoque de segurança e uma demo em Streamlit.

![Demo: previsão x real de um produto](docs/04_app_previsao.png)

**Resultado:** o modelo de machine learning empata com a média das últimas 4 semanas no erro (WAPE de 50,2% contra 48,2%), mas quase não tem viés (−2,5% contra −13,6%). Com praticamente o mesmo estoque de segurança, faltou produto em 5,5% das reposições simuladas com o modelo e em 9,3% com a média.

## O problema

Uma loja que compra pouco perde venda quando o produto acaba. Se compra muito, deixa dinheiro parado no estoque. Para decidir quando e quanto pedir, ela precisa de uma previsão de venda e de uma medida de quanto essa previsão costuma errar.

Perguntas que o projeto responde:

1. Quanto cada produto vai vender em 1 a 4 semanas?
2. Um modelo de machine learning prevê melhor que regras simples, do tipo que se faz numa planilha?
3. Quanto estoque de segurança é preciso para faltar produto em no máximo 5% das reposições, e em que ponto fazer o pedido?

## Dados

[Online Retail II](https://archive.ics.uci.edu/dataset/502/online+retail+ii), do UCI Machine Learning Repository, sob licença [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). São as vendas de um atacadista online de presentes do Reino Unido de 01/12/2009 a 09/12/2011: 1.067.371 linhas de itens de pedido, com valores em libras.

Os dados brutos não estão no repositório. `python -m previsao.baixar` baixa o arquivo da UCI (45 MB) e grava uma cópia em Parquet em `dados/`.

## Limpeza

O que sobra depois da limpeza é demanda de produto: pedidos que aconteceram.

| Regra | Motivo |
|---|---|
| As duas abas do Excel repetem 01 a 09/12/2010: fica só a segunda | Evitar contar os mesmos dias duas vezes |
| Pedido cancelado em até 24 h (mesmo cliente, produto e quantidade) sai junto com o cancelamento | É erro de pedido. Inclui os pedidos de 80.995 e 74.215 unidades |
| Devolução depois de 24 h: a venda fica, a devolução sai | A venda aconteceu. Só ~1,6 mil dos 19,5 mil cancelamentos caem na janela de 24 h; nos outros, a mediana é de 11 dias |
| Só códigos de produto (5 dígitos, às vezes com letra) | Fora: frete, taxas, descontos, ajustes manuais, vales-presente e testes |
| Quantidade ou preço ≤ 0 fora de cancelamento sai | É ajuste de estoque (avaria, perda) |
| Vendas sem cliente identificado (~242 mil linhas) ficam | São vendas; só não dá para casá-las com cancelamentos |

Resultado: 1.044.848 linhas viram 1.013.518. As vendas são somadas por semana (de segunda a domingo), com zero nas semanas sem venda. A primeira e a última semana, incompletas, saem. Sobram 104 semanas, de 07/12/2009 a 28/11/2011.

**Escopo:** os 50 produtos de maior receita entre os que venderam em pelo menos 80% das semanas (674 dos 4.872 produtos). Juntos, eles somam 17,9% da receita e vendem cerca de 12,3 mil unidades por semana. A loja fechou entre o Natal e o Ano-Novo nos dois anos, e essas semanas têm venda zero.

## Modelos e validação

Três bases simples e um modelo:

| Método | Previsão para as próximas semanas |
|---|---|
| Última semana | A venda da última semana |
| Média das 4 últimas | A média das últimas 4 semanas |
| Mesma semana do ano anterior | A venda da semana equivalente 52 semanas antes |
| Modelo | `HistGradientBoostingRegressor`, um só modelo para os 50 produtos |

O modelo usa como variáveis o produto, o horizonte (1 a 4 semanas à frente), a semana do ano, a venda de cada uma das 4 últimas semanas, as médias de 4 e de 13 semanas e a venda na mesma semana do ano anterior. A perda é Poisson, adequada para contagens que não podem ser negativas.

**Validação com origem móvel:** o teste simula o uso real. Para cada uma das 13 últimas semanas, o modelo é treinado só com o que se sabia até ali e prevê de 1 a 4 semanas à frente. As semanas previstas vão de 05/09 a 28/11/2011, período em que as vendas sobem para o fim de ano. Um teste automatizado multiplica por 1000 todas as vendas depois da origem e confere que a previsão não muda, ou seja, que o modelo não vê o futuro.

**Métricas:**
- **WAPE:** soma do erro absoluto dividida pela soma da venda real.
- **Viés:** soma do erro (previsão − real) dividida pela venda real. Negativo quer dizer que a previsão ficou abaixo.

## Resultados

![WAPE e viés por método](docs/01_metodos.png)

| Método | WAPE | Viés |
|---|---|---|
| Média das 4 últimas | **48,2%** | −13,6% |
| Modelo | 50,2% | **−2,5%** |
| Última semana | 58,4% | −10,1% |
| Mesma semana do ano anterior | 70,6% | +25,8% |

- **O modelo não ganha da média das 4 semanas no erro.** Por produto, a média é a melhor em 26 dos 50 e o modelo em 16.
- **O modelo quase não tem viés.** A média das 4 semanas olha para trás e por isso fica abaixo do real quando a venda está subindo, como de setembro a novembro.
- **A mesma semana do ano anterior é a pior:** em novembro de 2011, esses produtos venderam 71,7 mil unidades, contra 106,5 mil em novembro de 2010.
- Fechei o modelo nessa primeira versão. Mexer nele até vencer o teste, depois de já ter visto o resultado, tornaria o número otimista.

![Real x previsto do produto de maior receita](docs/02_previsao.png)

O gráfico mostra o produto de maior receita. A faixa de 90% é a previsão ± 1,645 × o erro típico (RMSE) do backtest naquele produto e horizonte. A previsão cai para perto de zero na semana de 26/12/2011 porque o modelo aprendeu que a loja fechou entre o Natal e o Ano-Novo nos anos anteriores.

## Estoque de segurança e ponto de pedido

Premissas: a mercadoria chega **2 semanas** depois do pedido, e a meta é não faltar produto em **95%** das reposições.

- **Estoque de segurança** = 1,645 × RMSE do erro somado nas 2 semanas do prazo, medido no backtest. Como o RMSE inclui o viés, um método que sempre prevê abaixo precisa de mais estoque.
- **Ponto de pedido** = previsão para as 2 semanas + estoque de segurança. Quando o estoque do produto chegar nesse número, é hora de pedir.

![Estoque de segurança e falta de produto por método](docs/03_estoque.png)

Soma dos 50 produtos, com a mesma regra para todos os métodos:

| Método | Estoque de segurança | Valor parado | Reposições com falta |
|---|---|---|---|
| Modelo | 22,9 mil un. | £63,4 mil | 5,5% |
| Média das 4 últimas | 23,5 mil un. | £65,3 mil | 9,3% |
| Última semana | 31,4 mil un. | £88,2 mil | 4,0% |
| Mesma semana do ano anterior | 31,7 mil un. | £95,7 mil | 3,5% |

- O modelo e a média das 4 semanas pedem quase o mesmo estoque (2,6% a mais em unidades para a média), mas com a média falta produto em 9,3% das reposições, contra 5,5%. É o viés de −13,6% aparecendo: a fórmula trata o erro como simétrico, e o erro da média é quase sempre para baixo.
- As outras duas bases cumprem a meta, mas com cerca de 40% a mais de estoque: £25 a 32 mil a mais parados.
- 22,9 mil unidades equivalem a cerca de 2 semanas de venda desses 50 produtos.

## Demo

O app em Streamlit lê só os CSVs de `saidas/`. Na página de reposição, os controles de prazo (1 a 4 semanas), nível de serviço (80 a 99%) e método recalculam o estoque de segurança e o ponto de pedido de cada produto.

![Demo: reposição](docs/05_app_reposicao.png)

## Conclusões e limites

- Para estes 50 produtos, um modelo de machine learning não reduziu o erro em relação à média das últimas 4 semanas. O ganho dele foi prever sem viés, e isso aparece no estoque: com a mesma quantidade, falta produto menos vezes.
- A diferença entre os dois é pequena. A conclusão honesta: o modelo cumpre melhor a meta de serviço com o mesmo estoque, e a economia de dinheiro é de cerca de £2 mil.
- A porcentagem de reposições com falta foi medida nas mesmas 12 janelas usadas para calcular o estoque de segurança. Ela testa se a fórmula funciona com esses erros; o desempenho em semanas futuras pode ser diferente.
- Com 12 janelas por produto, o número de cada produto isolado é ruidoso. O total dos 50 é mais confiável.
- O teste cobre um só período: setembro a novembro de 2011, com vendas em alta. Num período de queda, a média das 4 semanas tenderia a prever acima do real.
- Ficaram de fora os produtos de venda irregular (que venderam em menos de 80% das semanas). Para eles, métodos próprios para demanda intermitente seriam mais adequados.
- O prazo de 2 semanas e o preço médio usado para o valor parado são premissas. A base não tem dados de estoque nem de fornecedor.

## Estrutura

```
previsao/
  baixar.py     baixa o Online Retail II e grava dados/vendas.parquet
  limpar.py     regras de limpeza
  semanal.py    demanda semanal e escolha dos 50 produtos
  modelos.py    bases, modelo e backtest com origem móvel
  avaliar.py    WAPE e viés
  estoque.py    estoque de segurança, ponto de pedido e faixa (sem scikit-learn, usado pelo app)
  graficos.py   gráficos de docs/
  pipeline.py   roda tudo e grava saidas/
app/streamlit_app.py
tests/          pytest
saidas/         CSVs agregados (versionados, alimentam o app)
docs/           gráficos e prints
Dockerfile      imagem da demo (só streamlit e pandas)
```

## Como reproduzir

Requer Python 3.12 ou mais novo.

```bash
python -m venv .venv
.venv\Scripts\activate             # Linux/Mac: source .venv/bin/activate
pip install -e ".[app,dev]"
python -m previsao.baixar          # baixa os dados; ler o Excel leva ~3 min
python -m previsao.pipeline        # limpeza, backtest, estoque, CSVs de saidas/ e gráficos de docs/
python -m pytest
streamlit run app/streamlit_app.py
```

A instalação precisa ser com `-e` (modo editável): o pipeline grava em `dados/`, `saidas/` e `docs/`, dentro da pasta do projeto.

---

Desenvolvido com auxílio do [Claude Code](https://claude.com/claude-code).

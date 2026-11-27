# Demo da previsão de demanda. Só lê os CSVs de saidas/: sem scikit-learn nem matplotlib,
# porque a VM tem 1,6 GB de memória e nenhum swap.
FROM python:3.13-slim

# HOME=/tmp: o usuário nobody não tem pasta própria, e o Streamlit grava configurações em ~/.streamlit.
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 HOME=/tmp
RUN pip install --no-cache-dir streamlit==1.45.1 pandas==2.2.3

WORKDIR /app
COPY .streamlit/ .streamlit/
COPY previsao/__init__.py previsao/estoque.py previsao/
COPY saidas/ saidas/
COPY app/ app/

USER nobody
EXPOSE 8501
CMD ["streamlit", "run", "app/streamlit_app.py", "--server.port=8501", \
     "--server.address=0.0.0.0", "--server.baseUrlPath=demanda"]

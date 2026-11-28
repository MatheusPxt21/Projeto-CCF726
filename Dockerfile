# Imagem de produção da API de recomendação (requer models/best_relocation_model.joblib)
#   docker build -t realocacao-api .
#   docker run --rm -p 8000:8000 realocacao-api
FROM python:3.13-slim

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
WORKDIR /app

COPY requirements-api.txt .
RUN pip install --no-cache-dir -r requirements-api.txt

COPY src/ src/
COPY models/best_relocation_model.joblib models/
COPY exemplos/ exemplos/

# Executa sem privilégios de root
RUN useradd --create-home api && chown -R api /app
USER api

EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=20s \
  CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8000/saude')"
CMD ["uvicorn", "src.api.app:app", "--host", "0.0.0.0", "--port", "8000"]

FROM python:3.12-slim
WORKDIR /app
ENV PYTHONUNBUFFERED=1 FASTEMBED_CACHE_PATH=/opt/fastembed
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY rental ./rental
COPY data ./data
COPY models ./models
COPY ui ./ui
# Bake the embedding model into the image so containers start without downloading it.
RUN python -c "from rental.embeddings import _model; _model()"
RUN useradd --system --uid 10001 app && chown -R app /opt/fastembed
USER app
EXPOSE 8000 8501
CMD ["uvicorn", "rental.api:app", "--host", "0.0.0.0", "--port", "8000"]

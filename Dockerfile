FROM python:3.11-slim

WORKDIR /app

# Install CPU-only PyTorch and FastAPI dependencies
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy source code and model artifacts
COPY src/ ./src/
COPY transformer_data/ ./transformer_data/

# Set PYTHONPATH so flat imports inside src/ work cleanly
ENV PYTHONPATH=/app/src

# Cloud platforms inject a $PORT variable (defaults to 8000 locally)
EXPOSE 8000
CMD ["sh", "-c", "uvicorn api:app --host 0.0.0.0 --port ${PORT:-8000}"]

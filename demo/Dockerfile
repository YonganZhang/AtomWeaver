FROM python:3.11-slim

WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY atomweaver/ ./atomweaver/
COPY demo/ ./demo/
COPY openem/ ./openem/

EXPOSE 7860
CMD ["uvicorn", "demo.app_fastapi:app", "--host", "0.0.0.0", "--port", "7860"]

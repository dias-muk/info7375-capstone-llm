FROM --platform=linux/amd64 python:3.12-slim
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY main.py policies.py stores.py repositories.py ./
COPY static ./static
EXPOSE 8000
# ONE uvicorn worker on purpose. The gateway is async and I/O bound, and any
# per-process state you add would be duplicated per worker (the Week 3
# per-worker cache problem again). Scale with more tasks.
CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "1", "--timeout-keep-alive", "75"]

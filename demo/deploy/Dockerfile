FROM python:3.12-slim
WORKDIR /app
COPY requirements-demo.txt .
RUN pip install --no-cache-dir -r requirements-demo.txt
COPY demo/ ./demo/
COPY outputs/ ./outputs/
ENV PACE_PUBLIC=1
ENV PYTHONUNBUFFERED=1
EXPOSE 8795
CMD ["python", "demo/serve.py"]

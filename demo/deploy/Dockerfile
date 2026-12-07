FROM python:3.12-slim
WORKDIR /app
COPY demo/requirements.txt ./requirements.txt
RUN pip install --no-cache-dir -r requirements.txt
COPY demo/ ./demo/
COPY outputs/ ./outputs/
ENV PACE_PUBLIC=1
ENV PYTHONUNBUFFERED=1
EXPOSE 8795
CMD ["python", "demo/serve.py"]

FROM ghcr.io/mlflow/mlflow:v3.3.2

USER root

RUN pip install --no-cache-dir psycopg2-binary

# Create artifact directory and set permissions
RUN mkdir -p /mlruns && chown -R 1000:1000 /mlruns

USER 1000

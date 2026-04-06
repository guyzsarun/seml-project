FROM apache/airflow:2.9.1
USER root
RUN apt-get update && apt-get install -y libgomp1
USER airflow


COPY requirements.txt /requirements.txt

RUN pip install --no-cache-dir -r /requirements.txt


ENV PYTHONPATH=/opt/airflow/src

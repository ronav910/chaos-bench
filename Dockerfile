# The fault proxy and its report, without the benchmark's dependencies.
# Mount a folder holding faults.json at /data. A relative "log" in the config lands there too.
FROM python:3.12-slim

COPY pyproject.toml /src/
COPY chaosbench /src/chaosbench
RUN pip install --no-cache-dir /src && rm -rf /src

RUN useradd --uid 1000 --no-create-home chaosbench && mkdir /data && chown chaosbench /data
USER chaosbench
WORKDIR /data

EXPOSE 9000
CMD ["chaosbench-proxy", "--config", "/data/faults.json", "--host", "0.0.0.0", "--port", "9000"]

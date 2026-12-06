# One Dockerfile, two images (Common Baseline §2: a database container and a client container).
#
#   target db      Weaviate (binary from the official image) + our query server (wvbench.server)
#   target client  the `db` CLI, populate, benchmark and download scripts
#
# Image names are fully qualified so Podman builds it without short-name prompts.
# Versions are pinned here and in requirements.txt.

ARG WEAVIATE_IMAGE=cr.weaviate.io/semitechnologies/weaviate:1.40.1
FROM ${WEAVIATE_IMAGE} AS weaviate

FROM docker.io/library/python:3.12.12-slim-bookworm AS base

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONPATH=/app/src \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

WORKDIR /app
COPY requirements.txt .
RUN pip install -r requirements.txt

COPY config ./config
COPY src ./src
COPY scripts ./scripts
COPY db /usr/local/bin/db
RUN sed -i 's/\r$//' /usr/local/bin/db scripts/*.sh && chmod +x /usr/local/bin/db scripts/*.sh

# ---------------------------------------------------------------------------
FROM base AS client
CMD ["db", "--help"]

# ---------------------------------------------------------------------------
FROM base AS db
# Weaviate is a statically linked Go binary; the official image keeps it at /bin/weaviate.
COPY --from=weaviate /bin/weaviate /usr/local/bin/weaviate
ENV PERSISTENCE_DATA_PATH=/db \
    WEAVIATE_HOST=localhost
EXPOSE 8080 50051 9000
ENTRYPOINT ["/app/scripts/db-entrypoint.sh"]

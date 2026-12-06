# Thin wrapper around docker compose / podman compose.
# Usage: make <target> [DS=<dataset>] [ARGS="..."]
.PHONY: help build up down download populate benchmark db run-all show-config status logs test clean

DS ?= $(WVB_DATASET)
# scripts/compose.sh: podman compose when podman is installed, otherwise docker compose
# (override: make COMPOSE="docker compose"); it also exports COMPOSE_FILE from .env.
COMPOSE ?= scripts/compose.sh
RUN = $(COMPOSE) run --rm
# Python for the unit tests: the project venv when there is one
PY ?= $(if $(wildcard .venv/bin/python),.venv/bin/python,python3)

# Host info logged with every result
export HOST_CPU_MODEL ?= $(shell sysctl -n machdep.cpu.brand_string 2>/dev/null || grep -m1 'model name' /proc/cpuinfo | cut -d: -f2 | xargs)
export HOST_OS ?= $(shell (sw_vers -productName && sw_vers -productVersion) 2>/dev/null | xargs || uname -sr)
export HOST_RAM_GB ?= $(shell echo $$(( $$(sysctl -n hw.memsize 2>/dev/null || awk '/MemTotal/{print $$2*1024}' /proc/meminfo) / 1073741824 )))

help: ## Show targets
	@grep -E '^[a-zA-Z_ -]+:.*?## ' $(MAKEFILE_LIST) | awk 'BEGIN {FS = ":.*?## "}; {printf "  \033[36m%-14s\033[0m %s\n", $$1, $$2}'

build: ## Build both images (db, client)
	$(COMPOSE) build

up: ## Start the database container (Weaviate + query server; 4 cores, 12 GB, swap off)
	$(COMPOSE) up -d db

down: ## Stop all containers (keeps the database volume)
	$(COMPOSE) down

download: ## Download a dataset from Hugging Face (local only): make download DS=cohere-small-100k
	$(RUN) download $(DS)

populate: up ## Schema -> load -> check -> build.csv: make populate DS=... [ARGS="--ingest server --index hnsw"]
	$(RUN) populate $(DS) $(ARGS)

benchmark: up ## All goals -> search.csv: make benchmark DS=... [ARGS="--goals 1,2"]
	$(RUN) benchmark $(DS) $(ARGS)

db: up ## Run one goal: make db Q="2 0 10" [DS=...]
	$(RUN) client db $(Q) $(if $(DS),--dataset $(DS))

run-all: ## Per dataset: fresh empty db, populate, benchmark (db deleted at the end): make run-all DS="cohere-small-100k glove-200-angular"
	scripts/run_all.sh $(DS)

show-config: ## Resolved configuration: make show-config DS=... [ARGS="--index hnsw"] (or DS=--all)
	$(RUN) --no-deps client python scripts/show_config.py $(DS) $(ARGS)

status: ## Containers and the database server state
	$(COMPOSE) ps
	-$(RUN) --no-deps client python -c "from wvbench.client.api import Api; import json; print(json.dumps(Api().stats(), indent=2))"

logs: ## Follow the database container logs
	$(COMPOSE) logs -f db

test: ## Unit tests (local Python >= 3.11 with numpy; no database needed)
	PYTHONPATH=src $(PY) -m unittest discover -s tests -v

clean: ## Remove containers and the database volume (keeps data/ and results/)
	$(COMPOSE) down -v

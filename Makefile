.PHONY: install lint fmt test samples run up up-ollama pull-model down db-reset eval eval-docker

install:            ## install Python deps (needs uv)
	uv sync

lint:
	uv run ruff check src tests scripts
	uv run ruff format --check src tests scripts

fmt:
	uv run ruff format src tests scripts
	uv run ruff check --fix src tests scripts

test:               ## unit + API tests; pgvector/OCR tests run if available
	uv run pytest -q -rs

samples:            ## regenerate the synthetic PDFs in data/samples
	uv run python scripts/make_samples.py

run:                ## API on the host with in-memory store (no Docker)
	uv run uvicorn docagent.api.main:app --reload

up:                 ## Postgres+pgvector and the API in Docker (offline answerer)
	GIT_COMMIT=$$(git rev-parse --short HEAD) docker compose up -d --build

up-ollama:          ## same, plus a local Ollama LLM
	GIT_COMMIT=$$(git rev-parse --short HEAD) DOCAGENT_LLM_PROVIDER=ollama docker compose --profile ollama up -d --build

pull-model:         ## download the default Ollama model (~1.9 GB)
	docker compose exec ollama ollama pull qwen2.5:3b

down:
	docker compose --profile ollama down

db-reset:           ## delete the database volume (needed after changing the embedding model)
	docker compose --profile ollama down -v

eval:               ## offline eval on the host (lexical embeddings, extractive answerer)
	uv run docagent eval

eval-docker:        ## eval inside the API container (fastembed, pgvector, OCR; LLM per DOCAGENT_LLM_PROVIDER)
	docker compose run --rm --no-deps -e GIT_COMMIT=$$(git rev-parse --short HEAD) \
		-e DOCAGENT_LLM_PROVIDER=$${DOCAGENT_LLM_PROVIDER:-offline} \
		-v "$$PWD/eval/reports:/app/eval/reports" api docagent eval

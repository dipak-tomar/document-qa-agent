.PHONY: install lint fmt test test-docker samples run up up-ollama pull-model down db-reset eval eval-docker \
	eval-retrieval eval-retrieval-docker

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

test-docker:        ## full suite inside the image (Tesseract) against the compose Postgres (needs `make up`)
	docker compose exec -T db sh -c 'dropdb -U docagent --if-exists docagent_test && createdb -U docagent docagent_test'
	docker compose run --rm --no-deps --user root -v "$$PWD/tests:/app/tests" \
		-e DOCAGENT_TEST_DATABASE_URL=postgresql://docagent:docagent@db:5432/docagent_test \
		api sh -c "uv sync --frozen --quiet && pytest -q -rs"

samples:            ## generate missing synthetic PDFs in data/samples (existing ones are kept)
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

eval-retrieval:     ## retrieval modes compared on golden v2 (host: hash embeddings, in-memory BM25)
	uv run docagent eval-retrieval

eval-retrieval-docker: ## same in the container: fastembed + pgvector + Postgres full-text, fresh database
	docker compose exec -T db sh -c 'dropdb -U docagent --if-exists docagent_eval && createdb -U docagent docagent_eval'
	docker compose run --rm --no-deps -e GIT_COMMIT=$$(git rev-parse --short HEAD) \
		-e DOCAGENT_DATABASE_URL=postgresql://docagent:docagent@db:5432/docagent_eval \
		-v "$$PWD/eval/reports:/app/eval/reports" api docagent eval-retrieval

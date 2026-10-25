.PHONY: dev services migrate api worker web test test-unit down demo demo-stop demo-status

ALEMBIC := uv run --package robomcp-platform alembic -c packages/platform/alembic.ini

dev: services migrate api            ## compose up, migrate, run the API

services:                            ## start Postgres + MinIO and wait until healthy
	docker compose up -d --wait

migrate:                             ## apply all migrations to the dev database
	$(ALEMBIC) upgrade head

api:                                 ## run the API with reload on :8000
	uv run --package robomcp-platform uvicorn robomcp_platform.api.app:create_app --factory --reload --port 8000

worker:                              ## run one sim worker
	uv run --package robomcp-platform robomcp-worker

web:                                 ## run the web app (Next.js dev server) on :3000 against the API on :8000
	cd packages/web && npm install --no-audit --no-fund && npm run dev

test: services                       ## unit + integration tests (throwaway test database)
	uv run --package robomcp-platform pytest packages/platform/tests

test-unit:                           ## unit tests only, no database
	uv run --package robomcp-platform pytest packages/platform/tests/unit

demo:                                ## whole local stack in one go: docker, migrations, API, web, 2 workers
	scripts/demo.sh start $(or $(WORKERS),2)

demo-stop:                           ## stop the API, web and workers started by make demo
	scripts/demo.sh stop

demo-status:                         ## what of the demo stack is up
	scripts/demo.sh status

down:                                ## stop the services (data volumes are kept)
	docker compose down

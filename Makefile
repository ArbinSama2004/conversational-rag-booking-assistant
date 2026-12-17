.PHONY: install models up down run test lint format

install:
	cd backend && uv sync

models:
	ollama pull qwen2.5:1.5b
	ollama pull nomic-embed-text:latest

up:
	docker compose up -d

down:
	docker compose down

run:
	cd backend && uv run uvicorn app.main:app --reload

test:
	cd backend && uv run pytest -v

lint:
	cd backend && uv run ruff check src tests && uv run ruff format --check src tests && uv run mypy src

format:
	cd backend && uv run ruff check --fix src tests && uv run ruff format src tests

.PHONY: up down logs reset seed train health shell test reset-win

# Default target
up:
	docker compose up --build -d

down:
	docker compose down --remove-orphans

logs:
	docker compose logs -f

# Factory reset: remove containers + data volume + rebuild
reset:
	docker compose down --remove-orphans
	@echo "Removing ./data directory..."
	@if exist data rmdir /s /q data 2>nul || rm -rf ./data 2>/dev/null || true
	@mkdir data 2>nul || mkdir -p ./data 2>/dev/null || true
	docker compose up --build -d

# Fetch news + prices from online sources
seed:
	docker compose exec api python -m app.data_manager --fetch

# Run primary 5D TFT-ASRO training
train:
	docker compose exec worker python -m deep_learning.training.trainer --symbol HG=F

# Health check
health:
	docker compose exec api python -c "import urllib.request, json; r=urllib.request.urlopen('http://localhost:8000/api/health'); print(json.dumps(json.load(r), indent=2))"

# Open shell in API container
shell:
	docker compose exec api /bin/bash

# Run backend unit tests locally
test:
	cd backend && py -3 -m pytest tests/ -v -m "not online"

# Windows-specific reset (PowerShell)
reset-win:
	docker compose down --remove-orphans
	powershell -Command "if (Test-Path data) { Remove-Item -Recurse -Force data }"
	powershell -Command "New-Item -ItemType Directory -Force -Path data"
	docker compose up --build -d

.PHONY: install lint test format serve ingest ask

install:
	pip install -r requirements.txt

lint:
	ruff check .

test:
	pytest

format:
	ruff format .

serve:
	uvicorn app.main:app --reload

ingest:
	python -m cli ingest

ask:
	python -m cli ask "$(QUESTION)"


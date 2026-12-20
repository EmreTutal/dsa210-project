# The Cost of Miscommunication — common tasks (requires uv: https://docs.astral.sh/uv/)
.PHONY: install test ingest eda all demo fixtures

install:   ## create the virtual environment from uv.lock
	uv sync

test:      ## unit tests on synthetic fixtures (no private data needed)
	uv run pytest

ingest:    ## raw private snapshot -> ~/dsa210-private/processed/turns.parquet
	uv run miscomm ingest

eda:       ## outcome-free descriptive figures and tables -> reports/
	uv run miscomm eda

all: ingest eda

demo:      ## full pipeline on the synthetic fixtures, written to a temp folder
	DSA210_PRIVATE_DIR=$${TMPDIR:-/tmp}/miscomm-demo \
	DSA210_RAW_SNAPSHOT=tests/fixtures/raw \
	DSA210_REPORTS_DIR=$${TMPDIR:-/tmp}/miscomm-demo/reports \
	uv run miscomm all

fixtures:  ## regenerate the synthetic raw exports
	uv run python tests/fixtures/make_fixtures.py

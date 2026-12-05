# Harborline RAG — Milestones 2 and 3

This package implements the setup guide's ingest and chunk/index milestones.

## Expected input
Put the nine Markdown knowledge-base files in `data/raw/`. Each file must begin
with YAML front matter containing:

```yaml
---
doc_id: fee-schedule-2026
title: 2026 Fee Schedule
product: deposit_accounts
effective_date: 2026-01-01
status: current
audience: public
version: "2026.1"  # optional in the guide's metadata list, retained if present
---
```

The six required fields are taken from `config/settings.yaml`. `version` is
optional in the guide's front-matter contract; the index stores it when present.
If your actual knowledge-base package uses a different field name, update the
configuration and model together rather than silently guessing.

## Install and run

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt

# From the project root:
python -m harborline_rag.ingest
python -m harborline_rag.index
```

For the `src/` layout, set the package path in the current shell:

```bash
export PYTHONPATH=src
```

The first index build downloads the configured embedding model. Output is
written to `data/index/chroma/`, `data/index/keyword_index.json`, and
`data/index/manifest.json`. These are generated artifacts; do not commit them.

## Milestone 3 behavior
- Heading-aware chunks prepend document title and heading path.
- Markdown tables are kept whole (a table may exceed the nominal chunk maximum).
- Each chunk carries `doc_id`, `status`, and `version` metadata in the index.
- Chroma stores dense vectors; `keyword_index.json` stores tokenized chunks for
  BM25/hybrid retrieval in the next milestone.

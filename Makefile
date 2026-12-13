# On Windows, or anywhere `python3` is not on PATH, run e.g. `make test PY=python`
PY ?= python3

.PHONY: help install test clear ambiguous niche samples ui graph check

help:
	@echo "make install     install dependencies"
	@echo "make test        run the test suite (no API keys needed)"
	@echo "make clear       demo: clear request, no pause"
	@echo "make ambiguous   demo: ambiguous request, pauses for input"
	@echo "make niche       demo: thin market, broaden-and-retry loop"
	@echo "make samples     regenerate samples/ using the current .env"
	@echo "make ui          run the Streamlit UI"
	@echo "make graph       print the compiled graph as mermaid"
	@echo "make check       tests + all three paths, non-interactive"
	@echo ""
	@echo "Override the interpreter with PY=python if python3 is not on PATH."

install:
	$(PY) -m pip install -r requirements.txt

test:
	$(PY) -m pytest -q

clear:
	$(PY) cli.py "Data Analyst, Bangalore"

ambiguous:
	$(PY) cli.py "Engineer, Texas"

niche:
	$(PY) cli.py "Quantum Computing Researcher, Pune"

samples:
	$(PY) scripts/make_samples.py

ui:
	$(PY) -m streamlit run ui/streamlit_app.py

graph:
	@$(PY) -c "from app.graph import graph_mermaid; print(graph_mermaid())"

check: test
	$(PY) cli.py "Data Analyst, Bangalore" --answers > /dev/null
	$(PY) cli.py "Engineer, Texas" --answers software Austin > /dev/null
	$(PY) cli.py "Quantum Computing Researcher, Pune" --answers > /dev/null
	@echo "all three paths completed"

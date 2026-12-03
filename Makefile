# Shortcuts for Mac/Linux. On Windows, run the python commands directly.
.PHONY: install pipeline features train evaluate score test app

install:
	pip install -r requirements.txt && pip install -e .

pipeline:
	python -m routesure.pipeline

features:
	python -m routesure.features

train:
	python -m routesure.train

evaluate:
	python -m routesure.evaluate

score:
	python -m routesure.score --date 2026-03-10

test:
	pytest

app:
	streamlit run app/streamlit_app.py

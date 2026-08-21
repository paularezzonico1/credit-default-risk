.PHONY: install run api notebook test docker-build docker-up docker-down

install:
	pip install -r requirements.txt

api:
	uvicorn api.main:app --reload

run:
	streamlit run app.py

notebook:
	jupyter nbconvert --to notebook --execute --inplace "notebooks/Credit Default Risk Analysis.ipynb"

test:
	pytest -q

docker-build:
	docker build -t credit-default-risk-api:latest .

docker-up:
	docker compose up --build

docker-down:
	docker compose down

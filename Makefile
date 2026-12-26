.PHONY: install run api notebook test experiments docker-build docker-up docker-down

install:
	pip install -r requirements.txt

# Retrain the leakage-safe pipeline, then run the four quantitative experiments
# (calibration, profit optimization, portfolio simulation, inference). Needs
# data/cs-training.csv. Regenerates reports/ and images/.
experiments:
	python train_model.py
	python experiments/run_calibration.py
	python experiments/run_profit_optimization.py
	python experiments/run_portfolio_simulation.py
	python experiments/run_inference.py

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

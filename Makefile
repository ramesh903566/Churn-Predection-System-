.PHONY: setup train evaluate serve test docker

setup:
	python3 -m venv venv
	./venv/bin/pip install -r requirements.txt

train:
	./venv/bin/python scripts/train.py

evaluate:
	./venv/bin/python scripts/evaluate.py

serve:
	./venv/bin/uvicorn app:app --reload --port 8000

test:
	./venv/bin/pytest tests/ -v

docker:
	docker build -t churn-api .
	docker run -p 8000:8000 churn-api

PY ?= .venv/bin/python
UV_PIP := uv pip install --python $(PY)
CONFIG ?= configs/eval.yaml

.PHONY: setup test lint data data-verify eda crops splits degrade-fig baselines audit robustness train calibrate final-eval detector live-spike demo live api docker report gate verify models clean-temp

setup:
	uv venv --python 3.12 .venv
	$(UV_PIP) -e ".[dev]"

test:
	.venv/bin/pytest -q

lint:
	.venv/bin/ruff check .
	.venv/bin/black --check .

data:
	$(PY) scripts/download_data.py

data-verify:
	$(PY) scripts/data_verify.py

eda:
	$(PY) scripts/eda.py

crops:
	$(PY) scripts/build_crop_cache.py

splits:
	$(PY) scripts/make_splits.py

degrade-fig:
	$(PY) scripts/degrade_fig.py

baselines:
	$(PY) scripts/run_baselines.py --config $(CONFIG)

audit:
	$(PY) scripts/run_e2b_audit.py

robustness:
	$(PY) scripts/robustness_grid.py --config $(CONFIG)

train:
	$(PY) scripts/train.py --config $(CONFIG)

calibrate:
	$(PY) scripts/calibrate.py --config $(CONFIG)

final-eval:
	$(PY) scripts/final_eval.py --config $(CONFIG)

detector:
	$(PY) scripts/train_detector.py

live-spike:
	$(PY) scripts/live_spike.py

demo:
	$(PY) app/gradio_app.py

live:
	.venv/bin/uvicorn spotcheck.api:app --host 127.0.0.1 --port 8000

api: live

docker:
	docker compose -f docker/compose.yaml up --build

report:
	$(PY) scripts/make_report.py

gate:
	$(PY) scripts/gate_check.py --gate $(GATE)

verify:
	$(PY) scripts/verify_numbers.py

models:
	$(PY) scripts/fetch_models.py

clean-temp:
	rm -rf /tmp/opencode/spotcheck-* outputs/*.tmp

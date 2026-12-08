# CairoGo Service (Part 3)

## Endpoints
- `GET /health` -> `{"status": "ok"}`
- `POST /predict` -> runs `predict.py` on `{"records": [...]}` and returns `{"predictions": [{"trip_id", "p_fail"}, ...]}`
- `POST /decide` -> runs `predict.py` then `policy.py` on `{"records": [...]}` and returns `{"decisions": [...], "summary": {...}}`

## Run Locally (from repository root)
```bash
uvicorn service.app:app --host 127.0.0.1 --port 8000
python service/test_request.py http://127.0.0.1:8000 team_data/CairoGo_pack_v03/holdout_inputs.csv
```

## Build and Run Docker (from repository root)
```bash
docker build -f service/Dockerfile -t cairogo-team .
docker run --rm -p 8000:8000 cairogo-team
python service/test_request.py http://127.0.0.1:8000 team_data/CairoGo_pack_v03/holdout_inputs.csv
```

Note: Public deployment is optional and not graded.

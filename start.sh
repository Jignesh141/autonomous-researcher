#!/bin/bash
cd "/Users/jigneshpatel/AI & LLM/web-research-orchestrator"
source venv/bin/activate
exec uvicorn api:app --host 0.0.0.0 --port 8000

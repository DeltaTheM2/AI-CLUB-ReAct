# ReAct / Tool-Calling Workshop (2 parts)

This folder contains a clean workshop scaffold:
- Part 1: Hosted LLM (OpenAI API) + tool calling + FastAPI endpoint + terminal client
- Part 2: Local LLM (vLLM OpenAI-compatible server) + same code, just switch `base_url`

## Folder layout
```
react_workshop_2part/
  prompts/
    system_tool_agent.md
  notebooks/
    part1_openai_tool_calling.ipynb
  server/
    app.py
  client/
    cli.py
  requirements.txt
```

## Install deps (client + server)
```bash
pip install -r requirements.txt
```

## Part 1 (OpenAI API)
1) Create `.env`:
```bash
OPENAI_API_KEY=...
OPENAI_MODEL=gpt-4o-mini
```

2) Run notebook:
- `notebooks/part1_openai_tool_calling.ipynb`

3) Run the demo API:
```bash
uvicorn server.app:app --reload --port 8080
```

4) Chat from terminal:
```bash
python client/cli.py --url http://localhost:8080/chat
```

## Part 2 (vLLM local)
Start a vLLM server (example):
```bash
vllm serve NousResearch/Hermes-2-Pro-Llama-3-8B   --api-key local-token   --enable-auto-tool-choice --tool-call-parser hermes
```

Then set:
```bash
USE_VLLM=true
VLLM_BASE_URL=http://localhost:8000/v1
VLLM_API_KEY=local-token
VLLM_MODEL=NousResearch/Hermes-2-Pro-Llama-3-8B
```

…and run the same notebook/server with `base_url` swapped.

Notes:
- Tool calling in vLLM may require a compatible chat template/parser for your model (e.g., Mistral/Hermes).
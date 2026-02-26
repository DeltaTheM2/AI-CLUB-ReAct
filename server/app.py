import os
import json
from typing import Any, Dict, List, Optional

from dotenv import load_dotenv
from fastapi import FastAPI
from pydantic import BaseModel
from openai import OpenAI

load_dotenv()

# ---- Config ----
USE_VLLM = os.getenv("USE_VLLM", "").lower() in ("1", "true", "yes")

OPENAI_MODEL = os.getenv("OPENAI_MODEL", "gpt-4o-mini")

VLLM_BASE_URL = os.getenv("VLLM_BASE_URL", "http://localhost:8000/v1")
VLLM_API_KEY = os.getenv("VLLM_API_KEY", "local-token")
VLLM_MODEL = os.getenv("VLLM_MODEL", "NousResearch/Hermes-2-Pro-Llama-3-8B")

MODEL = VLLM_MODEL if USE_VLLM else OPENAI_MODEL

client = OpenAI(
    base_url=(VLLM_BASE_URL if USE_VLLM else None),
    api_key=(VLLM_API_KEY if USE_VLLM else os.getenv("OPENAI_API_KEY")),
)

# ---- Tools (deterministic for workshop clarity) ----
CAPITALS = {
    "lithuania": "Vilnius",
    "france": "Paris",
    "japan": "Tokyo",
    "united kingdom": "London",
    "usa": "Washington, D.C.",
}

POPULAR_PLACES = {
    "vilnius": ["Gediminas' Tower", "Vilnius Old Town", "Cathedral Square", "Užupis", "Trakai Castle (day trip)"],
    "paris": ["Eiffel Tower", "Louvre Museum", "Notre-Dame (exterior)", "Montmartre", "Seine River walk"],
    "tokyo": ["Senso-ji", "Meiji Jingu", "Shibuya Crossing", "Tsukiji Outer Market", "Tokyo Skytree"],
    "london": ["British Museum", "Tower of London", "Westminster", "Borough Market", "Hyde Park"],
}

OTHER_CITIES = {
    "lithuania": ["Kaunas", "Klaipėda", "Šiauliai", "Panevėžys"],
    "france": ["Lyon", "Marseille", "Nice", "Bordeaux"],
    "united kingdom": ["Bath", "Oxford", "Cambridge", "York"],
}

def get_capital_city(country: str) -> str:
    return CAPITALS.get(country.strip().lower(), "Unknown (not in demo dataset)")

def get_popular_places(city: str) -> str:
    places = POPULAR_PLACES.get(city.strip().lower(), [])
    return ", ".join(places) if places else "Unknown (not in demo dataset)"

def get_other_cities_in_the_country(country: str) -> str:
    cities = OTHER_CITIES.get(country.strip().lower(), [])
    return ", ".join(cities) if cities else "Unknown (not in demo dataset)"

TOOL_FUNCS = {
    "get_capital_city": lambda **kw: get_capital_city(kw["country"]),
    "get_popular_places": lambda **kw: get_popular_places(kw["city"]),
    "get_other_cities_in_the_country": lambda **kw: get_other_cities_in_the_country(kw["country"]),
}

TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "get_capital_city",
            "description": "Get the capital city of a country.",
            "parameters": {
                "type": "object",
                "properties": {
                    "country": {"type": "string", "description": "Country name, e.g. 'Lithuania'"}
                },
                "required": ["country"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "get_popular_places",
            "description": "Get popular tourist places for a city.",
            "parameters": {
                "type": "object",
                "properties": {
                    "city": {"type": "string", "description": "City name, e.g. 'Vilnius'"}
                },
                "required": ["city"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "get_other_cities_in_the_country",
            "description": "Get other notable cities in a country worth visiting.",
            "parameters": {
                "type": "object",
                "properties": {
                    "country": {"type": "string", "description": "Country name, e.g. 'Lithuania'"}
                },
                "required": ["country"]
            }
        }
    },
]

SYSTEM_PROMPT = open(r"./prompts/system_tool_agent.md", "r", encoding="utf-8").read()

def run_agent(user_msg: str, history: Optional[List[Dict[str, Any]]] = None, max_steps: int = 6) -> Dict[str, Any]:
    messages: List[Dict[str, Any]] = [{"role": "system", "content": SYSTEM_PROMPT}]
    if history:
        messages.extend(history[-6:])
    messages.append({"role": "user", "content": user_msg})

    trace = []
    for _ in range(max_steps):
        resp = client.chat.completions.create(
            model=MODEL,
            messages=messages,
            tools=TOOLS,
            tool_choice="auto",
            temperature=1,
        )
        msg = resp.choices[0].message
        tool_calls = getattr(msg, "tool_calls", None)

        if tool_calls:
            for tc in tool_calls:
                tool_name = tc.function.name
                args = json.loads(tc.function.arguments or "{}")
                result = TOOL_FUNCS[tool_name](**args) if tool_name in TOOL_FUNCS else f"Unknown tool: {tool_name}"

                trace.append({"tool": tool_name, "args": args, "result": result})

                messages.append({"role": "assistant", "content": msg.content or "", "tool_calls": [tc]})
                messages.append({"role": "tool", "tool_call_id": tc.id, "content": str(result)})
            continue

        final = msg.content or ""
        return {"answer": final, "trace": trace, "messages": messages[-8:]}

    return {"answer": "Stopped: max steps reached.", "trace": trace, "messages": messages[-8:]}

app = FastAPI(title="ReAct Workshop Agent API")

class ChatIn(BaseModel):
    message: str
    history: Optional[List[Dict[str, Any]]] = None

@app.post("/chat")
def chat(body: ChatIn):
    return run_agent(body.message, history=body.history)
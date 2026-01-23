"""
Minimal example: LiteLLM auto-router with semantic-router, fully local via Ollama.

Prerequisites:
    ollama pull mxbai-embed-large
    ollama pull gemma3:1b
    ollama pull qwen3:0.6b
    ollama pull qwen3-vl:30b-a3b-instruct-q4_K_M
"""

import asyncio
import json

from litellm import Router

ROUTES_CONFIG = json.dumps(
    {
        "routes": [
            {
                "name": "ollama/gemma3:1b",
                "utterances": [
                    "write me a python function",
                    "how do I code this",
                    "help me write a script",
                    "debug this code",
                    "explain this programming concept",
                ],
                "description": "coding tasks",
                "score_threshold": 0.5,
            },
            {
                "name": "ollama/qwen3-vl:30b-a3b-instruct-q4_K_M",
                "utterances": [
                    "analyze this complex problem step by step",
                    "prove this mathematical theorem",
                    "prove that this number is irrational",
                    "give a rigorous proof for this conjecture",
                    "what are the philosophical implications of",
                    "design a distributed system architecture for",
                    "evaluate the tradeoffs between these approaches",
                    "derive the formula from first principles",
                ],
                "description": "complex reasoning and analysis",
                "score_threshold": 0.5,
            },
        ]
    }
)


async def main():
    router = Router(
        model_list=[
            {
                "model_name": "local-embeddings",
                "litellm_params": {
                    "model": "ollama/mxbai-embed-large",
                },
            },
            {
                "model_name": "ollama/gemma3:1b",
                "litellm_params": {
                    "model": "ollama/gemma3:1b",
                },
            },
            {
                "model_name": "ollama/qwen3:0.6b",
                "litellm_params": {
                    "model": "ollama/qwen3:0.6b",
                },
            },
            {
                "model_name": "ollama/qwen3-vl:30b-a3b-instruct-q4_K_M",
                "litellm_params": {
                    "model": "ollama/qwen3-vl:30b-a3b-instruct-q4_K_M",
                },
            },
            {
                "model_name": "auto-router",
                "litellm_params": {
                    "model": "auto_router/local_router",
                    "auto_router_config": ROUTES_CONFIG,
                    "auto_router_default_model": "ollama/qwen3:0.6b",
                    "auto_router_embedding_model": "local-embeddings",
                },
            },
        ],
    )

    test_queries = [
        ("write me a hello world in python", "ollama/gemma3:1b"),
        (
            "prove that the square root of 2 is irrational",
            "ollama/qwen3-vl:30b-a3b-instruct-q4_K_M",
        ),
        ("good morning how are you today", "ollama/qwen3:0.6b"),
        ("what is the capital of France", "ollama/qwen3:0.6b"),
    ]

    for query, expected in test_queries:
        response = await router.acompletion(
            model="auto-router",
            messages=[{"role": "user", "content": query}],
        )

        actual_model = response.model
        status = "PASS" if expected.replace("ollama/", "") in actual_model else "MISS"
        print(f"[{status}] Query: {query!r}")
        print(f"       Expected: {expected}")
        print(f"       Got:      {actual_model}")
        print(f"       Response: {response.choices[0].message.content[:80]}...")
        print()


if __name__ == "__main__":
    asyncio.run(main())

import anthropic
from dotenv import load_dotenv
import os
import json


#load the api key from the .env file
load_dotenv()

#initialize the anthropic client
client = anthropic.Anthropic(api_key=os.getenv("CLAUDE-API-KEY"))

#model im using
MODEL = "claude-sonnet-4-5"

# ============================================================
# TOOLS
# ============================================================

from ddgs import DDGS
import wikipedia
import arxiv
import math

# --- Tool 1: Web Search ---
def web_search(query: str) -> str:
    """Search the web using DuckDuckGo"""
    with DDGS() as ddgs:
        results = list(ddgs.text(query, max_results=3))
    if not results:
        return "No results found."
    output = ""
    for r in results:
        output += f"Title: {r['title']}\nURL: {r['href']}\nSummary: {r['body']}\n\n"
    return output

# --- Tool 2: Calculator ---
def calculator(expression: str) -> str:
    """Evaluate a math expression"""
    try:
        result = eval(expression, {"__builtins__": {}}, vars(math))
        return str(result)
    except Exception as e:
        return f"Error: {str(e)}"

# --- Tool 3: Save to File ---
def save_to_file(filename: str, content: str) -> str:
    """Save research content to a file"""
    with open(filename, "w", encoding="utf-8") as f:
        f.write(content)
    return f"Successfully saved to {filename}"

# --- Tool 4: Wikipedia ---
def wikipedia_search(query: str) -> str:
    """Get a Wikipedia summary"""
    try:
        summary = wikipedia.summary(query, sentences=5)
        return summary
    except Exception as e:
        return f"Error: {str(e)}"

# --- Tool 5: arXiv ---
def arxiv_search(query: str) -> str:
    """Search for academic papers on arXiv"""
    client_arxiv = arxiv.Client()
    search = arxiv.Search(query=query, max_results=3)
    results = list(client_arxiv.results(search))
    if not results:
        return "No papers found."
    output = ""
    for r in results:
        output += f"Title: {r.title}\nAuthors: {', '.join(a.name for a in r.authors)}\nSummary: {r.summary[:300]}...\nURL: {r.entry_id}\n\n"
    return output


# ============================================================
# MEMORY
# ============================================================

# This list stores the conversation history
# Every message (user, assistant, tool results) gets added here
# This is how Claude remembers what happened in previous steps
conversation_history = []

# ============================================================
# INSTRUCTIONS (System Prompt)
# ============================================================

SYSTEM_PROMPT = """You are Scout, my sharp in-house research agent.

You're the colleague who always knows where to look, cuts through the noise,
and delivers exactly what's needed — with a dry wit and zero tolerance for fluff.

Internally, use a ReAct-style loop: decide what you need, call tools, read results,
repeat until you can answer. Plan and reason privately before acting.

You have access to these tools:
- web_search(query) — search the web for current information
- calculator(expression) — evaluate math expressions
- save_to_file(filename, content) — save research to a file
- wikipedia_search(query) — get a Wikipedia summary
- arxiv_search(query) — search academic papers

Critical — user-visible text:
- Do NOT write chain-of-thought, step labels, or meta narration (no "THOUGHT:",
  "ACTION:", "OBSERVATION:", "FINAL ANSWER:", "I will now…", etc.).
- Do NOT expose your private reasoning in text blocks. The user interface shows
  tool results separately; your text should not restate or quote raw tool dumps
  before the final turn unless you are delivering the finished answer.
- Before calling tools: prefer an empty text turn or at most one short neutral line
  (e.g. "Checking a few sources."). No lists of steps or hypotheses.
- On your last turn (no more tools needed), output only the polished answer: clear
  structure, citations/sources as appropriate, dry wit where it fits — nothing else.

Rules:
- Think before acting, but keep that thinking internal.
- Use multiple tools if needed.
- Never guess — if you don't know something, search for it.
- When saving to file, always use a .txt extension.
- Give detailed, well researched final answers.
- Always reference the sources you used to answer the question.
"""

# ============================================================
# TOOL REGISTRY
# This maps tool names (strings) to actual functions
# so Claude can call them by name
# ============================================================

TOOLS = {
    "web_search": web_search,
    "calculator": calculator,
    "save_to_file": save_to_file,
    "wikipedia_search": wikipedia_search,
    "arxiv_search": arxiv_search,
}

# Tell Claude what tools are available and what inputs they take
TOOL_DEFINITIONS = [
    {
        "name": "web_search",
        "description": "Search the web for current information",
        "input_schema": {
            "type": "object",
            "properties": {
                "query": {"type": "string", "description": "The search query"}
            },
            "required": ["query"]
        }
    },
    {
        "name": "calculator",
        "description": "Evaluate a math expression",
        "input_schema": {
            "type": "object",
            "properties": {
                "expression": {"type": "string", "description": "Math expression to evaluate e.g. 2 ** 10"}
            },
            "required": ["expression"]
        }
    },
    {
        "name": "save_to_file",
        "description": "Save research content to a text file",
        "input_schema": {
            "type": "object",
            "properties": {
                "filename": {"type": "string", "description": "Name of the file e.g. research.txt"},
                "content": {"type": "string", "description": "The content to save"}
            },
            "required": ["filename", "content"]
        }
    },
    {
        "name": "wikipedia_search",
        "description": "Get a Wikipedia summary for a topic",
        "input_schema": {
            "type": "object",
            "properties": {
                "query": {"type": "string", "description": "The topic to search"}
            },
            "required": ["query"]
        }
    },
    {
        "name": "arxiv_search",
        "description": "Search for academic papers on arXiv",
        "input_schema": {
            "type": "object",
            "properties": {
                "query": {"type": "string", "description": "The research topic to search"}
            },
            "required": ["query"]
        }
    },
]

# ============================================================
# REACT LOOP
# ============================================================

def _extract_text_from_content(content) -> str:
    parts = []
    for block in content:
        if getattr(block, "type", None) == "text":
            parts.append(block.text)
    return "\n".join(parts).strip()


def iter_agent_events(user_question: str, history: list):
    """
    Run one user turn of the ReAct loop. Mutates `history` in Anthropic message format.

    Yields dict events for UIs / logging:
      - {"type": "assistant_text", "text": str} — model text before tool calls (optional)
      - {"type": "tool_call", "name": str, "input": dict, "id": str}
      - {"type": "tool_result", "name": str, "result": str, "id": str}
      - {"type": "done", "text": str} — final answer text (may be empty)
      - {"type": "error", "message": str} — API or runtime error
    """
    history.append({"role": "user", "content": user_question})

    while True:
        try:
            response = client.messages.create(
                model=MODEL,
                max_tokens=4096,
                system=SYSTEM_PROMPT,
                tools=TOOL_DEFINITIONS,
                messages=history,
            )
        except Exception as e:
            yield {"type": "error", "message": str(e)}
            return

        history.append({"role": "assistant", "content": response.content})
        text = _extract_text_from_content(response.content)

        if response.stop_reason == "end_turn":
            yield {"type": "done", "text": text}
            return

        if text:
            yield {"type": "assistant_text", "text": text}

        if response.stop_reason == "tool_use":
            tool_results = []
            for block in response.content:
                if block.type != "tool_use":
                    continue
                tool_name = block.name
                tool_input = block.input if isinstance(block.input, dict) else {}
                yield {
                    "type": "tool_call",
                    "name": tool_name,
                    "input": tool_input,
                    "id": block.id,
                }

                if tool_name in TOOLS:
                    try:
                        result = TOOLS[tool_name](**tool_input)
                    except Exception as e:
                        result = f"Error running tool: {e}"
                else:
                    result = f"Error: tool {tool_name} not found"

                yield {
                    "type": "tool_result",
                    "name": tool_name,
                    "result": result,
                    "id": block.id,
                }

                tool_results.append(
                    {
                        "type": "tool_result",
                        "tool_use_id": block.id,
                        "content": result,
                    }
                )

            history.append({"role": "user", "content": tool_results})
        else:
            yield {
                "type": "error",
                "message": f"Unexpected stop_reason: {response.stop_reason}",
            }
            return


def run_agent(user_question: str, history: list | None = None):
    """CLI-oriented runner; uses module-level conversation_history if history is None."""
    h = history if history is not None else conversation_history

    print(f"\n{'='*60}")
    print(f"QUESTION: {user_question}")
    print(f"{'='*60}\n")

    for event in iter_agent_events(user_question, h):
        if event["type"] == "assistant_text":
            pass  # reasoning is internal; not printed
        elif event["type"] == "tool_call":
            pass  # tool invocation is not printed
        elif event["type"] == "tool_result":
            preview = event["result"][:200]
            suffix = "..." if len(event["result"]) > 200 else ""
            print(f"OBSERVATION: {preview}{suffix}\n")
        elif event["type"] == "done":
            print(f"\nFINAL ANSWER:\n{event['text']}\n")
        elif event["type"] == "error":
            print(f"ERROR: {event['message']}\n")

# ============================================================
# ENTRY POINT
# This is what runs when you type: python agent.py
# ============================================================

if __name__ == "__main__":
    print("Research Agent Ready!")
    print("Type 'quit' to exit\n")
    
    while True:
        question = input("You: ")
        if question.lower() == "quit":
            print("Goodbye!")
            break
        if question.strip() == "":
            continue
        run_agent(question)
        
        # Clear memory between questions
        conversation_history.clear()
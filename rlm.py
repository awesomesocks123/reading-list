"""
Recursive Language Model (RLM) Implementation
Based on: "Recursive Language Models" — Zhang, Kraska, Khattab (MIT CSAIL, 2025)
https://arxiv.org/abs/2512.24601

Architecture:
  - The prompt/context is stored as a variable in a Python REPL, NOT fed into the LLM directly
  - A "root" LLM writes code to inspect, filter, and chunk the context
  - That code can call a "sub" LLM on specific chunks
  - The REPL executes the code and feeds results back to the root LLM
  - This loops until the root LLM emits FINAL(...) or FINAL_VAR(...)
"""

import re
import ast
import sys
import traceback
from io import StringIO
from openai import OpenAI  # swap for anthropic, ollama, etc.

# ── Config ─────────────────────────────────────────────────────────────────────

ROOT_MODEL = "gpt-4o"       # the "smart" model that writes the REPL code
SUB_MODEL  = "gpt-4o-mini"  # the cheaper model called recursively on chunks
MAX_TURNS  = 20             # max REPL iterations before we force a final answer
REPL_OUTPUT_LIMIT = 4000    # truncate REPL stdout fed back to root LLM

client = OpenAI()           # reads OPENAI_API_KEY from env

# ── System prompt (faithful to the paper's Appendix D) ─────────────────────────

def build_system_prompt(context, context_type="string"):
    total_len = len(context) if isinstance(context, str) else sum(len(c) for c in context)
    chunk_lens = (
        [len(context)]
        if isinstance(context, str)
        else [len(c) for c in context]
    )
    return f"""You are tasked with answering a query with associated context. You can access, transform, and analyze this context interactively in a REPL environment that can recursively query sub-LLMs, which you are strongly encouraged to use as much as possible. You will be queried iteratively until you provide a final answer.

Your context is a {context_type} with {total_len} total characters, and is broken up into chunks of char lengths: {chunk_lens}.

The REPL environment is initialized with:
1. A 'context' variable that contains extremely important information about your query. You should check the content of the 'context' variable to understand what you are working with. Make sure you look through it sufficiently as you answer your query.
2. A 'llm_query' function that allows you to query an LLM (that can handle around 500K chars) inside your REPL environment.
3. The ability to use 'print()' statements to view the output of your REPL code and continue your reasoning.

You will only be able to see truncated outputs from the REPL environment, so you should use the llm_query function on variables you want to analyze. Use these variables as buffers to build up your final answer.

Make sure to explicitly look through the entire context in REPL before answering your query. A good strategy:
  1. Peek at the context to figure out its structure
  2. Choose a chunking strategy based on what you see
  3. Process each chunk (optionally calling llm_query per chunk)
  4. Aggregate the results into a final answer

When you want to execute Python code in the REPL environment, wrap it in triple backticks with 'repl' language identifier:
```repl
chunk = context[:5000]
answer = llm_query(f"What is relevant here? {{chunk}}")
print(answer)
```

IMPORTANT: When you are done, provide your final answer using one of:
1. FINAL(your answer here)          — for a direct string answer
2. FINAL_VAR(variable_name)         — to return a variable from the REPL

Think step by step and execute immediately — do not say "I will do X", just do it."""


# ── Sub-LLM callable from inside the REPL ─────────────────────────────────────

def make_llm_query_fn(query: str):
    """
    Returns a function that the model's generated code can call as llm_query(...).
    Each call is a fresh, small-context LLM call on whatever chunk the root passes in.
    This is the "recursive" part of RLM.
    """
    def llm_query(prompt_with_chunk: str) -> str:
        response = client.chat.completions.create(
            model=SUB_MODEL,
            messages=[
                {"role": "system", "content": f"Answer the following based on the provided context. Original query: {query}"},
                {"role": "user",   "content": prompt_with_chunk},
            ],
            max_tokens=1024,
        )
        return response.choices[0].message.content
    return llm_query


# ── REPL executor ──────────────────────────────────────────────────────────────

def execute_repl(code: str, repl_env: dict) -> str:
    """
    Runs code inside the persistent REPL environment (repl_env dict).
    Captures stdout and any exceptions.
    Returns the captured output (truncated to REPL_OUTPUT_LIMIT).
    """
    stdout_capture = StringIO()
    old_stdout = sys.stdout
    sys.stdout = stdout_capture
    try:
        exec(compile(code, "<repl>", "exec"), repl_env)
        output = stdout_capture.getvalue()
    except Exception:
        output = traceback.format_exc()
    finally:
        sys.stdout = old_stdout

    if len(output) > REPL_OUTPUT_LIMIT:
        output = output[:REPL_OUTPUT_LIMIT] + f"\n... [truncated, {len(output)} chars total]"
    return output or "(no output)"


# ── Parse model response for REPL blocks and FINAL answers ────────────────────

def extract_repl_block(text: str):
    match = re.search(r"```repl\s*(.*?)```", text, re.DOTALL)
    return match.group(1).strip() if match else None

def extract_final(text: str):
    # FINAL(answer)
    m = re.search(r"FINAL\((.+?)\)\s*$", text, re.DOTALL)
    if m:
        return m.group(1).strip()
    # FINAL_VAR(varname) — resolved against repl_env later
    m = re.search(r"FINAL_VAR\((\w+)\)", text)
    if m:
        return ("__VAR__", m.group(1).strip())
    return None


# ── Main RLM loop ──────────────────────────────────────────────────────────────

def rlm_query(query: str, context) -> str:
    """
    Run an RLM query.

    Args:
        query:   The question to answer.
        context: Either a str (single document) or list[str] (corpus of docs).

    Returns:
        Final answer string.
    """
    context_type = "string" if isinstance(context, str) else f"list of {len(context)} strings"
    system_prompt = build_system_prompt(context, context_type)

    # Persistent REPL environment — context and llm_query live here
    repl_env = {
        "context":   context,
        "llm_query": make_llm_query_fn(query),
    }

    # Conversation history for the root LLM
    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user",   "content": query},
    ]

    print(f"\n{'='*60}")
    print(f"QUERY: {query}")
    print(f"CONTEXT: {context_type}, {len(context) if isinstance(context, str) else sum(len(c) for c in context)} chars total")
    print('='*60)

    for turn in range(MAX_TURNS):
        # ── Root LLM generates next action ──────────────────────────────────
        response = client.chat.completions.create(
            model=ROOT_MODEL,
            messages=messages,
            max_tokens=2048,
        )
        assistant_msg = response.choices[0].message.content
        messages.append({"role": "assistant", "content": assistant_msg})

        print(f"\n[Turn {turn+1}] Root LLM response:")
        print(assistant_msg[:500] + ("..." if len(assistant_msg) > 500 else ""))

        # ── Check for final answer ───────────────────────────────────────────
        final = extract_final(assistant_msg)
        if final:
            if isinstance(final, tuple) and final[0] == "__VAR__":
                var_name = final[1]
                result = repl_env.get(var_name, f"[variable '{var_name}' not found in REPL]")
                print(f"\n✓ FINAL_VAR({var_name}) → {str(result)[:200]}")
                return str(result)
            else:
                print(f"\n✓ FINAL → {str(final)[:200]}")
                return final

        # ── Execute any REPL code block ──────────────────────────────────────
        repl_code = extract_repl_block(assistant_msg)
        if repl_code:
            print(f"\n[REPL executing]:\n{repl_code[:300]}{'...' if len(repl_code)>300 else ''}")
            repl_output = execute_repl(repl_code, repl_env)
            print(f"\n[REPL output]: {repl_output[:300]}{'...' if len(repl_output)>300 else ''}")

            # Feed REPL output back as next user message
            messages.append({
                "role": "user",
                "content": f"REPL output:\n{repl_output}\n\nContinue. When done, use FINAL(...) or FINAL_VAR(...)."
            })
        else:
            # No code block and no FINAL — nudge the model
            messages.append({
                "role": "user",
                "content": "Please continue your analysis using the REPL, or provide your final answer with FINAL(...) or FINAL_VAR(...)."
            })

    return "[Max turns reached — no final answer produced]"


# ── Example usage ──────────────────────────────────────────────────────────────

if __name__ == "__main__":

    # Example 1: Single long document — the model will chunk it in the REPL
    long_document = """
    Q1 Revenue Report — Acme Corp
    ================================
    January: Product sales $1.2M, Services $400K, Total $1.6M
    February: Product sales $980K, Services $510K, Total $1.49M
    March: Product sales $1.5M, Services $600K, Total $2.1M

    Q2 Revenue Report — Acme Corp
    ================================
    April: Product sales $1.8M, Services $620K, Total $2.42M
    May: Product sales $2.1M, Services $700K, Total $2.8M
    June: Product sales $1.9M, Services $650K, Total $2.55M

    Notable events:
    - Feb dip caused by supply chain delays in Asia
    - March recovery driven by new enterprise deal with FinTech partners
    - May record driven by summer promotion campaign
    """ * 50  # multiply to simulate a large document

    answer = rlm_query(
        query="What was the total revenue for Q1 vs Q2, and what caused the February dip?",
        context=long_document,
    )
    print(f"\n{'='*60}\nFINAL ANSWER:\n{answer}\n{'='*60}")


    # Example 2: Corpus of documents — model decides how to traverse them
    documents = [
        "Alice works at Anthropic as a research engineer. She joined in 2022.",
        "Bob is a product manager at OpenAI. He previously worked at Google.",
        "Carol is the CTO of DeepMind. She has a PhD from Stanford.",
        "David founded a startup called NeuralWave in 2023.",
        "Alice and Carol collaborated on a joint safety paper in 2024.",
    ] * 20  # simulate a large corpus

    answer = rlm_query(
        query="Who works at Anthropic and what did they collaborate on?",
        context=documents,
    )
    print(f"\n{'='*60}\nFINAL ANSWER:\n{answer}\n{'='*60}")
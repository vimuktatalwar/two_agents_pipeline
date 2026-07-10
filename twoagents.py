import os
from openai import OpenAI
from dotenv import load_dotenv

load_dotenv()
client = OpenAI()

# ─────────────────────────────────────────────────────────────────────────────
# A minimal two-agent pipeline: Orchestrator → Researcher → Summariser
#
# This is a simplified multi-agent system built with plain Python.
# In Week 4, we'll rebuild this properly using LangGraph's StateGraph.
# For now, the goal is to understand the DATA FLOW between agents.
# ─────────────────────────────────────────────────────────────────────────────

def call_llm(system: str, user: str, model: str = "gpt-4o-mini") -> str:
    """Helper: one-shot LLM call. Returns the response string."""
    response = client.chat.completions.create(
        model=model,
        messages=[
            {"role": "system", "content": system},
            {"role": "user",   "content": user},
        ],
        temperature=0.3,
    )
    return response.choices[0].message.content.strip()


# ── Worker Agent 1: Researcher ────────────────────────────────────────────────
def researcher_agent(topic: str) -> dict:
    """
    Researcher agent: given a topic, produces structured research notes.
    In a real system, this agent would use web search / RAG tools.
    For now, it uses the LLM's parametric knowledge (training data).
    """
    print(f"\n[Researcher] Starting research on: '{topic}'")

    system = """You are a research specialist. Given a topic, produce:
    1. A 3-sentence factual overview
    2. Three key facts with brief explanations
    3. One important limitation or caveat about this topic

    Format your output clearly with these three numbered sections."""

    research_notes = call_llm(system, f"Research topic: {topic}")
    print(f"[Researcher] Notes generated ({len(research_notes)} chars)")

    return {
        "topic": topic,
        "research_notes": research_notes,
        "agent": "researcher",
    }


# ── Worker Agent 2: Summariser ────────────────────────────────────────────────
def summariser_agent(research_output: dict) -> dict:
    """
    Summariser agent: takes the researcher's notes and produces a
    clean, audience-friendly summary.

    KEY CONCEPT: This agent receives a DICT from the previous agent,
    not the original user input. It only knows what it was given.
    This is message-passing between agents.
    """
    print(f"\n[Summariser] Processing research on: '{research_output['topic']}'")

    system = """You are a skilled communicator. Given research notes,
    write a clear 2-paragraph summary for a non-technical audience.
    Use simple language. Highlight the most important insight.
    End with one practical takeaway."""

    user = f"""Topic: {research_output['topic']}

Research notes:
{research_output['research_notes']}

Write the audience-friendly summary now."""

    summary = call_llm(system, user)
    print(f"[Summariser] Summary ready ({len(summary)} chars)")

    return {
        "topic": research_output["topic"],
        "research_notes": research_output["research_notes"],
        "summary": summary,
        "agent": "summariser",
    }


# ── Orchestrator ──────────────────────────────────────────────────────────────
def orchestrator(user_request: str) -> str:
    """
    Orchestrator: routes tasks to the right agents in sequence.
    This is the simplest possible orchestration — a hardcoded pipeline.
    In Week 4 (LangGraph), the orchestrator will be an LLM that decides
    which agent to call dynamically.
    """
    print(f"\n{'='*60}")
    print(f"[Orchestrator] New request: '{user_request}'")
    print(f"{'='*60}")

    # Step 1: Route to researcher
    research_output = researcher_agent(user_request)

    # Step 2: Pass researcher output to summariser
    final_output = summariser_agent(research_output)

    # Step 3: Return the final synthesised result to user
    print(f"\n[Orchestrator] Pipeline complete. Returning to user.")
    return final_output["summary"]


# ── Run it ────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    result = orchestrator("How does transformer attention work?")
    print(f"\n{'='*60}")
    print("FINAL OUTPUT TO USER:")
    print(f"{'='*60}")
    print(result)

# ────────────────────────────────────────────────────────────────────────────
# EXTENSION CHALLENGE (for fast students):
# Add a third agent: "Fact Checker" that receives both the research_notes
# and the summary, and flags any claims in the summary not supported by
# the research_notes. Where would you add it in the orchestrator?
# ────────────────────────────────────────────────────────────────────────────
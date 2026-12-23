# Multi-Agent Workflow System

An agent that **plans, calls tools, remembers context across sessions, and
hands off to a human when it's unsure** -- built on:

| Concern            | Choice                                              |
|---------------------|------------------------------------------------------|
| Orchestration        | **LangGraph** (Python)                               |
| Models               | **OpenAI / Anthropic**, swappable via config          |
| Memory                | **PostgreSQL** (durable: sessions, transcript, handoffs, LangGraph checkpoints) + **Chroma** (semantic recall) |
| Queue                 | **Redis + Celery**                                    |
| Frontend              | **Streamlit** (see "Why Streamlit, not React" below)  |

## What this actually does

Most "AI agent" demos are a single request-response loop: you ask something,
the model answers, done. This is closer to what you'd actually want running
an automated support or ops agent in production, because it handles the
parts a single request-response loop can't:

- **It plans and uses tools, not just chat.** Ask it something that needs a
  calculation, a knowledge-base lookup, or filing a ticket, and it decides
  which tool to call, calls it, looks at the result, and decides what to do
  next -- looping through tool calls until it has a real answer, not just
  echoing back what you asked.
- **It remembers across separate conversations.** If you tell it something
  in one session, it can recall that fact in a completely unrelated session
  later, because what it learns gets written to a database rather than
  living only in that one conversation's context window.
- **It knows when to stop guessing.** If it genuinely isn't sure about
  something that matters, it pauses the conversation, puts it in front of a
  person, and waits -- it doesn't bluff an answer just because it was asked
  a question. Once a person responds, it picks up exactly where it left off.
- **Work happens in the background, not in the request.** You send a
  message and get a task ID back immediately; a separate worker process
  actually runs the agent and can take as long as it needs, which matters
  once "calling a tool" might mean something slow like a database query or
  another API call.

If none of that sounds familiar yet, the short version of how each piece
fits together: **LangGraph** is the library that models the agent's
decision-making as a graph of steps (think a flowchart it walks through on
every turn) instead of a flat script. **Celery** is a task queue -- it lets
you say "run this, but not right now in this web request, hand it to a
worker" so a slow agent turn doesn't block whoever is waiting on a reply.
**Redis** is what Celery uses to pass that work from the API to the worker.
**Postgres** is the system of record for everything that needs to survive a
restart (conversations, pending handoffs, the agent's own internal
checkpoints). **Chroma** is a vector database -- it stores text as number
sequences ("embeddings") that capture meaning, so the agent can later search
"what do I know that's relevant to this?" by meaning rather than exact
keyword match.

## Architecture

```
┌────────────┐   HTTP    ┌─────────────┐  .delay()  ┌────────────────┐
│ Streamlit  │ ─────────▶│  FastAPI    │───────────▶│  Redis (broker) │
│ frontend   │◀───────── │  (api/)     │◀─────────  │                 │
└────────────┘  poll     └─────────────┘  poll       └────────────────┘
                               │                              │
                        reads/writes                   picked up by
                               │                              ▼
                               │                     ┌──────────────────┐
                               ▼                     │  Celery worker   │
                        ┌─────────────┐               │  (worker/tasks)  │
                        │  Postgres   │◀──────────────│  runs one graph  │
                        │ sessions,   │   checkpoints  │  "turn"          │
                        │ transcript, │   + reads/     └──────────────────┘
                        │ handoffs    │   writes                │
                        └─────────────┘                        │
                               ▲                                ▼
                               │                     ┌──────────────────┐
                               └─────────────────────│  LangGraph app   │
                                   memory writes      │  (app/graph.py)  │
                                                       │  retrieve_memory │
                                                       │  → planner       │
                                                       │  → tools ⇄planner│
                                                       │  → write_memory  │
                                                       └──────────────────┘
                                                                │
                                                         recall/remember
                                                                ▼
                                                       ┌──────────────────┐
                                                       │  Chroma           │
                                                       │  (semantic memory)│
                                                       └──────────────────┘
```

The graph itself:

```
START → retrieve_memory → planner ──(tool_calls?)──▶ tools ──▶ planner
                                \──(final answer, or step cap)──▶ write_memory → END
```

`retrieve_memory` runs once per incoming message and injects a
`SystemMessage` with whatever long-term memory looks relevant (pulled from
Chroma, scored by similarity). `write_memory` runs once the planner gives a
final answer, and persists a summary of the exchange back into long-term
memory (both a durable Postgres row and a Chroma embedding).

## How "hand off to a human when unsure" actually works

This is **not** a special branch in the graph. It's a tool
(`request_human_review`, in `app/tools.py`) that the planner LLM can choose
to call like any other tool -- the system prompt tells it when to reach for
it (ambiguous request, high-stakes action, a tool result that looks wrong).
Internally, the tool calls `langgraph.types.interrupt(...)`, which pauses
the *entire graph run* -- the pause is persisted via the Postgres
checkpointer, not held in memory -- until a human supplies an answer and
the run is resumed with `Command(resume=answer)`. Because it executes
inside the ordinary prebuilt `ToolNode` like every other tool, there is no
special routing logic for it anywhere in `app/graph.py`.

This was not assumed from memory -- LangGraph's human-in-the-loop API has
changed across versions, so before writing a line of the graph I installed
the pinned version (`langgraph==1.3.5`) and ran a standalone script
confirming: (a) `interrupt()` called inside a node pauses `invoke()` and
returns an `__interrupt__` key with the payload; (b) `get_state()` shows
the pending task; (c) `invoke(Command(resume=...))` resumes from exactly
that point; and (d) `interrupt()` called from *inside a tool function*,
executed by the prebuilt `ToolNode`, behaves identically. Only after all
four were verified live did the real `request_human_review` tool get built
on top of it.

## Why Celery at all, given the checkpointer already persists pauses?

Three reasons, independent of the handoff mechanism:
1. **Decoupling** -- the API returns a task id instantly instead of holding
   an HTTP connection open for a multi-step agent loop + LLM calls.
2. **Retries** -- a transient provider error gets Celery's retry/backoff for
   free (see `max_retries` on both tasks in `worker/tasks.py`).
3. **A natural home for background upkeep** (e.g. alerting on handoffs
   that have sat pending too long) via Celery beat, independent of any
   particular web request.

## Why LangChain's chat model wrappers, not raw OpenAI/Anthropic SDK calls

This project's companion repos (LLM Gateway, RAG Pipeline) hand-roll a thin
provider abstraction over the raw SDKs. Here, that would be fighting the
framework: LangGraph's state and the prebuilt `ToolNode` both operate on
`langchain_core.messages` objects and expect `.bind_tools()` in LangChain's
calling convention. Using `ChatOpenAI` / `ChatAnthropic` means tool-call
message plumbing (the `AIMessage.tool_calls` / `ToolMessage` round trip) is
exactly what the ecosystem already does correctly, instead of
re-implementing it by hand.

Tools themselves are plain functions decorated with LangChain's `@tool` --
the JSON schema the LLM sees is derived from type hints and the docstring,
so there's no hand-written schema to keep in sync (see `app/tools.py`).

## Why Streamlit, not React

The stack was specified as "Streamlit/React." Streamlit was built as the
one complete, working frontend: it fits the rest of the stack (pure
Python, fast to iterate), and a chat UI + a handoff review queue is
squarely what it's good at. The API (`api/main.py`) is a plain REST
surface the frontend calls over HTTP with no framework-specific coupling --
a React frontend could be dropped in against the exact same endpoints
without touching the backend at all.

## Project layout

```
app/
  config.py            Settings (pydantic-settings)
  state.py              AgentState (LangGraph state schema)
  tools.py               calculator, search_knowledge_base, create_ticket,
                         request_human_review
  llm.py                 build_chat_model() -- OpenAI or Anthropic via LangChain
  graph.py               the graph itself
  checkpointer.py         pooled Postgres-backed LangGraph checkpointer
  memory/
    postgres_store.py      sessions, transcript, tickets, handoffs
    vector_memory.py        Chroma wrapper
    embeddings.py            OpenAI / local (sentence-transformers) embedding providers
    manager.py                MemoryManager: the one entry point for remember()/recall()
worker/
  celery_app.py            Celery app (Redis broker + backend)
  tasks.py                   run_agent_turn, resume_agent_turn
api/
  main.py                    FastAPI: sessions, messages, handoffs, task polling
  schemas.py
frontend/
  streamlit_app.py            chat UI + pending-handoffs review UI
docker/
  Dockerfile.api / .worker / .frontend, docker-compose.yml
tests/
  conftest.py, fakes.py, test_tools.py, test_memory_manager.py,
  test_graph_end_to_end.py, test_api.py, live_worker_entrypoint.py
```

## Quickstart

You'll need Docker and Docker Compose installed, and an OpenAI or Anthropic
API key (just one is enough -- `LLM_BACKEND` picks which one the agent
actually uses).

```bash
cp .env.example .env
# fill in OPENAI_API_KEY or ANTHROPIC_API_KEY, and set LLM_BACKEND accordingly

cd docker
docker compose up --build
```

This starts six containers: Postgres, Redis, Chroma, the FastAPI backend,
the Celery worker, and the Streamlit frontend. Give it a minute on first
boot -- the worker image bundles a small embedding model, so that build
step takes longer than the others.

- API: `http://localhost:8000` (docs at `/docs`)
- Frontend: `http://localhost:8501`
- Chroma: `http://localhost:8200`

Send a message in the **Chat** tab. If the agent calls
`request_human_review`, the conversation pauses; go to the **Pending
Handoffs** tab, answer the question, and the agent resumes from exactly
where it left off.

## What was actually verified, and how

Unusually for a demo project, every infrastructure piece here was
exercised against the **real** service, not a mock -- Postgres 16, Redis
and a real Chroma server all happened to already be available in the
sandbox this was built in, so there was no reason to fake them:

- **LangGraph interrupt/resume against a real Postgres checkpointer**:
  `tests/test_graph_end_to_end.py::test_human_handoff_pauses_and_resumes`
  pauses a real graph run, confirms the interrupt payload, resumes it with
  `Command(resume=...)`, and confirms the tool call completes with the
  human's answer threaded back into the conversation.
- **Memory round-trip through real Postgres + real Chroma**:
  `test_memory_manager.py` writes and recalls through both stores, and
  confirms session-scoped recall filtering works.
- **A real separate Celery worker process consuming from a real Redis
  broker**: `tests/conftest.py`'s `live_celery_worker` fixture launches
  `tests/live_worker_entrypoint.py` as an actual subprocess (not an
  in-process "eager" shortcut), and `test_api.py` drives the FastAPI layer
  against it end-to-end: `POST /sessions/{id}/messages` → real Redis →
  separate process → real LangGraph run → real Postgres write → back
  through Redis's result backend → `GET /tasks/{id}`. The handoff flow
  (`POST /handoffs/{id}/respond` after a pause) is verified the same way.
- **The step-cap logic** (`test_step_cap_prevents_infinite_tool_loop`)
  proves a model that always wants another tool call gets cut off at
  `MAX_PLANNER_STEPS` instead of looping forever.

The **only** thing not exercised against the real thing is the LLM calls
themselves -- no model API key or network egress to OpenAI/Anthropic is
available in this sandbox, so all of the above uses a scripted fake chat
model (`tests/fakes.py::FakeToolChatModel`, a `GenericFakeChatModel` with a
no-op `bind_tools`) that plays back a fixed sequence of `AIMessage`s. That
model object is a drop-in for the real `ChatOpenAI`/`ChatAnthropic` at the
exact same call site (`llm_with_tools.invoke(messages)`), so this is a gap
in *which model answers*, not in *whether the graph, tools, memory, queue,
and API wiring work*.

Two real environment-specific network restrictions were hit and worked
around, the same way the companion RAG Pipeline project handled
`tiktoken`/NLTK:
- `sentence-transformers` needs to download `all-MiniLM-L6-v2` from
  `huggingface.co` on first use; this sandbox's egress proxy blocks that
  host directly (confirmed live). `Dockerfile.worker` pre-bakes the model
  into the image at build time so a real deployment's runtime doesn't
  depend on that network path at all -- not a fallback algorithm, the
  actual fix.
- Tests therefore use `FakeEmbeddingProvider` (a deterministic
  bag-of-words hash, not meant to capture real semantic similarity) rather
  than `LocalEmbeddingProvider`, purely to avoid that one blocked host in
  this sandbox. Production code (`app/memory/embeddings.py`) is untouched.

## Known limitations / next steps

- **Text-only.** `retrieve_memory` assumes `HumanMessage.content` is a
  plain string; multi-modal messages aren't handled.
- **No streaming.** `planner` uses `.invoke()`, not `.stream()` -- the
  frontend shows a spinner, not token-by-token output.
- **Memory recall is global by default**, which is the point (surfacing
  relevant context from *other* sessions), but there's no decay/ranking
  beyond raw similarity, and no cap on how large `memory_facts` /
  the Chroma collection grow.
- **Schema creation is lazy** (`CREATE TABLE IF NOT EXISTS` on first use),
  matching the companion RAG Pipeline's pgvector store. A real deployment
  would want a migration tool (Alembic) instead.
- **No cost/budget layer.** This project assumes you're fronting it with
  (or don't need) the companion **LLM Gateway with Smart Fallbacks**
  project for per-team budgets, rate limits, and provider failover --
  this agent calls the model directly.
- **Single Redis instance assumed** for both the Celery broker and result
  backend (different logical DBs, same instance); no Redis Sentinel/Cluster
  configuration.
- **`create_ticket` is a stand-in** for a real ticketing-system integration
  (Jira/Linear/etc) -- it just records a row in Postgres so there's
  something concrete to show for "the agent took an action."

# Why funes

This document explains the *why* behind funes — the design choices, and why it exists
alongside (not instead of) the growing field of "agent memory" providers. For the *what*
and the *how*, see the [README](../README.md).

## The problem

An LLM agent has the **goldfish problem**: when a session ends or the context window fills,
everything is gone. It meets your project as a stranger, again and again. The obvious fix is
to give it memory — but *how* you keep and serve that memory is where every design parts
ways.

## The choices, and why

funes makes four deliberate, load-bearing choices. They are facets of one principle —
**defer to the reader**: keep the raw record intact, and let whoever reads it (you, or the
model) do the judging, interpreting, and asking. Each choice is a constraint we keep on
purpose, because it buys a property we value more than the flexibility we give up.

### 1. An append-only event log, not a mutable knowledge base

Every chunk is an immutable, timestamped record of *what was said when*. Nothing is ever
overwritten or "updated". When a fact changes, the old passage stays; the new one is simply
more recent.

**Why:** this is a problem funes chooses not to *have*, rather than one it solves. A mutable
memory must decide at write time what each new piece of information supersedes — and every
wrong call loses information *silently*, by overwriting the right answer with a confident
wrong one. funes makes no write-time decisions at all. Every passage stays, and obsolescence
is resolved at **read time**, by a reader (you, or the model) who can see both the old and the
new passage and judge. A log also keeps what a knowledge base
throws away — the superseded passage is often the answer itself: *what did we try before,
and why did we move off it?*

### 2. No LLM in the ingest path

Indexing is deterministic: parse → chunk → embed. No model summarizes, extracts "facts", or
rewrites anything. What you get back at recall time is the **actual passage**, with exact
provenance (`session_id` + `turn_uuid`), not a distilled paraphrase.

**Why:** putting an LLM in ingest means your memory is only as faithful as that model's
extraction, and the link back to the source turn is severed — you can no longer cite *where*
a "fact" came from or check whether it was distorted. Deterministic ingest keeps funes
**faithful** (you get the words that were actually written), **stable** (the same transcript
always indexes the same way), and **debuggable** (a bad result is traceable to a real line of
a real transcript).

There is also a bet on the future here. Distilling at ingest freezes your memory at the
interpretation quality of *today's* model — whatever it failed to connect or wrongly
summarized is what you are stuck with. Keeping the raw passages instead means the synthesis is
done by whichever model reads them, *later* — and models keep getting better at exactly this:
drawing inferences, and cross-referencing passages that a weaker model would never have linked.
A raw, append-only log compounds with model progress for free; a pre-distilled memory can only
decay relative to it.

### 3. Local-first, model-agnostic, on storage you own

Local embeddings (an English or a multilingual model, chosen per memory) and a local
cross-encoder reranker, used only on a deep pool. The only
state is a derived, rebuildable memory; the transcripts are the source of truth. Any model
can query it — switch models per task; nothing is trained into weights.

By default everything stays on the machine. **Optionally**, the memory — a Lance dataset that
still holds the raw passages — can be synced to the **HF Hub**, where `recall` reads it
over `hf://` — fetching the immutable Lance files a query touches into a local cache pinned to
the dataset's commit, so a warm recall reads from disk with no network. That hub repo is
*yours*: your org, gated by your token. It is plain object storage, not a service — embedding
and reranking still happen locally; nothing on the hub processes, distills, or "learns" from
your data.

**Why:** memory of your work is among the most sensitive data you have, so indexing, embedding,
reranking, and Hub-backed retrieval do not hand it to a third-party model service. But "local"
shouldn't mean "trapped on one laptop": the optional hub tier lets you share a memory across your
own machines or a team *without* changing what the data is — it's the same raw, deterministic index,
just hosted somewhere you own. Model-agnostic ingest means funes outlives whichever model you use
today.

The reader is a separate trust boundary. When a cloud coding agent calls `recall`, the returned
passages enter that agent's context; likewise, the explicitly-invoked [`funes ask`](ask.md) sends its
question and recalled passages to the provider configured for the selected agent. Use local models
or inspect `funes recall` output directly when those passages must not go to a hosted model.

### 4. Recall is pulled, not pushed

funes never volunteers memory. Recall is something the model (or you) *calls* — a query, when
there's a reason to look — and it returns nothing unless asked. There is no per-turn
injection, no memory block sitting permanently in the context window.

**Why:** the reflex elsewhere is to be always-on — prepend recalled snippets to every turn,
keep a resident memory block in the prompt. That spends context on guesses (a blind recall
against whatever the user just typed, relevant or not) and pre-empts the model's own judgment
about what matters right now. funes bets the model is the best judge of *when* its memory is
worth consulting — the same bet, applied to timing, that the other choices apply to
interpretation. Pulled on demand, context stays clean and recall happens for a reason.

## Why integrations live outside this repository

funes owns the shared memory pipeline: the turns format, indexing, storage, recall, and publishing.
An agent integration owns the parts that follow that agent: converting its transcripts, registering
tools, and installing hooks or event handlers. The [integration contract](../CONTRIBUTING.md#the-integration-contract)
connects those parts to funes through its CLI, MCP server, and turns files.

Agent transcript formats and configuration change on their own schedules. Keeping their converters
and setup code outside this repository lets their maintainers test and release fixes independently
of the Rust binary. It also keeps funes's tests focused on the common formats and memory behavior;
each integration keeps tests for its transcript conversion, configuration, and hooks.

The same boundary lets a contributor add support for an agent without waiting for a change to
funes. Authors choose where to host their code, how to release it, and which workflows to support.
Hugging Face maintains its integrations in
[huggingface/funes-integrations](https://github.com/huggingface/funes-integrations); other authors
maintain theirs in their own repositories. The
[community directory](https://github.com/huggingface/funes-integrations/blob/main/COMMUNITY.md)
makes those projects discoverable while leaving releases and support with their publishers.

The boundary also brings code funes did not write onto your machine: an integration's `setup` runs
as you, and adding one grants it your session history and hooks that keep running after it. funes
vouches only for what it published. Anything else runs after a person has confirmed it, and no flag
answers in their place, because consent to run someone else's code on your sessions is not a step
to script away. Signed, verifiable integration artifacts would let funes vouch for more. Until then,
the person at the terminal is the certification. What funes vouches for is in
[add.md](add.md#installing-from-elsewhere).

For the steps to build, test, publish, and list one, see
[Writing an integration](../CONTRIBUTING.md#writing-an-integration).

## Why not just use a memory provider?

Agent-memory providers are now plentiful — frameworks like [hermes-agent](https://github.com/NousResearch/hermes-agent/tree/main/plugins/memory) bundle a
dozen. We surveyed the field. The specific tools and their feature lists churn monthly, but
the *paradigm* is remarkably uniform, and it is the opposite of funes on the choices above:

**They distill conversations with an LLM into a mutable memory, inject it proactively, and
typically run as a managed service.** The consequences are structural, not incidental:

- **No provenance.** Because the original passage is distilled into a "fact", there is no
  link back to the verbatim turn it came from — you can't cite or audit the source.
- **Silent loss on reconcile.** A mutable memory has to decide when new information supersedes
  old — when that call is wrong, it overwrites the right answer instead of keeping both.
- **Always on, never asked.** Recalled snippets are injected into every turn and a memory
  block sits resident in the prompt — the model never chooses when to consult it. The
  relevance call is made by a heuristic, not by the reader.
- **Your data, processed by someone else's model, on someone else's infrastructure.** Even
  the self-hostable ones put an LLM in the loop; the hosted ones also take custody of the
  data.

These are not flaws — they are a different product. An LLM-curated, reconciling knowledge
base is genuinely *better* than funes at **cross-session synthesis** and **reasoning over
entities and relationships**. If you want a system that answers "what does the user prefer?"
with a single synthesized statement and you need neither provenance nor data ownership, use
one.

funes optimizes for the opposite: **verbatim, auditable, local-first recall with exact
provenance, no LLM in the loop, pulled on demand rather than injected, and no dependency on
infrastructure you don't own** (sharing, when you want it, is to a hub repo you control).
It is a different contract with your data —
note that the *retrieval* machinery (hybrid vector + lexical search, fused, optionally reranked) is
common to mature memory systems; funes does not differentiate on search. The difference is
entirely *upstream*: deterministic no-LLM ingest, immutable passages, and provenance.

We evaluate every change to the search with
[`dacorvo/funes-recall-eval`](https://huggingface.co/datasets/dacorvo/funes-recall-eval), on the
labeled questions of [`huggingface/recall-eval`](https://huggingface.co/datasets/huggingface/recall-eval),
and keep only those that improve recall:

- A cross-encoder reranks any pool larger than the hits.
- The search is hybrid: the vector half finds answers full-text search misses.
- The vector search refines the index's shortlist on the stored vectors.
- Each block type gets an equal share of the pool: searched together, tool results take much of
  it, and most answers are prose.

> **Tested and abandoned:** abstention thresholds, MMR diversity, near-duplicate collapse, semantic
> expansion, deeper candidate pools, a per-chunk *kind* facet and leaving thinking blocks out did
> not move recall. Rebuilding the vector index (larger codes, RaBitQ, scalar quantization, more
> partitions, retraining) did no better than refining its shortlist. Shares of the pool fitted to
> one memory's questions scored within noise of equal shares, and each agent writes a different mix
> of block types. Splitting the pool evenly between prose and tool traffic lost most of the gain.

## Why funes exports ATIF instead of exposing its table

A memory holds your sessions across agents (and, once pushed, a redacted copy of them) even after
the original harness logs are gone or on another machine. Without [`funes export`](export.md),
getting whole sessions back out would mean reading `chunks.lance` directly. `chunks.lance` is an
internal retrieval layout (overlapping text splits, rendered tool labels, nullable migrated columns)
that needs to change as search and indexing evolve, so funes keeps it private rather than freezing
it as a public schema.

Exporting [ATIF](https://harborframework.com) (Harbor's Agent Trajectory Interchange Format) instead
of funes's own ingest format avoids a funes-only schema on the way out: ATIF already models
multi-turn prompts, reasoning, tool calls, and observations, ships a standalone validator, and plugs
into existing viewers and OpenTelemetry bridges.

## Where this leaves funes

funes is the **verbatim recall layer**: the man who forgets nothing, with discrimination. It
is not a competitor to synthesis-and-graph memory — it is the auditable substrate such a
system could sit on top of. The two compose: funes hands back the exact passages with
provenance; a synthesis layer (your agent, or a provider) interprets them at read time.

Keep it local-first, keep it deterministic, keep the transcripts as the source of truth —
and when you share it, share it on storage you own.

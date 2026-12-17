# Building the memory

`funes index` builds or updates your local memory from what the integrations convert and from the
turns files you point it at. [`funes add`](add.md) runs it for you on every turn; run it by hand to
catch a spool up, to finish the embeddings a budgeted run left, or to fold in a turns file or a
directory of them. To index an agent's history from a machine that never ran the automation, convert
it first — [add.md](add.md#converting-by-hand) says how. A Hugging Face agent-traces dataset converts
the same way, with [`hf-traces`](https://github.com/huggingface/funes-integrations#hugging-face-agent-traces-datasets).
After an integration starts recording more of each session, [`funes reindex`](#reindexing) rebuilds
the sessions stored before.

```bash
funes index      # a budgeted pass over every spool, into one memory
```

## What it indexes

With **no argument**, in a terminal, `funes index` sweeps every spool under `~/.funes/spool/` — each
integration converts its agent's sessions into its own, `~/.funes/spool/<id>`, which is what funes
reads — into one memory, then offers to finish any work left. Scope it to one integration's
spool with `--harness <id>`:

```bash
funes index --harness codex        # only Codex's sessions
```

Point it at a **path** to index one place in full — a `.funes.jsonl` turns file, or a directory of
them:

```bash
funes index ./turns                        # a directory of turns files
funes index thread.funes.jsonl             # turns from a source funes has no parser for
```

An **automated (non-terminal) run must name a target** — a path or `--harness <id>`; funes refuses
to sweep every spool unattended (a Claude session-end shouldn't pull in Codex or pi sessions).

funes reads no agent's own transcripts: each integration converts its sessions into its spool, and a
path holding transcripts that are not turns files is refused with a pointer at the format
([funes-jsonl.md](funes-jsonl.md)) and at `funes add <agent>`. A session no integration has
converted is not indexed — install it, and its history is converted at install.
To rebuild the sessions already stored from what your integrations hold now, [reindex](#reindexing).

Inline `data:` URI payloads are elided to `data:image/png;base64,[elided]` before a block is
scanned or stored: a pasted screenshot is megabytes of base64 with nothing recallable in it.

### funes JSONL (turns files)

A source funes has no parser for — another coding agent, an issue tracker, a chat export — reaches
it as `.funes.jsonl`: funes's own turn model, one JSON object per line, written by a *producer*
outside funes. [The format](funes-jsonl.md) is the contract — field table, identity rule,
validation. What `funes index` does with one:

- **One file is one unit**, always re-read (chunk-id dedup makes that a no-op) and never recorded in
  `state.json`. One invalid line rejects the whole file and fails the run; nothing from it is written.
  **A directory** is one unit per file: a rejected file writes nothing, is reported with its first bad
  line, the run goes on, and the summary counts it under `rejected` with a non-zero exit. A directory
  holding any other `.jsonl` is refused as ambiguous.
- **The facets come from the data.** `harness` is each turn's own, so `--harness` is refused.
  `workdir` and `repo` derive from the turn's `cwd`, resolved on the indexing machine — the one
  derivation every native parser goes through too; a turn without `cwd` has neither facet.
- **`funes index --check <file-or-dir>`** runs the same read and validation, computes the chunk ids,
  and reports turns, chunks, rejected files and the ids a file produces twice (a turn re-emitted under
  its `turn_uuid` would be deduped away, never indexed) — writing nothing. Run it before you publish a
  producer.

## Incremental by construction

A chunk's id derives from `(session, turn, block, split)`, so a completed turn produces **exactly the
same chunks** no matter when it's indexed — and re-running embeds nothing already embedded. That is
what makes it cheap to re-run as you work, and what lets the per-turn hook do the same job as one
sweep at the end.

## Reindexing

A turn already stored keeps the rows it was stored with. So when an integration release starts
recording more of each session (the model that answered, say), the sessions stored before it stay
as they were. To rebuild them from what your integrations hold now, bring the integrations to their
newest release, then reindex:

```bash
funes update
funes reindex
```

funes asks each installed integration for every session it holds, and rebuilds your local memory
from them:

- A session an integration gives back is rebuilt from what it gives back. A turn its agent no
  longer holds is dropped, and the summary counts it.
- A session no integration gives back (its transcript is gone, or you indexed it from a path) is
  copied as stored. So are the sessions of an integration that fails to give them back: the run
  goes on with the others and exits non-zero.
- Text embedded before keeps its vector: only new text is embedded.

The next push, which your agents' hooks run too, sends again every session the reindex changed
([push.md](push.md#funes-push)): that can be most of the memory.

The rebuilt sessions come from your agents' transcripts, so a secret that
[`funes scrub`](push.md#what-funes-scrub-changes) took out of your local memory comes back into it.
The push gate still keeps it off the memory you push to, and `funes scrub` takes it out again.

A reindex can't be undone: once the new memory is in place, the one it replaced is deleted. A
reindex holds the memory lock until it is done, so your agents' hooks catch up on a later turn.

## Progress and resuming

Without a path, `funes index` works through the backlog in bounded steps. Indexed content can be
recalled while embeddings are still pending. Later turns or another `funes index` continue the work;
`funes status` shows what remains.

In a terminal, funes may offer to finish the remaining work. You can decline and keep the progress
already made. Explicit imports have no time limit.

## Compaction

A run that writes rows or vectors ends by compacting the memory, and prints `compacting the memory…`
when it does. It merges the small fragments no index covers yet, adds their rows to the search
indexes, and deletes the versions older than ten minutes. Recall time grows with the number of
fragments, so past 256 small indexed fragments a run rewrites them all. A run that writes nothing
still compacts a memory left fragmented, or one whose text index misses rows.
[storage.md](storage.md#maintenance) has the details.

`funes compact` runs the same steps on demand, on any memory:

```bash
funes compact                  # your local memory
funes compact ./other-memory   # a local memory at a path
funes compact <org>/<repo>     # a remote memory (or a full hf://… URI)
```

On a remote memory it needs write access, and deletes every old version. A push also compacts its
remote on its own, once 500 rows sit unindexed there. To compact a large remote, download it first
with `hf download <org>/<repo> --repo-type dataset`: as long as nothing is pushed in between, the
compaction then reads its files from that cache instead of fetching them one at a time.

After an upgrade, a compaction may rebuild the text search index to align it with the current
stop words list. The rebuild embeds nothing.

## Sessions not in English

funes embeds with `BAAI/bge-small-en-v1.5`, an English model. For sessions in another language,
answer multilingual when the first `funes add` asks, or create the local memory with
`funes index --multilingual` before anything is indexed: it embeds with
`intfloat/multilingual-e5-small`, and its keyword search splits Chinese and Japanese text into
words. A memory keeps the model it was created with. Indexing also counts the languages your
sessions are written in, and `funes status` lists them.

The first `funes add` defaults to multilingual when your locale is not English (`LC_ALL`,
`LC_MESSAGES`, then `LANG`, or on Windows your display language when none is set), and takes that
default without asking off a terminal.

## Flags

| Flag | Meaning |
| --- | --- |
| `--harness <id>` | Index one integration's spool, `~/.funes/spool/<id>`. Refused with a PATH, whose turns name their own harness. |
| `--check` | Validate PATH without indexing it: turns, chunks, rejected files, duplicate ids; writes nothing, exits non-zero if a unit was rejected. |
| `--limit <N>` | Index only the most recent N sessions per source. Omit to index all. |
| `--no-thinking` | Exclude thinking blocks. |
| `--yes` | Don't ask: a budgeted (no-path) run finishes all remaining work; an explicit path skips the first-index size confirmation. |
| `--multilingual` | Create the local memory with `intfloat/multilingual-e5-small`, for sessions not in English. Refused when the local memory exists with the English model. |

## See also

- [recall.md](recall.md) — querying the memory you just built.
- [storage.md](storage.md) — how a memory grows on disk.

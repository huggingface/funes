# Publishing and sharing

Your local memory is a [Lance](https://lancedb.github.io/lance/) dataset, and it shares the way a
dataset does: publish it to a Hugging Face **dataset repo you own** and any machine, teammate — or
anyone, if you make it public — recalls from it with one flag. The Hub is a tier you opt into; you
never need it to use funes locally.

```bash
funes push <user|org>/funes-memory                   # publish your local memory's new chunks there
funes recall "..." --memory <user|org>/funes-memory   # read it back from anywhere (see recall.md)
```

## `funes push`

`funes push <memory>` uploads the embedded chunks your local memory has that the remote doesn't.
Chunks awaiting embedding stay local; after indexing fills their vectors, the next push includes
them. The memory is an `<org>/<repo>` shorthand or a full `hf://…` URI.

A push also sends again each session that [`funes reindex`](index.md#reindexing) changed. The
remote's copy of the session is replaced whole, so what the reindex dropped goes from the remote
too. The report counts the chunks the push adds, updates and removes:

```console
$ funes push <user|org>/funes-memory
hf://datasets/<user|org>/funes-memory: pushed 3 chunks, 412 updated, 9 removed (commit 1f0c2ab)
```

Push each session from one memory only: funes does not reconcile two memories that push the same
session.

While the [secret gate](#keeping-secrets-out-the-gate-and-funes-scrub) holds back chunks of a
session the reindex changed, none of that session is sent: the remote keeps the version it holds.

A local memory you build anew counts as changed throughout: its first push replaces the remote's
copy of every session it holds.

On its **first publish**, push also writes the repo's dataset card — what a funes memory is, how to
recall from it, live stats — tagged [`funes`](https://huggingface.co/datasets?other=funes) so every
shared memory is recognizable and discoverable on the Hub. Later pushes keep the stats fresh. A card
you wrote yourself is never touched.

| Flag | Meaning |
| --- | --- |
| `-y`, `--yes` | Skip the wrong-memory confirmation (below). |
| `--compact` | Compact the remote after pushing, even if the unindexed backlog is below the threshold that triggers it. With nothing new to push, compact only. `--force-reindex` is the old name. |

Once 500 pushed rows sit unindexed on the remote, a push also compacts it: it merges the small
fragments, adds those rows to the search indexes, and deletes the old versions.
`funes compact <memory>` does the same without pushing ([index.md](index.md#compaction)).

**The wrong-memory guard.** A push to a memory that holds none of the chunks it would publish asks
before uploading, and says which case it found: sessions named with `--sessions` that the memory
lacks, an empty memory (a first publish), chunks from other hosts only (a new host of yours), or
nothing in common with a memory that held chunks from this host before (what the wrong memory looks like).
Off a terminal it refuses rather than guess; `--yes` overrides. ([`funes add`](add.md) clears this
for you by doing the first push interactively — once that machine has an index of its own to push.)

If your token can't write the target, push says so — recall can still read a memory you can't publish
to.

A memory holds one embedding model's vectors, so a push into a memory embedded with another model than
the local one is refused. A first publish with no chunks to upload still creates the memory with the
local one's model, so every host that binds it next embeds with the same.

One publish per memory at a time on a machine: a push that starts while another is still running
says so and stops, and the next one picks up what it left. The hooks [`funes add`](add.md) installs
run this at session boundaries automatically.

## Keeping secrets out: the gate and `funes scrub`

Indexing stores sessions as written, credentials included: the local memory is not a publication
boundary, so indexing doesn't scan it.

Push is the hard boundary. A separate, **always-on, fail-closed gate** requires TruffleHog and scans
the rows about to leave the machine. It reconstructs complete content blocks before scanning, so a
secret split across chunks cannot evade detection. A block that contains a secret is redacted the
way [`funes scrub`](#what-funes-scrub-changes) does it, and its redacted chunks are published in
place of the stored ones, which the local memory keeps as they are. A block that can't be redacted
in place is held back whole: a secret found in an encoded region, a redaction that still scans dirty,
or one that re-chunks into a different number of chunks than the block has. Unrelated clean rows
still publish with a warning. Only when that leaves *nothing* to publish does push exit non-zero
(code `2`):

```console
$ funes push <user|org>/funes-memory
scanning 512 chunk(s) for secrets…
hf://datasets/<user|org>/funes-memory: nothing published — held back 3 row(s) with secrets (AWS×2, PrivateKey×1); run `funes scrub`, then push again
$ echo $?
2
```

A hold-back is easy to miss when the hooks push in the background, so `funes status` scans this
host's pending rows for the bound memory the same way and reports what a push would hold back, until a
scrub lets them publish.

`funes push` and `funes scrub` refuse to run unscanned when TruffleHog is unavailable. See the
[upstream installation documentation](https://github.com/trufflesecurity/trufflehog#installation).
funes looks for it on `PATH`, or at the path set by `FUNES_TRUFFLEHOG`; see
[configuration.md](configuration.md#environment-reference).

### What `funes scrub` changes

`funes scrub` repairs the **local derived memory** in place, including sessions whose source
transcripts no longer exist. It takes the local writer lock, reconstructs and scans every stored
block, then makes one replacement commit:

- A secret whose value can be located safely is replaced with a `[REDACTED:<detector>]` marker. The
  block is re-chunked and its replacement chunks are re-embedded.
- If a finding cannot be reconstructed safely—for example, an encoded value with no reliable byte
  match—the entire block is dropped instead of risking a partial redaction.
- A redaction is kept only if the redacted block scans clean. Excising one match can expose another
  (removing one from a long base64 run re-aligns the window the next is found in), and such a block
  is dropped rather than stored.
- Clean rows retain their existing embeddings. The vector and full-text indexes are rebuilt after
  the replacement.

Scrub then deletes every older version of the memory from disk, so the pre-scrub rows can't be read
back from the dataset's files. It does this even when it finds nothing to redact, so rerunning scrub
also removes the old versions an earlier scrub left.

The source transcripts are never modified. Scrub reports how many secrets and blocks it redacted and
how many rows it had to drop. A completed scrub leaves a memory that scans clean, so the next
`funes push <memory>` has nothing left to hold back; the repaired local rows pass through the
independent egress gate.

Scrub does **not** alter an already-published remote. If a live credential reached the Hub, revoke or
rotate it first, then remediate the dataset separately; funes can prevent another upload but does not
automate remote deletion.

## Publishing a selection: `--sessions`

A push ships every embedded local chunk the remote doesn't have, or has an older version of. To
publish a *selection* instead, name the sessions:

```bash
funes push <memory> --sessions <session> --sessions <session>
```

Those sessions' embedded chunks are exactly what ships. The list **is** the decision — funes keeps
no record of what you meant to publish, so a selection is made where it takes effect, and an
unrecognized session id fails the push rather than quietly publishing the rest. `funes sessions`
lists the ids, and naming a session publishes every embedded chunk it holds.

A push never takes a session back once it is up, so a selection is a pre-publication gate and not
a remote undo. It deletes chunks only of a session it sends again, as [above](#funes-push).

This is the surface an agent-driven curation writes into: an agent selects the qualifying sessions
against your criteria and reports them, and the person publishing passes that list.

## Inspecting a memory: `status`

`funes status` shows your local memory, then the memory this host is bound to (by
[`funes bind`](add.md#binding-a-memory)), and an update check. A host set up by a funes from
before the binding is told what its agents were bound to, and what binds it.

`funes status` tells you whether recall is reading your own memory yet, and whether a newer funes
release is out. Its local-index sections distinguish chunks awaiting embedding from source
sessions not yet indexed. Run `funes index` to continue either. Each memory also lists the
languages its sessions are written in, with each one's share, and how many chunks the counts cover
when they miss some.

For the bound memory, one `local push` line says either that this host is up to date or how many
local sessions are pending. This comes from a per-remote receipt kept on this host, so sessions
contributed by other hosts do not distort the result and status never scans the remote to compute
it. Run `funes push <memory>` once to initialize the receipt for an existing memory.

## See also

- [recall.md](recall.md) — reading a shared memory with `--memory`.
- [hub-caching.md](hub-caching.md) — how recall over a remote caches to local disk.

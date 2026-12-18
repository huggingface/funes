# Contributing to funes

Contributions are welcome — bug reports, fixes, documentation, and features. Bug reports and
docs improvements can go straight to an issue or PR. For features in funes itself, please read
[Before you build a feature](#before-you-build-a-feature) first.

**Adding an agent integration?** Start with [Writing an integration](#writing-an-integration).
You build and publish it in your own repository, and can list it in
[funes-integrations/COMMUNITY.md](https://github.com/huggingface/funes-integrations/blob/main/COMMUNITY.md).
You can develop and release it without an issue or code PR here. Fixes to the integrations Hugging
Face maintains go to [huggingface/funes-integrations](https://github.com/huggingface/funes-integrations).

## Use case

We only review pull requests from people who use funes and need the change. Start the description
with a `## Use case` section that says:

- how you use funes (which agents, a local memory or one on the Hub, alone or with a team),
- what fails or what is missing for you,
- a link to your memory, integration or project, if it is public.

We close pull requests without this section. We may also close one whose use case does not show
a real use of funes.

## Before you build a feature

Open an issue describing the **problem** before investing time in an implementation. funes is
built on a small set of deliberate, load-bearing constraints — verbatim traces, no LLM in
the ingest path, local-first, recall pulled rather than injected — documented in
[docs/RATIONALE.md](docs/RATIONALE.md). A feature that fights one of these (LLM summarization
at ingest, mutable "facts", proactive memory injection) is a different product, not a missing
feature, and will be declined; an issue costs you an hour less than a PR does.

Two more places to look before proposing:

- [AGENTS.md](AGENTS.md) holds the conventions and the hardened decisions, and names the four
  surfaces that describe a verb — CLI help, MCP tool descriptions, docs, and the output shape. A
  change to one of them is a change to all four.
- [Why integrations live outside this repository](docs/RATIONALE.md#why-integrations-live-outside-this-repository)
  explains the boundary between funes's shared interfaces and each agent's integration.

## Development setup

You need:

- **Rust** (the release [rust-toolchain.toml](rust-toolchain.toml) pins, which rustup installs on
  the first `cargo` call)
- **[trufflehog](https://github.com/trufflesecurity/trufflehog)** — the pre-publish secret
  gate shells out to it (CI pins v3.95.5). Needed on `PATH` (or via `FUNES_TRUFFLEHOG`) to run
  the secret-scan tests and `funes push`.
- **`expect`** — the `funes add` tests run the binary at a pty to answer the prompts it only asks
  at a terminal. macOS ships it; `sudo apt-get install -y expect` elsewhere. Windows has neither,
  and those tests are compiled out there:
  [docs/installation.md](docs/installation.md#building-from-source) has what a Windows build needs
  instead.

## Building and testing

```bash
cargo build --release          # binary at target/release/funes
cargo test --lib               # unit tests — hermetic, no network
cargo test                     # full suite; first run downloads the embedder/reranker weights
```

The tests that talk to the Hugging Face Hub (`remote_recall`, `push_round_trip`, …) skip
themselves unless `HF_FUNES_TEST_TOKEN` is set — on a fork they simply don't run, and that's
fine; CI runs them with the repository secret. The ones that write each create a private dataset
repo of their own under `optimum-internal-testing` and delete it after: the Hub's commit lock is
repo-wide, so two test runs sharing a repo would refuse each other's commits.

## Style

- **Format** with `cargo fmt` (stable rustfmt; [rustfmt.toml](rustfmt.toml) carries the one
  setting that differs from defaults).

- **Lint** both backend variants — warnings are errors in CI:

  ```bash
  cargo clippy --all-targets -- -D warnings
  cargo clippy --all-targets --no-default-features --features onnx -- -D warnings
  ```

- Doc-comment the public surface; comments carry the non-obvious *why*, not a restatement of
  the code.

- **One directory per layer**, each with one job — `src/` holds `main.rs` (dispatch only), `lib.rs`
  and the layer roots, nothing else:

  | Layer | Job |
  |---|---|
  | `traces/` | where turns come from: turns files, the spools integrations write them into, and the `Turn`/`Block` model they produce |
  | `chunk.rs`, `scan.rs`, `home.rs` | what the layers share: chunk text and ids, secret findings, where funes's home keeps each thing |
  | `inference/` | embedding and reranking behind traits (backend chosen at build time) |
  | `hub.rs` | **transport**: the Hub's client, credentials, and dataset-repo identity and lifecycle. Knows nothing about memories — `memory`, `traces` and `commands` all call it |
  | `memory/` | the memory itself: Lance and object-store **mechanics** (`dataset`, `fetch_store`, `capture_store`), its remote side (`remote`), under a **domain** (`memory.rs`) that says what a memory is and what state it's in |
  | `commands/` | what funes does when you run it: orchestration and decisions |
  | `ui/` | how a result reaches the terminal |
  | `agents/` | registering funes with a coding agent (MCP + automation hooks) |

  Where does a new function go? Names an HF concept → transport. Names Lance → mechanics.
  Answers *what is this memory, what state is it in* → domain. Decides *what to do about it* →
  command.

  `tests/layering.rs` checks the placement rules a build does not.

  Commands **ask** the domain for state — `Memory::state()` returns a `MemoryState`, and the
  message for a state a command can only stop on comes from the memory itself
  (`memory.missing_error()`). Don't read state out of an error shape: four different answers to
  "does this memory exist" grew that way, and collapsing them was the point of the layering.

- Commit messages follow [Conventional Commits](https://www.conventionalcommits.org/)
  (`feat:`, `fix:`, `docs:`, `refactor:`, `test:`, `chore:`): short imperative subject, the
  "why" in the body when it isn't obvious.

## Writing an integration

Keep your integration's source, tests, releases, installation instructions, and support in a
repository you maintain. The integrations in
[huggingface/funes-integrations](https://github.com/huggingface/funes-integrations) are worked
examples maintained by Hugging Face; community integrations are published by their authors.

### Build and test

Choose the funes interfaces your integration needs. A client can use the CLI or
[MCP](docs/add.md#other-mcp-clients) to recall memory, and a converter can write
[turns files](docs/funes-jsonl.md) for `funes index`. A native plugin or a converter alone can be
shared and listed too.

For installation through `funes add`, make a bundle with a `manifest.json` and an executable
`setup` implementing `setup add [MEMORY]` and `setup remove`. Follow the
[integration contract](#the-integration-contract) for the manifest, environment, and spool. The [pi bundle](https://github.com/huggingface/funes-integrations/tree/main/pi)
shows how setup, a converter, automation, and tests fit together.

If your integration indexes sessions, convert the agent's existing history at setup and use its
hooks or events to keep the spool current, then run `funes index --harness <id>`. Keep a real
transcript and its expected turns as a converter test, with stable session and turn ids across
re-runs and releases. Test setup and removal against a fake agent and temporary configuration,
as the maintained bundles do. Validate the converter's output, then try the full install in a
test account or isolated agent configuration:

```bash
funes index --check /path/to/converted-turns
funes add <id> --from /absolute/path/to/bundle
funes remove <id>
```

funes asks for confirmation before running your bundle's setup.

### The integration contract

`funes add <id>` installs the bundle at `~/.funes/agents/<id>/` and executes it. The bundle:

| File | Role |
| --- | --- |
| `manifest.json` | What the integration declares — the fields below. |
| `setup` | An executable, which funes runs on Linux and macOS. `setup add [MEMORY]` wires funes into the agent, bound to `MEMORY` when given (an `<org>/<repo>` shorthand or an `hf://…` URI; absent is the local memory); `setup remove` undoes it. `setup sessions DIR` gives the agent's sessions back, as below. A non-zero exit fails the command. |
| `setup.ps1` | The same for Windows: funes runs it with Windows PowerShell 5.1, and hands it its paths spelled with `/`. An integration without one does not install on Windows. |

| Field | |
| --- | --- |
| `contract_version` | The version of the contract this section describes. funes refuses a mismatch before running anything, pointing at `funes update`. |
| `id` | The directory name, lowercase `[a-z0-9_-]`; it names the installation and its spool. |
| `label` | The agent's name as a human writes it. |
| `repo` | Where it is published from, `<publisher>/<name>`. The publisher and the `id` are what the package is: funes will not put one publisher's files where another's are installed — `funes remove <id>` first says you mean to replace it. |
| `version` | Its own release, `MAJOR.MINOR.PATCH`, moving independently of the contract. Optional. |

`setup` runs with three variables: `FUNES_BIN`, the funes command to record or invoke (the user's
pin, else `funes`); `FUNES_HOME`, the home whose memory and spool this install serves; and
`FUNES_AGENT_ID`, its own id, which names its spool. Everything else the bundle needs — converter,
hook scripts, plugin files — sits beside `setup`, and so does any state it keeps: a refresh rewrites
the files that changed and removes those the new release dropped, while `funes remove` deletes the
directory whole.

Each integration converts a session into `~/.funes/spool/<id>/<session id>.funes.jsonl` — at
install for the history, then on every turn for the session in progress and any other changed since
the last turn — and funes indexes what it finds there. The id names the spool; the `harness` each
turn carries is the integration's own to choose (the maintained ones use their id, by convention),
and `recall --harness` filters on what the turns carry, whatever is installed. The directory is
funes's: a bundle only ever writes into it, funes deletes each file after storing its content, and
a file funes cannot read stays, so converter failures remain visible.

What a producer owes the spool: write, never read back — funes may have drained what you wrote,
and what it holds `funes sessions` says, each row closing on the last indexed turn's timestamp, so
a seed can skip a session whose source has not grown since; one file per session, named from the
session id, so a re-emit overwrites its own file; write a temporary name in the same directory and
rename it into place, with the temporary name off `.jsonl` (see [funes-jsonl.md](docs/funes-jsonl.md)).
The hook then runs `funes index --harness <id>`, one budgeted step over the spool. It exits 75
(`EX_TEMPFAIL`) when another funes holds the memory: the next turn's run catches up, so that exit
is no failure.

`setup sessions DIR` writes every session the agent holds into `DIR`: one turns file per session,
named and converted as for the spool, and nothing elsewhere.
[`funes reindex`](docs/index.md#reindexing) runs it while it holds the memory, so the setup must not
run a funes command that writes. A non-zero exit leaves the agent's sessions as stored. An
integration that converts nothing writes nothing and exits zero.

The maintained ones register `$FUNES_BIN mcp [MEMORY]` as the agent's MCP server, convert the
agent's history into the spool at install, and install automation that converts each finished
session and runs `funes index --harness <id>`, plus a session-boundary `funes push` when a memory
is bound. None of that is required of an integration — one may register the read tools alone — and
funes does not ask which kind it is running: the bootstrap around `setup` is the same for every
integration, and each step is a no-op when there is nothing for it. A first add asks before
indexing, the seed indexes what the spool holds, and the first push follows the usual
[publishing rules](docs/push.md). An integration that converts nothing gets a note at each step and
nothing else.

### Publish and list

Publish your source and installation instructions in your repository. Users can clone it and
install from the bundle directory with `--from`. For a downloadable bundle, publish an
`hf://buckets/<owner>/<bucket>/<path>/<id>.tar.gz` archive with `manifest.json` and `setup` at its
root and a `SHA256SUMS` beside it; users pass that archive URL to `--from`. Keep release and
compatibility notes with your integration.

To make it discoverable, open a **documentation-only PR in huggingface/funes-integrations**
adding one row to
[COMMUNITY.md](https://github.com/huggingface/funes-integrations/blob/main/COMMUNITY.md#listing-yours).
Include its name, publisher, target harness or client, what it does, the funes interfaces it uses,
and links to your source, installation instructions, compatibility notes, and support.
The listing points users to your project; its review checks attribution and links, and does not
install or execute your code. A listing adds no catalog entry or `funes add <id>` alias: your
instructions remain the way users install it.

## Pull requests

1. Branch from `main`; keep the PR focused on one concern.
2. Add or update tests for any behavior you change.
3. Run fmt, both clippy variants, and the test suite before pushing.
4. Start the description with a `## Use case` section (see [Use case](#use-case)), then say what
   changed and why, and link the issue it resolves.

Found a security issue? Please **don't** open a public issue — follow
[SECURITY.md](SECURITY.md).

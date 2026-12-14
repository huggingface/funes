# Exporting trajectories

`funes export <dir>` writes a memory's sessions as [ATIF](https://harborframework.com) v1.7
trajectory files (`<session_id>.json`), the Agent Trajectory Interchange Format defined by Harbor
(the evaluation framework behind Terminal-Bench) and read by trajectory viewers, validators,
OpenTelemetry bridges (`atif2otel`), observability platforms (such as Arize Phoenix and Braintrust),
security scanners (`atif-scan`), and post-training pipelines.

| I want to | Run |
| --- | --- |
| export a published (redacted) memory | `funes export ./trajectories --memory <user\|org>/funes-memory` |
| export one harness's sessions | `funes export ./trajectories --memory <user\|org>/funes-memory --harness pi` |
| export one repo or date window | `funes export ./trajectories --repo owner/name --since 2026-12-01` |
| export specific sessions | `funes export ./trajectories --sessions <id> --sessions <id>` |
| export the local memory (unredacted) | `funes export ./trajectories` |

## Redaction and `--memory`

Indexing stores sessions locally as written, credentials included. Without `--memory`, `export`
reads your local memory and writes **unredacted** trajectories, like reading the agent's raw
session logs on disk. [`funes bind`](add.md) does not change this default.

[`funes push`](push.md) runs a fail-closed TruffleHog gate before anything reaches the Hub. To
export redacted trajectories, name the published memory explicitly with
`--memory <user|org>/funes-memory` so `export` reads the pushed dataset as it stands.

Unlike `recall`, `export` never falls back to your local memory when a remote is unreachable. If the
remote cannot be reached, the command fails rather than write unredacted local sessions in its
place.

## Selecting sessions and output files

`export` writes one JSON file per exported session into `<dir>`. Characters that Windows forbids in
file names (along with `%`, such as `/` in GitHub session ids) are percent-encoded so distinct
session ids never write the same file.

Sessions whose turns carry non-agent roles (such as an issue tracker's `member` or `contributor`) or
leave zero ATIF steps are skipped. `export` prints a summary line counting sessions written,
sessions skipped with their reason, and tool results that had no matching call. Run
`funes export --help` for the full flag list.

You can validate any exported file with Harbor's CLI validator:

```bash
python -m harbor.utils.trajectory_validator ./trajectories/<session_id>.json
```

## Token counts

An agent step's `metrics` adds up the [token counts](funes-jsonl.md#the-turn) of the model calls
behind it. `prompt_tokens` counts their prompts, `cached_tokens` the cache reads,
`completion_tokens` the output, and `extra.cache_write_tokens` the cache writes. `final_metrics`
totals each count over the steps that carry it, and its `total_steps` counts every step. A step
whose turns carry no counts has no `metrics`, and a session with none has no `final_metrics`.

## What a trajectory can lack

An exported file is rebuilt from what the memory stores, not from the agent's raw log:

- **Stored text changes:** text comes back as the memory holds it, with inline base64 `data:`
  payloads elided to `[elided]`, leading and trailing whitespace trimmed, and secrets replaced by
  `[REDACTED:<detector>]` markers in a pushed (or scrubbed) memory.
- **Held-back blocks:** blocks that the [`funes push`](push.md) secret gate held back are absent
  from a pushed memory. Blocks that `funes scrub` dropped are absent from a scrubbed one. A turn
  left with no blocks loses its token counts too.
- **Excluded thinking:** `reasoning_content` is absent when the memory was indexed with
  `--no-thinking`.
- **Turns indexed before these columns existed:** older rows lack `cwd`, `model_name`, `is_error`,
  token counts, and real tool call ids (their tool results pair with calls in order within the
  step, under synthetic ids). Re-indexing into the same memory skips chunks it already holds, so
  older sessions gain these fields only in a memory rebuilt from the agents' original session logs.
- **Fields funes never stored:** costs (`cost_usd`, `total_cost_usd`), tool JSON schemas
  (`tool_definitions`), and the harness version (`agent.version` is `"unknown"`).

## See also

- [push.md](push.md) for publishing and secret redaction.
- [sessions.md](sessions.md) for finding session ids to pass to `--sessions`.

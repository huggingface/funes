//! Reconstruct turns from stored chunks and map a session to an ATIF v1.7 trajectory.

use crate::chunk::{self, Chunk};
use serde::Serialize;
use serde_json::{Map, Value};
use std::collections::BTreeMap;

/// The ATIF schema version Harbor and Repo2RLEnv's converters target.
pub const SCHEMA_VERSION: &str = "ATIF-v1.7";

/// One reconstructed block of a turn, with its stored `block_idx` and unrendered text.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Block {
    pub block_idx: i64,
    pub block_type: String,
    pub text: String,
    pub tool_name: Option<String>,
    pub tool_use_id: Option<String>,
    pub is_error: Option<bool>,
}

/// One reconstructed turn of a session.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Turn {
    pub seq: i64,
    pub turn_uuid: String,
    pub ts: String,
    pub role: String,
    pub model: Option<String>,
    pub cwd: Option<String>,
    pub input_tokens: Option<i64>,
    pub output_tokens: Option<i64>,
    pub cache_read_tokens: Option<i64>,
    pub cache_write_tokens: Option<i64>,
    pub blocks: Vec<Block>,
}

/// Why a session is not exported as an ATIF trajectory.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum SkipReason {
    /// A turn carries a non-agent role (such as an issue tracker's `member` or `contributor`).
    UnsupportedRole,
    /// Only tool results survived, leaving zero ATIF steps (`steps` requires at least one).
    NoSteps,
}

impl SkipReason {
    pub fn label(self) -> &'static str {
        match self {
            SkipReason::UnsupportedRole => "unsupported role",
            SkipReason::NoSteps => "no steps",
        }
    }
}

/// Result of converting one session's turns to ATIF.
// A transient return value, never stored in bulk, so the size gap is fine.
#[allow(clippy::large_enum_variant)]
#[derive(Debug, PartialEq)]
pub enum Outcome {
    Exported(Trajectory),
    Skipped(SkipReason),
}

#[derive(Debug, PartialEq, Serialize)]
pub struct Trajectory {
    pub schema_version: &'static str,
    pub session_id: String,
    pub agent: Agent,
    pub steps: Vec<Step>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub final_metrics: Option<FinalMetrics>,
    pub extra: TrajectoryExtra,
}

#[derive(Debug, PartialEq, Serialize)]
pub struct Agent {
    pub name: String,
    pub version: &'static str,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub model_name: Option<String>,
}

#[derive(Debug, PartialEq, Serialize)]
pub struct TrajectoryExtra {
    pub source_ref: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub cwd: Option<String>,
    pub adapter: &'static str,
    pub orphan_results: usize,
}

#[derive(Debug, PartialEq, Serialize)]
pub struct Step {
    pub step_id: usize,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub timestamp: Option<String>,
    pub source: &'static str,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub model_name: Option<String>,
    pub message: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub reasoning_content: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub tool_calls: Option<Vec<ToolCall>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub observation: Option<Observation>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub metrics: Option<Metrics>,
}

#[derive(Debug, Default, PartialEq, Serialize)]
pub struct Metrics {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub prompt_tokens: Option<i64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub completion_tokens: Option<i64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub cached_tokens: Option<i64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub extra: Option<MetricsExtra>,
}

#[derive(Debug, PartialEq, Serialize)]
pub struct MetricsExtra {
    pub cache_write_tokens: i64,
}

#[derive(Debug, PartialEq, Serialize)]
pub struct FinalMetrics {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub total_prompt_tokens: Option<i64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub total_completion_tokens: Option<i64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub total_cached_tokens: Option<i64>,
    pub total_steps: usize,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub extra: Option<FinalMetricsExtra>,
}

#[derive(Debug, PartialEq, Serialize)]
pub struct FinalMetricsExtra {
    pub total_cache_write_tokens: i64,
}

#[derive(Debug, PartialEq, Serialize)]
pub struct ToolCall {
    pub tool_call_id: String,
    pub function_name: String,
    pub arguments: Map<String, Value>,
}

#[derive(Debug, PartialEq, Serialize)]
pub struct Observation {
    pub results: Vec<ObservationResult>,
}

#[derive(Debug, PartialEq, Serialize)]
pub struct ObservationResult {
    pub source_call_id: String,
    pub content: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub extra: Option<ResultExtra>,
}

#[derive(Debug, PartialEq, Serialize)]
pub struct ResultExtra {
    pub is_error: bool,
}

/// Reassemble one session's `chunks` into ordered [`Turn`]s and return `(harness, turns)`.
pub fn turns_from_chunks(chunks: &[Chunk]) -> (String, Vec<Turn>) {
    let harness = chunks
        .iter()
        .find_map(|c| (!c.harness.is_empty()).then(|| c.harness.clone()))
        .unwrap_or_default();
    let mut groups: BTreeMap<(i64, String), Turn> = BTreeMap::new();
    for (idxs, stitched) in chunk::reconstruct_blocks(chunks) {
        let head = &chunks[idxs[0]];
        let text = chunk::unrender(&head.block_type, &stitched, head.tool_name.as_deref()).to_string();
        let turn = groups
            .entry((head.seq, head.turn_uuid.clone()))
            .or_insert_with(|| Turn {
                seq: head.seq,
                turn_uuid: head.turn_uuid.clone(),
                ts: head.ts.clone(),
                role: head.role.clone(),
                model: head.model.clone(),
                cwd: head.cwd.clone(),
                input_tokens: head.input_tokens,
                output_tokens: head.output_tokens,
                cache_read_tokens: head.cache_read_tokens,
                cache_write_tokens: head.cache_write_tokens,
                blocks: Vec::new(),
            });
        if turn.model.is_none() {
            turn.model = head.model.clone();
        }
        if turn.cwd.is_none() {
            turn.cwd = head.cwd.clone();
        }
        turn.input_tokens = turn.input_tokens.or(head.input_tokens);
        turn.output_tokens = turn.output_tokens.or(head.output_tokens);
        turn.cache_read_tokens = turn.cache_read_tokens.or(head.cache_read_tokens);
        turn.cache_write_tokens = turn.cache_write_tokens.or(head.cache_write_tokens);
        turn.blocks.push(Block {
            block_idx: head.block_idx,
            block_type: head.block_type.clone(),
            text,
            tool_name: head.tool_name.clone(),
            tool_use_id: head.tool_use_id.clone(),
            is_error: head.is_error,
        });
    }
    let mut turns: Vec<Turn> = groups.into_values().collect();
    for turn in &mut turns {
        turn.blocks.sort_by_key(|b| b.block_idx);
    }
    (harness, turns)
}

/// Map one session's `turns` to an ATIF v1.7 [`Trajectory`].
pub fn build_trajectory(session_id: &str, harness: &str, source_ref: String, turns: &[Turn]) -> Outcome {
    for turn in turns {
        match turn.role.as_str() {
            "user" | "assistant" | "system" | "developer" => {}
            "tool" if turn.blocks.iter().all(|b| b.block_type == "tool_result") => {}
            _ => return Outcome::Skipped(SkipReason::UnsupportedRole),
        }
    }

    let mut ordered: Vec<&Turn> = turns.iter().collect();
    ordered.sort_by(|a, b| (a.seq, &a.turn_uuid).cmp(&(b.seq, &b.turn_uuid)));

    let cwd = ordered.iter().find_map(|t| non_empty_opt(&t.cwd)).map(str::to_string);
    let last_model = ordered
        .iter()
        .rev()
        .find_map(|t| non_empty_opt(&t.model))
        .map(str::to_string);

    let mut steps: Vec<Step> = Vec::new();
    // Open calls of the active `agent` step: `(step_idx, call_id, tool_name)`. Cleared whenever a
    // new step starts so a missing result never shifts pairings in later steps.
    let mut open_calls: Vec<(usize, String, Option<String>)> = Vec::new();
    // Whether the last step is an agent response that no input has followed yet. A harness may
    // write one response as several assistant turns (Claude writes each block as its own turn), and
    // they all belong to that step. A turn of another role or a tool result is input.
    let mut responding = false;
    let mut orphan_results = 0usize;

    for turn in ordered {
        if turn.role != "assistant" {
            responding = false;
        }
        match turn.role.as_str() {
            "assistant" => {
                if turn.blocks.iter().any(|b| b.block_type != "tool_result") {
                    if !responding {
                        open_calls.clear();
                        steps.push(Step {
                            step_id: steps.len() + 1,
                            timestamp: non_empty(&turn.ts),
                            source: "agent",
                            model_name: None,
                            message: String::new(),
                            reasoning_content: None,
                            tool_calls: None,
                            observation: None,
                            metrics: None,
                        });
                        responding = true;
                    }
                    let step_idx = steps.len() - 1;
                    let step = &mut steps[step_idx];
                    if step.model_name.is_none() {
                        step.model_name = non_empty_opt(&turn.model).map(str::to_string);
                    }
                    for block in &turn.blocks {
                        match block.block_type.as_str() {
                            "text" if !block.text.is_empty() => push_line(&mut step.message, &block.text),
                            "thinking" if !block.text.is_empty() => {
                                push_line(step.reasoning_content.get_or_insert_with(String::new), &block.text)
                            }
                            "tool_use" => {
                                let call_id = non_empty_opt(&block.tool_use_id)
                                    .map(str::to_string)
                                    .unwrap_or_else(|| format!("{}:{}", turn.turn_uuid, block.block_idx));
                                open_calls.push((step_idx, call_id.clone(), block.tool_name.clone()));
                                step.tool_calls.get_or_insert_with(Vec::new).push(ToolCall {
                                    tool_call_id: call_id,
                                    function_name: block.tool_name.clone().unwrap_or_default(),
                                    arguments: parse_arguments(&block.text),
                                });
                            }
                            _ => {}
                        }
                    }
                    add_counts(&mut step.metrics, turn);
                }
                for block in turn.blocks.iter().filter(|b| b.block_type == "tool_result") {
                    responding = false;
                    if !attach_result(&mut steps, &mut open_calls, block) {
                        orphan_results += 1;
                    }
                }
            }
            "user" | "system" | "developer" => {
                for block in turn.blocks.iter().filter(|b| b.block_type == "tool_result") {
                    if !attach_result(&mut steps, &mut open_calls, block) {
                        orphan_results += 1;
                    }
                }
                let texts: Vec<&str> = turn
                    .blocks
                    .iter()
                    .filter(|b| b.block_type == "text" && !b.text.is_empty())
                    .map(|b| b.text.as_str())
                    .collect();
                if !texts.is_empty() {
                    open_calls.clear();
                    let step_id = steps.len() + 1;
                    let source = if turn.role == "user" { "user" } else { "system" };
                    steps.push(Step {
                        step_id,
                        timestamp: non_empty(&turn.ts),
                        source,
                        model_name: None,
                        message: texts.join("\n"),
                        reasoning_content: None,
                        tool_calls: None,
                        observation: None,
                        metrics: None,
                    });
                }
            }
            "tool" => {
                for block in &turn.blocks {
                    if !attach_result(&mut steps, &mut open_calls, block) {
                        orphan_results += 1;
                    }
                }
            }
            _ => unreachable!("checked above"),
        }
    }

    if steps.is_empty() {
        return Outcome::Skipped(SkipReason::NoSteps);
    }

    let agent_name = if harness.is_empty() {
        "unknown".to_string()
    } else {
        harness.to_string()
    };
    let final_metrics = totals(&steps);
    Outcome::Exported(Trajectory {
        schema_version: SCHEMA_VERSION,
        session_id: session_id.to_string(),
        agent: Agent {
            name: agent_name,
            version: "unknown",
            model_name: last_model,
        },
        steps,
        final_metrics,
        extra: TrajectoryExtra {
            source_ref,
            cwd,
            adapter: "funes",
            orphan_results,
        },
    })
}

fn attach_result(steps: &mut [Step], open_calls: &mut Vec<(usize, String, Option<String>)>, block: &Block) -> bool {
    let extra = (block.is_error == Some(true)).then_some(ResultExtra { is_error: true });
    if let Some(call_id) = non_empty_opt(&block.tool_use_id) {
        let Some(step_idx) = steps.iter().rposition(|step| {
            step.tool_calls
                .as_ref()
                .is_some_and(|calls| calls.iter().any(|c| c.tool_call_id == call_id))
        }) else {
            return false;
        };
        if let Some(pos) = open_calls
            .iter()
            .position(|(idx, id, _)| *idx == step_idx && id == call_id)
        {
            open_calls.remove(pos);
        }
        push_observation(&mut steps[step_idx], call_id.to_string(), block.text.clone(), extra);
        return true;
    }

    if open_calls.is_empty() {
        return false;
    }
    let pos = block
        .tool_name
        .as_deref()
        .and_then(|name| open_calls.iter().position(|(_, _, n)| n.as_deref() == Some(name)))
        .unwrap_or(0);
    let (step_idx, call_id, _) = open_calls.remove(pos);
    push_observation(&mut steps[step_idx], call_id, block.text.clone(), extra);
    true
}

/// Append `text` to `buf`, on a new line when `buf` already holds text.
fn push_line(buf: &mut String, text: &str) {
    if !buf.is_empty() {
        buf.push('\n');
    }
    buf.push_str(text);
}

fn push_observation(step: &mut Step, source_call_id: String, content: String, extra: Option<ResultExtra>) {
    step.observation
        .get_or_insert_with(|| Observation { results: Vec::new() })
        .results
        .push(ObservationResult {
            source_call_id,
            content,
            extra,
        });
}

fn add_counts(metrics: &mut Option<Metrics>, turn: &Turn) {
    let prompt = sum([turn.input_tokens, turn.cache_read_tokens, turn.cache_write_tokens]);
    if prompt.is_none() && turn.output_tokens.is_none() {
        return;
    }
    let m = metrics.get_or_insert_with(Metrics::default);
    m.prompt_tokens = sum([m.prompt_tokens, prompt]);
    m.completion_tokens = sum([m.completion_tokens, turn.output_tokens]);
    m.cached_tokens = sum([m.cached_tokens, turn.cache_read_tokens]);
    m.extra = sum([m.extra.as_ref().map(|e| e.cache_write_tokens), turn.cache_write_tokens])
        .map(|cache_write_tokens| MetricsExtra { cache_write_tokens });
}

fn totals(steps: &[Step]) -> Option<FinalMetrics> {
    let metrics: Vec<&Metrics> = steps.iter().filter_map(|s| s.metrics.as_ref()).collect();
    if metrics.is_empty() {
        return None;
    }
    let written = sum(metrics.iter().map(|m| m.extra.as_ref().map(|e| e.cache_write_tokens)));
    Some(FinalMetrics {
        total_prompt_tokens: sum(metrics.iter().map(|m| m.prompt_tokens)),
        total_completion_tokens: sum(metrics.iter().map(|m| m.completion_tokens)),
        total_cached_tokens: sum(metrics.iter().map(|m| m.cached_tokens)),
        total_steps: steps.len(),
        extra: written.map(|total_cache_write_tokens| FinalMetricsExtra {
            total_cache_write_tokens,
        }),
    })
}

fn sum(counts: impl IntoIterator<Item = Option<i64>>) -> Option<i64> {
    counts.into_iter().flatten().reduce(i64::saturating_add)
}

fn parse_arguments(raw: &str) -> Map<String, Value> {
    match serde_json::from_str::<Value>(raw) {
        Ok(Value::Object(map)) => map,
        Ok(other) => Map::from_iter([("value".to_string(), other)]),
        Err(_) => Map::from_iter([("raw".to_string(), Value::String(raw.to_string()))]),
    }
}

fn non_empty(s: &str) -> Option<String> {
    (!s.is_empty()).then(|| s.to_string())
}

fn non_empty_opt(s: &Option<String>) -> Option<&str> {
    s.as_deref().filter(|v| !v.is_empty())
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn block(idx: i64, block_type: &str, text: &str) -> Block {
        Block {
            block_idx: idx,
            block_type: block_type.into(),
            text: text.into(),
            tool_name: None,
            tool_use_id: None,
            is_error: None,
        }
    }

    fn turn(seq: i64, role: &str, blocks: Vec<Block>) -> Turn {
        Turn {
            seq,
            turn_uuid: format!("t{seq}"),
            ts: format!("2026-12-08T08:00:{seq:02}Z"),
            role: role.into(),
            model: None,
            cwd: None,
            input_tokens: None,
            output_tokens: None,
            cache_read_tokens: None,
            cache_write_tokens: None,
            blocks,
        }
    }

    #[test]
    fn maps_roles_models_cwd_and_pairs_results_by_id() {
        let mut sys = turn(0, "developer", vec![block(0, "text", "Follow repo conventions.")]);
        sys.cwd = Some("/work/app".into());

        let usr = turn(1, "user", vec![block(0, "text", "Fix calc.py")]);

        let mut call_a = block(2, "tool_use", r#"{"path":"calc.py"}"#);
        call_a.tool_name = Some("read".into());
        call_a.tool_use_id = Some("c_read".into());
        let mut call_b = block(3, "tool_use", r#"{"command":"pytest"}"#);
        call_b.tool_name = Some("bash".into());
        call_b.tool_use_id = Some("c_bash".into());
        let mut asst1 = turn(
            2,
            "assistant",
            vec![
                block(0, "thinking", "Read before running pytest."),
                block(1, "text", "Checking the file and tests."),
                call_a,
                call_b,
            ],
        );
        asst1.model = Some("model-v1".into());

        // Results arrive out of call order: bash first (failing), then read (clean).
        let mut res_b = block(0, "tool_result", "Exit code 1");
        res_b.tool_name = Some("bash".into());
        res_b.tool_use_id = Some("c_bash".into());
        res_b.is_error = Some(true);
        let tool1 = turn(3, "tool", vec![res_b]);

        let mut res_a = block(0, "tool_result", "1\tdef add(a, b): return a - b");
        res_a.tool_name = Some("read".into());
        res_a.tool_use_id = Some("c_read".into());
        res_a.is_error = Some(false);
        // Claude-style user turn carrying both a tool_result and a follow-up user message.
        let usr2 = turn(4, "user", vec![res_a, block(1, "text", "Go ahead and fix it")]);

        let mut asst2 = turn(5, "assistant", vec![block(0, "text", "Done.")]);
        asst2.model = Some("model-v2".into());

        let Outcome::Exported(traj) =
            build_trajectory("s1", "pi", "local:s1".into(), &[sys, usr, asst1, tool1, usr2, asst2])
        else {
            panic!("expected exported trajectory");
        };

        assert_eq!(traj.schema_version, "ATIF-v1.7");
        assert_eq!(traj.agent.name, "pi");
        assert_eq!(traj.agent.version, "unknown");
        assert_eq!(traj.agent.model_name.as_deref(), Some("model-v2"));
        assert_eq!(traj.extra.cwd.as_deref(), Some("/work/app"));
        assert_eq!(traj.extra.orphan_results, 0);
        assert_eq!(
            traj.steps.iter().map(|s| (s.step_id, s.source)).collect::<Vec<_>>(),
            vec![(1, "system"), (2, "user"), (3, "agent"), (4, "user"), (5, "agent")]
        );
        assert_eq!(traj.steps[2].model_name.as_deref(), Some("model-v1"));
        assert_eq!(
            traj.steps[2].reasoning_content.as_deref(),
            Some("Read before running pytest.")
        );
        let obs = traj.steps[2].observation.as_ref().unwrap();
        assert_eq!(obs.results.len(), 2);
        assert_eq!(obs.results[0].source_call_id, "c_bash");
        assert_eq!(obs.results[0].extra, Some(ResultExtra { is_error: true }));
        assert_eq!(obs.results[1].source_call_id, "c_read");
        assert_eq!(obs.results[1].extra, None);
    }

    #[test]
    fn pairs_unkeyed_calls_in_order_without_leaking_across_turns() {
        let mut c1 = block(0, "tool_use", r#"{"command":"ls"}"#);
        c1.tool_name = Some("bash".into());
        let mut c2 = block(2, "tool_use", r#"{"command":"pwd"}"#);
        c2.tool_name = Some("bash".into());
        let asst1 = turn(0, "assistant", vec![c1, c2]);

        // Only one result arrives before the next turn (the second call was cancelled).
        let mut r1 = block(0, "tool_result", "Cargo.toml");
        r1.tool_name = Some("bash".into());
        let tool1 = turn(1, "tool", vec![r1]);

        let mut c3 = block(0, "tool_use", r#"{"command":"whoami"}"#);
        c3.tool_name = Some("bash".into());
        let asst2 = turn(2, "assistant", vec![c3]);

        let mut r3 = block(0, "tool_result", "me");
        r3.tool_name = Some("bash".into());
        let tool2 = turn(3, "tool", vec![r3]);

        let Outcome::Exported(traj) = build_trajectory("s2", "pi", "local:s2".into(), &[asst1, tool1, asst2, tool2])
        else {
            panic!("expected exported trajectory");
        };

        let step1_calls = traj.steps[0].tool_calls.as_ref().unwrap();
        assert_eq!(step1_calls[0].tool_call_id, "t0:0");
        assert_eq!(step1_calls[1].tool_call_id, "t0:2");
        let step1_obs = traj.steps[0].observation.as_ref().unwrap();
        assert_eq!(step1_obs.results.len(), 1);
        assert_eq!(step1_obs.results[0].source_call_id, "t0:0");

        // Turn 2's result pairs with turn 2's call, not turn 0's unanswered second call.
        let step2_obs = traj.steps[1].observation.as_ref().unwrap();
        assert_eq!(step2_obs.results[0].source_call_id, "t2:0");
        assert_eq!(step2_obs.results[0].content, "me");
    }

    #[test]
    fn merges_a_response_written_across_turns_and_pairs_its_unkeyed_calls() {
        // Claude's shape: one response written as a turn per block, its parallel calls without ids.
        let usr = turn(0, "user", vec![block(0, "text", "What is in the repo?")]);
        let think = turn(
            1,
            "assistant",
            vec![block(0, "thinking", "List it, then read the README.")],
        );
        let mut say = turn(2, "assistant", vec![block(0, "text", "Checking.")]);
        say.model = Some("claude-model".into());
        let mut ls = block(0, "tool_use", r#"{"command":"ls"}"#);
        ls.tool_name = Some("Bash".into());
        let mut read = block(0, "tool_use", r#"{"file_path":"README.md"}"#);
        read.tool_name = Some("Read".into());
        let (call_ls, call_read) = (turn(3, "assistant", vec![ls]), turn(4, "assistant", vec![read]));
        let mut ls_out = block(0, "tool_result", "README.md");
        ls_out.tool_name = Some("Bash".into());
        let mut read_out = block(0, "tool_result", "# funes");
        read_out.tool_name = Some("Read".into());
        let (res_ls, res_read) = (turn(5, "tool", vec![ls_out]), turn(6, "tool", vec![read_out]));
        let done = turn(7, "assistant", vec![block(0, "text", "A README.")]);

        let Outcome::Exported(traj) = build_trajectory(
            "s4",
            "claude",
            "local:s4".into(),
            &[usr, think, say, call_ls, call_read, res_ls, res_read, done],
        ) else {
            panic!("expected exported trajectory");
        };

        assert_eq!(traj.steps.len(), 3);
        let response = &traj.steps[1];
        assert_eq!(response.timestamp.as_deref(), Some("2026-12-08T08:00:01Z"));
        assert_eq!(response.model_name.as_deref(), Some("claude-model"));
        assert_eq!(
            response.reasoning_content.as_deref(),
            Some("List it, then read the README.")
        );
        assert_eq!(response.message, "Checking.");
        let calls: Vec<&str> = response
            .tool_calls
            .as_ref()
            .unwrap()
            .iter()
            .map(|c| c.tool_call_id.as_str())
            .collect();
        assert_eq!(calls, ["t3:0", "t4:0"]);
        let results: Vec<(&str, &str)> = response
            .observation
            .as_ref()
            .unwrap()
            .results
            .iter()
            .map(|r| (r.source_call_id.as_str(), r.content.as_str()))
            .collect();
        assert_eq!(results, [("t3:0", "README.md"), ("t4:0", "# funes")]);
        assert_eq!(traj.steps[2].message, "A README.");
        assert_eq!(traj.extra.orphan_results, 0);
    }

    #[test]
    fn sums_token_counts_into_step_metrics_and_final_metrics() {
        let usr = turn(0, "user", vec![block(0, "text", "Fix calc.py")]);
        // Indexed before the token columns existed.
        let ask = turn(1, "assistant", vec![block(0, "text", "Which test fails?")]);
        let answer = turn(2, "user", vec![block(0, "text", "test_add")]);
        // One response written as a thinking turn and a call turn, its counts on the call turn.
        let think = turn(3, "assistant", vec![block(0, "thinking", "Read calc.py first.")]);
        let mut read = block(0, "tool_use", r#"{"path":"calc.py"}"#);
        read.tool_name = Some("read".into());
        let mut call = turn(4, "assistant", vec![read]);
        call.input_tokens = Some(2);
        call.output_tokens = Some(847);
        call.cache_read_tokens = Some(155_350);
        call.cache_write_tokens = Some(3_814);
        let mut out = block(0, "tool_result", "def add(a, b): return a - b");
        out.tool_name = Some("read".into());
        let res = turn(5, "tool", vec![out]);
        let mut fixed = turn(6, "assistant", vec![block(0, "text", "Fixed.")]);
        fixed.input_tokens = Some(10);
        fixed.output_tokens = Some(20);
        fixed.cache_read_tokens = Some(1_000);

        let Outcome::Exported(traj) = build_trajectory(
            "s5",
            "claude",
            "local:s5".into(),
            &[usr.clone(), ask.clone(), answer, think, call, res, fixed],
        ) else {
            panic!("expected exported trajectory");
        };

        assert_eq!(
            traj.steps.iter().map(|s| s.source).collect::<Vec<_>>(),
            ["user", "agent", "user", "agent", "agent"]
        );
        assert_eq!(traj.steps[1].metrics, None);
        assert_eq!(
            json!(traj.steps[3].metrics),
            json!({
                "prompt_tokens": 159_166,
                "completion_tokens": 847,
                "cached_tokens": 155_350,
                "extra": {"cache_write_tokens": 3_814}
            })
        );
        assert_eq!(
            json!(traj.steps[4].metrics),
            json!({"prompt_tokens": 1_010, "completion_tokens": 20, "cached_tokens": 1_000})
        );
        assert_eq!(
            json!(traj.final_metrics),
            json!({
                "total_prompt_tokens": 160_176,
                "total_completion_tokens": 867,
                "total_cached_tokens": 156_350,
                "total_steps": 5,
                "extra": {"total_cache_write_tokens": 3_814}
            })
        );

        let Outcome::Exported(uncounted) = build_trajectory("s6", "claude", "local:s6".into(), &[usr, ask]) else {
            panic!("expected exported trajectory");
        };
        assert_eq!(uncounted.final_metrics, None);
    }

    #[test]
    fn parses_non_object_and_raw_arguments_and_counts_orphan_results() {
        let mut raw_call = block(0, "tool_use", "*** Begin Patch\n*** End Patch");
        raw_call.tool_name = Some("apply_patch".into());
        raw_call.tool_use_id = Some("c1".into());
        let mut scalar_call = block(1, "tool_use", "[1, 2]");
        scalar_call.tool_name = Some("custom".into());
        scalar_call.tool_use_id = Some("c2".into());
        let asst = turn(0, "assistant", vec![raw_call, scalar_call]);

        let mut orphan_id = block(0, "tool_result", "missing");
        orphan_id.tool_use_id = Some("c_missing".into());
        let orphan_unkeyed = block(1, "tool_result", "also missing");
        // Clear open_calls with a user step first so orphan_unkeyed has no open call to match.
        let usr = turn(1, "user", vec![block(0, "text", "next")]);
        let tool_orphan = turn(2, "tool", vec![orphan_id, orphan_unkeyed]);

        let Outcome::Exported(traj) = build_trajectory("s3", "codex", "local:s3".into(), &[asst, usr, tool_orphan])
        else {
            panic!("expected exported trajectory");
        };

        let calls = traj.steps[0].tool_calls.as_ref().unwrap();
        assert_eq!(
            json!(calls[0].arguments),
            json!({"raw": "*** Begin Patch\n*** End Patch"})
        );
        assert_eq!(json!(calls[1].arguments), json!({"value": [1, 2]}));
        assert_eq!(traj.extra.orphan_results, 2);
    }

    #[test]
    fn skips_non_agent_roles_and_step_free_sessions() {
        let issue = turn(0, "contributor", vec![block(0, "text", "bug report")]);
        assert_eq!(
            build_trajectory("gh#1", "github", "local:gh#1".into(), &[issue]),
            Outcome::Skipped(SkipReason::UnsupportedRole)
        );

        let only_result = turn(0, "tool", vec![block(0, "tool_result", "orphan")]);
        assert_eq!(
            build_trajectory("empty", "pi", "local:empty".into(), &[only_result]),
            Outcome::Skipped(SkipReason::NoSteps)
        );
    }
}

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
                blocks: Vec::new(),
            });
        if turn.model.is_none() {
            turn.model = head.model.clone();
        }
        if turn.cwd.is_none() {
            turn.cwd = head.cwd.clone();
        }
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
    // new step starts so a missing result never shifts pairings in later turns.
    let mut open_calls: Vec<(usize, String, Option<String>)> = Vec::new();
    let mut orphan_results = 0usize;

    for turn in ordered {
        match turn.role.as_str() {
            "assistant" => {
                if turn.blocks.iter().any(|b| b.block_type != "tool_result") {
                    open_calls.clear();
                    let step_idx = steps.len();
                    let mut texts = Vec::new();
                    let mut thoughts = Vec::new();
                    let mut calls = Vec::new();
                    for block in &turn.blocks {
                        match block.block_type.as_str() {
                            "text" if !block.text.is_empty() => texts.push(block.text.as_str()),
                            "thinking" if !block.text.is_empty() => thoughts.push(block.text.as_str()),
                            "tool_use" => {
                                let call_id = non_empty_opt(&block.tool_use_id)
                                    .map(str::to_string)
                                    .unwrap_or_else(|| format!("{}:{}", turn.turn_uuid, block.block_idx));
                                open_calls.push((step_idx, call_id.clone(), block.tool_name.clone()));
                                calls.push(ToolCall {
                                    tool_call_id: call_id,
                                    function_name: block.tool_name.clone().unwrap_or_default(),
                                    arguments: parse_arguments(&block.text),
                                });
                            }
                            _ => {}
                        }
                    }
                    steps.push(Step {
                        step_id: step_idx + 1,
                        timestamp: non_empty(&turn.ts),
                        source: "agent",
                        model_name: non_empty_opt(&turn.model).map(str::to_string),
                        message: texts.join("\n"),
                        reasoning_content: (!thoughts.is_empty()).then(|| thoughts.join("\n")),
                        tool_calls: (!calls.is_empty()).then_some(calls),
                        observation: None,
                    });
                }
                for block in turn.blocks.iter().filter(|b| b.block_type == "tool_result") {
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
    Outcome::Exported(Trajectory {
        schema_version: SCHEMA_VERSION,
        session_id: session_id.to_string(),
        agent: Agent {
            name: agent_name,
            version: "unknown",
            model_name: last_model,
        },
        steps,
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

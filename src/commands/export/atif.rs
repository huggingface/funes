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
    /// No turn gives an ATIF step (`steps` requires at least one).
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

impl Trajectory {
    /// How many of the tool results carry no `source_call_id`.
    pub fn unpaired_results(&self) -> usize {
        self.steps
            .iter()
            .filter_map(|step| step.observation.as_ref())
            .flat_map(|observation| &observation.results)
            .filter(|result| result.source_call_id.is_none())
            .count()
    }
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
    /// The `tool_call_id` of the call this result answers. `None` when the result's `tool_use_id`
    /// names no call of the session.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub source_call_id: Option<String>,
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
    // Whether the last step is an agent response that no input has followed yet. A harness may
    // write one response as several assistant turns (Claude writes each block as its own turn), and
    // they all belong to that step. A turn of another role or a tool result is input.
    let mut responding = false;

    for turn in ordered {
        if turn.role != "assistant" {
            responding = false;
        }
        match turn.role.as_str() {
            "assistant" => {
                if turn.blocks.iter().any(|b| b.block_type != "tool_result") {
                    if !responding {
                        steps.push(Step {
                            step_id: steps.len() + 1,
                            timestamp: non_empty(&turn.ts),
                            source: "agent",
                            model_name: None,
                            message: String::new(),
                            reasoning_content: None,
                            tool_calls: None,
                            observation: None,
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
                                step.tool_calls.get_or_insert_with(Vec::new).push(ToolCall {
                                    tool_call_id: call_id,
                                    function_name: block.tool_name.clone().unwrap_or_default(),
                                    arguments: parse_arguments(&block.text),
                                });
                            }
                            _ => {}
                        }
                    }
                }
                for block in turn.blocks.iter().filter(|b| b.block_type == "tool_result") {
                    responding = false;
                    attach_result(&mut steps, turn, block);
                }
            }
            "user" | "system" | "developer" => {
                for block in turn.blocks.iter().filter(|b| b.block_type == "tool_result") {
                    attach_result(&mut steps, turn, block);
                }
                let texts: Vec<&str> = turn
                    .blocks
                    .iter()
                    .filter(|b| b.block_type == "text" && !b.text.is_empty())
                    .map(|b| b.text.as_str())
                    .collect();
                if !texts.is_empty() {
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
                    attach_result(&mut steps, turn, block);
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
        },
    })
}

/// Add a tool result of `turn` to the observation of the step that holds the call its
/// `tool_use_id` names. A result that names no call of the session keeps its place, without a
/// `source_call_id`: the last step takes it when that is an agent step, and a `system` step of its
/// own otherwise. Its place does not pair it with a call: a harness may return the results of a
/// response in another order than the calls.
fn attach_result(steps: &mut Vec<Step>, turn: &Turn, block: &Block) {
    let extra = (block.is_error == Some(true)).then_some(ResultExtra { is_error: true });
    if let Some(call_id) = non_empty_opt(&block.tool_use_id) {
        let named = steps.iter().rposition(|step| {
            step.tool_calls
                .as_ref()
                .is_some_and(|calls| calls.iter().any(|c| c.tool_call_id == call_id))
        });
        if let Some(step_idx) = named {
            push_observation(
                &mut steps[step_idx],
                Some(call_id.to_string()),
                block.text.clone(),
                extra,
            );
            return;
        }
    }
    if steps.last().is_none_or(|step| step.source != "agent") {
        steps.push(Step {
            step_id: steps.len() + 1,
            timestamp: non_empty(&turn.ts),
            source: "system",
            model_name: None,
            message: String::new(),
            reasoning_content: None,
            tool_calls: None,
            observation: None,
        });
    }
    let step_idx = steps.len() - 1;
    push_observation(&mut steps[step_idx], None, block.text.clone(), extra);
}

/// Append `text` to `buf`, on a new line when `buf` already holds text.
fn push_line(buf: &mut String, text: &str) {
    if !buf.is_empty() {
        buf.push('\n');
    }
    buf.push_str(text);
}

fn push_observation(step: &mut Step, source_call_id: Option<String>, content: String, extra: Option<ResultExtra>) {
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

    /// The ids of a step's calls, in order.
    fn call_ids(step: &Step) -> Vec<&str> {
        step.tool_calls
            .iter()
            .flatten()
            .map(|c| c.tool_call_id.as_str())
            .collect()
    }

    /// A step's results in order, each with its `source_call_id`.
    fn results(step: &Step) -> Vec<(Option<&str>, &str)> {
        step.observation
            .iter()
            .flat_map(|o| &o.results)
            .map(|r| (r.source_call_id.as_deref(), r.content.as_str()))
            .collect()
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
        assert_eq!(obs.results[0].source_call_id.as_deref(), Some("c_bash"));
        assert_eq!(obs.results[0].extra, Some(ResultExtra { is_error: true }));
        assert_eq!(obs.results[1].source_call_id.as_deref(), Some("c_read"));
        assert_eq!(obs.results[1].extra, None);
    }

    #[test]
    fn leaves_results_without_an_id_unpaired_under_their_step() {
        // Two calls of one tool without ids, answered in the opposite order.
        let mut ls = block(0, "tool_use", r#"{"command":"ls"}"#);
        ls.tool_name = Some("bash".into());
        let mut pwd = block(2, "tool_use", r#"{"command":"pwd"}"#);
        pwd.tool_name = Some("bash".into());
        let asst1 = turn(0, "assistant", vec![ls, pwd]);
        let mut pwd_out = block(0, "tool_result", "/work");
        pwd_out.tool_name = Some("bash".into());
        let mut ls_out = block(0, "tool_result", "Cargo.toml");
        ls_out.tool_name = Some("bash".into());
        let (tool1, tool2) = (turn(1, "tool", vec![pwd_out]), turn(2, "tool", vec![ls_out]));

        let mut whoami = block(0, "tool_use", r#"{"command":"whoami"}"#);
        whoami.tool_name = Some("bash".into());
        let asst2 = turn(3, "assistant", vec![whoami]);
        let mut whoami_out = block(0, "tool_result", "me");
        whoami_out.tool_name = Some("bash".into());
        let tool3 = turn(4, "tool", vec![whoami_out]);

        let Outcome::Exported(traj) =
            build_trajectory("s2", "pi", "local:s2".into(), &[asst1, tool1, tool2, asst2, tool3])
        else {
            panic!("expected exported trajectory");
        };

        assert_eq!(call_ids(&traj.steps[0]), ["t0:0", "t0:2"]);
        assert_eq!(results(&traj.steps[0]), [(None, "/work"), (None, "Cargo.toml")]);
        assert_eq!(call_ids(&traj.steps[1]), ["t3:0"]);
        assert_eq!(results(&traj.steps[1]), [(None, "me")]);
        assert_eq!(
            json!(traj.steps[1].observation),
            json!({"results": [{"content": "me"}]})
        );
    }

    #[test]
    fn pairs_only_the_results_whose_id_names_a_call() {
        // Three calls of one tool answered in reverse order. Only the last call and its result
        // carry an id.
        let mut calls: Vec<Block> = ["a", "b", "c"]
            .iter()
            .enumerate()
            .map(|(i, cmd)| {
                let mut call = block(i as i64, "tool_use", &format!(r#"{{"command":"{cmd}"}}"#));
                call.tool_name = Some("bash".into());
                call
            })
            .collect();
        calls[2].tool_use_id = Some("c_c".into());
        let asst = turn(0, "assistant", calls);
        let mut out_c = block(0, "tool_result", "out c");
        out_c.tool_use_id = Some("c_c".into());
        let (out_b, out_a) = (block(0, "tool_result", "out b"), block(0, "tool_result", "out a"));
        // No call of the session carries the id this result names.
        let mut out_d = block(0, "tool_result", "out d");
        out_d.tool_use_id = Some("c_d".into());

        let Outcome::Exported(traj) = build_trajectory(
            "s5",
            "claude",
            "local:s5".into(),
            &[
                asst,
                turn(1, "tool", vec![out_c]),
                turn(2, "tool", vec![out_b]),
                turn(3, "tool", vec![out_a]),
                turn(4, "tool", vec![out_d]),
            ],
        ) else {
            panic!("expected exported trajectory");
        };

        assert_eq!(call_ids(&traj.steps[0]), ["t0:0", "t0:1", "c_c"]);
        assert_eq!(
            results(&traj.steps[0]),
            [
                (Some("c_c"), "out c"),
                (None, "out b"),
                (None, "out a"),
                (None, "out d")
            ]
        );
        assert_eq!(traj.unpaired_results(), 3);
    }

    #[test]
    fn writes_an_unpaired_result_that_follows_an_input_step_in_a_step_of_its_own() {
        let mut call = block(0, "tool_use", r#"{"command":"sleep 60"}"#);
        call.tool_name = Some("bash".into());
        let asst = turn(0, "assistant", vec![call]);
        let usr = turn(1, "user", vec![block(0, "text", "next")]);
        // Two outputs come back after the next user message. No call of the session carries the id
        // the second one names.
        let late = turn(2, "tool", vec![block(0, "tool_result", "done")]);
        let mut out_gone = block(0, "tool_result", "deployed");
        out_gone.tool_use_id = Some("c_gone".into());
        let later = turn(3, "tool", vec![out_gone]);

        let Outcome::Exported(traj) = build_trajectory("s6", "claude", "local:s6".into(), &[asst, usr, late, later])
        else {
            panic!("expected exported trajectory");
        };

        assert_eq!(
            traj.steps.iter().map(|s| s.source).collect::<Vec<_>>(),
            ["agent", "user", "system", "system"]
        );
        assert!(traj.steps[0].observation.is_none());
        assert_eq!(
            json!(traj.steps[2]),
            json!({
                "step_id": 3,
                "timestamp": "2026-12-08T08:00:02Z",
                "source": "system",
                "message": "",
                "observation": {"results": [{"content": "done"}]}
            })
        );
        assert_eq!(results(&traj.steps[3]), [(None, "deployed")]);
        assert_eq!(traj.unpaired_results(), 2);
    }

    #[test]
    fn writes_a_result_that_no_step_precedes_in_a_step_of_its_own() {
        let stray = turn(0, "tool", vec![block(0, "tool_result", "context")]);
        let usr = turn(1, "user", vec![block(0, "text", "hello")]);
        let asst = turn(2, "assistant", vec![block(0, "text", "hi")]);

        let Outcome::Exported(traj) = build_trajectory("s7", "codex", "local:s7".into(), &[stray, usr, asst]) else {
            panic!("expected exported trajectory");
        };

        assert_eq!(
            traj.steps.iter().map(|s| s.source).collect::<Vec<_>>(),
            ["system", "user", "agent"]
        );
        assert_eq!(results(&traj.steps[0]), [(None, "context")]);
        assert_eq!(traj.unpaired_results(), 1);
    }

    #[test]
    fn merges_a_response_written_across_turns() {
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
        assert_eq!(call_ids(response), ["t3:0", "t4:0"]);
        assert_eq!(results(response), [(None, "README.md"), (None, "# funes")]);
        assert_eq!(traj.steps[2].message, "A README.");
    }

    #[test]
    fn parses_non_object_and_raw_arguments() {
        let mut raw_call = block(0, "tool_use", "*** Begin Patch\n*** End Patch");
        raw_call.tool_name = Some("apply_patch".into());
        raw_call.tool_use_id = Some("c1".into());
        let mut scalar_call = block(1, "tool_use", "[1, 2]");
        scalar_call.tool_name = Some("custom".into());
        scalar_call.tool_use_id = Some("c2".into());
        let asst = turn(0, "assistant", vec![raw_call, scalar_call]);

        let Outcome::Exported(traj) = build_trajectory("s3", "codex", "local:s3".into(), &[asst]) else {
            panic!("expected exported trajectory");
        };

        let calls = traj.steps[0].tool_calls.as_ref().unwrap();
        assert_eq!(
            json!(calls[0].arguments),
            json!({"raw": "*** Begin Patch\n*** End Patch"})
        );
        assert_eq!(json!(calls[1].arguments), json!({"value": [1, 2]}));
    }

    #[test]
    fn skips_non_agent_roles_and_step_free_sessions() {
        let issue = turn(0, "contributor", vec![block(0, "text", "bug report")]);
        assert_eq!(
            build_trajectory("gh#1", "github", "local:gh#1".into(), &[issue]),
            Outcome::Skipped(SkipReason::UnsupportedRole)
        );

        let blank = turn(0, "user", vec![block(0, "text", "")]);
        assert_eq!(
            build_trajectory("empty", "pi", "local:empty".into(), &[blank]),
            Outcome::Skipped(SkipReason::NoSteps)
        );
    }
}

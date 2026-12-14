//! Render blocks to text and split into chunks.
//! All indexing is by Unicode code point (char), not bytes.

use crate::traces::{self, Turn};
use serde::{Deserialize, Serialize};
use sha1::{Digest, Sha1};
use std::borrow::Cow;
use std::collections::HashMap;

const MAX_CHARS: usize = 1200;
/// Consecutive splits of one block share this many leading/trailing chars, so reassembly
/// (`recall::stitch`) never needs to match a longer overlap than this.
pub const OVERLAP: usize = 150;

/// Indexing tiers, cheapest-and-highest-value first: L1 `text` (onboarding), L2 `tool_use`, L3
/// `tool_result` (bulky, lowest value). A block's tier decides *when* it's indexed. `thinking` and
/// any unknown block type fold into L1 so nothing is ever dropped by tiering.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Debug, Serialize, Deserialize)]
pub enum Tier {
    Text,
    ToolUse,
    ToolResult,
}

impl Tier {
    /// Every tier, in index order — the block-type set a full index emits.
    pub const ALL: [Tier; 3] = [Tier::Text, Tier::ToolUse, Tier::ToolResult];

    /// The tier a block type belongs to; unknown types fold into L1.
    pub fn of_block(block_type: &str) -> Tier {
        match block_type {
            "tool_use" => Tier::ToolUse,
            "tool_result" => Tier::ToolResult,
            _ => Tier::Text,
        }
    }

    /// Human label for progress output.
    pub fn label(self) -> &'static str {
        match self {
            Tier::Text => "text",
            Tier::ToolUse => "tool_use",
            Tier::ToolResult => "tool_result",
        }
    }
}

#[derive(Clone)]
pub struct Chunk {
    pub id: String,
    pub text: String,
    pub session_id: String,
    pub workdir: String,
    pub turn_uuid: String,
    pub parent_uuid: Option<String>,
    pub seq: i64,
    pub ts: String,
    pub role: String,
    pub block_type: String,
    pub tool_name: Option<String>,
    pub source_path: String,
    pub block_idx: i64,
    pub split_idx: i64,
    pub harness: String,
    /// The session's source repo(s) as `owner/name`, space-joined; empty when unresolvable.
    pub repo: String,
    pub tool_use_id: Option<String>,
    pub model: Option<String>,
    pub is_error: Option<bool>,
    /// The turn's `cwd` as given, where `workdir` is its munged facet.
    pub cwd: Option<String>,
    pub prompt_tokens: Option<i64>,
    pub output_tokens: Option<i64>,
    pub cache_read_tokens: Option<i64>,
    pub cache_write_tokens: Option<i64>,
}

/// A missing tool name renders as the literal "None".
fn py_opt(o: &Option<String>) -> &str {
    o.as_deref().unwrap_or("None")
}

const BASE64_MARKER: &str = ";base64,";

/// Whether `head`, which ends in [`BASE64_MARKER`], is a `data:` URI up to its payload: the marker
/// also occurs in prose, so the scheme must start a URI rather than end a word (`metadata:`), and
/// everything after it must still be the media type.
fn is_data_uri_head(head: &str) -> bool {
    let media = &head[..head.len() - BASE64_MARKER.len()];
    match media.rfind("data:") {
        Some(i) => {
            !media[..i].ends_with(|c: char| c.is_ascii_alphanumeric() || matches!(c, '+' | '-' | '.'))
                && media[i + "data:".len()..]
                    .chars()
                    .all(|c| !c.is_whitespace() && !matches!(c, ',' | '"' | '\''))
        }
        None => false,
    }
}

/// `text` with every inline base64 `data:` URI payload replaced by `[elided]`. A pasted screenshot
/// is megabytes of base64 that swamp its block, carry nothing recallable, and trip secret detectors
/// on values that are not secrets. Applied before a block is scanned: a redaction marker planted
/// inside a payload ends the run this walks, stranding the rest of it.
pub(crate) fn elide_data_uris(text: &str) -> Cow<'_, str> {
    if !text.contains(BASE64_MARKER) {
        return Cow::Borrowed(text);
    }
    // Not `with_capacity(text.len())`: this path runs only when something is elided, so the output
    // is typically a fraction of the input — a screenshot's megabytes collapse to a marker.
    let mut out = String::new();
    let mut rest = text;
    while let Some(at) = rest.find(BASE64_MARKER) {
        let (head, tail) = rest.split_at(at + BASE64_MARKER.len());
        out.push_str(head);
        let payload = tail.len() - tail.trim_start_matches(is_base64_char).len();
        rest = if payload > 0 && is_data_uri_head(head) {
            out.push_str("[elided]");
            &tail[payload..]
        } else {
            tail
        };
    }
    out.push_str(rest);
    Cow::Owned(out)
}

fn is_base64_char(c: char) -> bool {
    c.is_ascii_alphanumeric() || matches!(c, '+' | '/' | '=')
}

fn render(block_type: &str, text: &str, tool_name: &Option<String>) -> String {
    match block_type {
        "tool_use" => format!("[tool_use {}] {}", py_opt(tool_name), text).trim().to_string(),
        "tool_result" => {
            let label = match tool_name {
                Some(n) => format!("tool_result {n}"),
                None => "tool_result".to_string(),
            };
            format!("[{label}] {text}").trim().to_string()
        }
        _ => text.to_string(),
    }
}

/// Strip the `[tool_use …]` or `[tool_result …]` label [`render`] added.
pub fn unrender<'a>(block_type: &str, rendered: &'a str, tool_name: Option<&str>) -> &'a str {
    let label = match block_type {
        "tool_use" => format!("[tool_use {}]", tool_name.unwrap_or("None")),
        "tool_result" => match tool_name {
            Some(n) => format!("[tool_result {n}]"),
            None => "[tool_result]".to_string(),
        },
        _ => return rendered,
    };
    match rendered.strip_prefix(&label) {
        Some(rest) => rest.strip_prefix(' ').unwrap_or(rest),
        None => rendered,
    }
}

/// Last code-point index of `target` in `chars[start..end)`, or -1 if absent.
fn rfind(chars: &[char], target: char, start: usize, end: usize) -> i64 {
    (start..end)
        .rev()
        .find(|&i| chars[i] == target)
        .map(|i| i as i64)
        .unwrap_or(-1)
}

fn split(text: &str) -> Vec<String> {
    let chars: Vec<char> = text.trim().chars().collect();
    let n = chars.len();
    if n == 0 {
        return vec![];
    }
    if n <= MAX_CHARS {
        return vec![chars.iter().collect()];
    }
    let half = (MAX_CHARS / 2) as i64;
    let mut pieces = Vec::new();
    let mut start = 0usize;
    while start < n {
        let mut end = (start + MAX_CHARS).min(n);
        if end < n {
            let mut brk = rfind(&chars, '\n', start, end);
            if brk <= start as i64 + half {
                brk = rfind(&chars, ' ', start, end);
            }
            if brk > start as i64 + half {
                end = brk as usize;
            }
        }
        let piece: String = chars[start..end].iter().collect::<String>().trim().to_string();
        if !piece.is_empty() {
            pieces.push(piece);
        }
        if end >= n {
            break;
        }
        start = end.saturating_sub(OVERLAP).max(start + 1);
    }
    pieces
}

fn cid(session_id: &str, turn_uuid: &str, block_idx: i64, split_idx: i64) -> String {
    let raw = format!("{session_id}:{turn_uuid}:{block_idx}:{split_idx}");
    let mut h = Sha1::new();
    h.update(raw.as_bytes());
    hex::encode(h.finalize())[..16].to_string()
}

/// Join two consecutive splits of one block, dropping the shared [`OVERLAP`] region once. The
/// inverse of the overlap [`split`] introduces; the seam never exceeds `OVERLAP`, so a longer
/// spurious match in periodic text can't swallow real content.
pub(crate) fn stitch(a: &str, b: &str) -> String {
    let ac: Vec<char> = a.chars().collect();
    let bc: Vec<char> = b.chars().collect();
    let max_k = ac.len().min(bc.len()).min(OVERLAP);
    for k in (1..=max_k).rev() {
        if ac[ac.len() - k..] == bc[..k] {
            return ac.iter().chain(bc[k..].iter()).collect();
        }
    }
    format!("{a}{b}")
}

/// Group `chunks` into their blocks, keyed by (session, seq, turn, block_idx). Returns, in first-seen
/// block order, the indices into `chunks` for each block, ordered by `split_idx` — so a caller can
/// [`reconstruct`] each block and map a per-block result back to its rows. `seq` is in the key
/// because a turn logged again at a later seq carries the same ids there, and each copy is a block.
fn group_blocks(chunks: &[Chunk]) -> Vec<Vec<usize>> {
    let mut order: Vec<(String, i64, String, i64)> = Vec::new();
    let mut groups: HashMap<(String, i64, String, i64), Vec<usize>> = HashMap::new();
    for (i, c) in chunks.iter().enumerate() {
        let key = (c.session_id.clone(), c.seq, c.turn_uuid.clone(), c.block_idx);
        let entry = groups.entry(key.clone()).or_default();
        if entry.is_empty() {
            order.push(key);
        }
        entry.push(i);
    }
    order
        .into_iter()
        .map(|k| {
            let mut idxs = groups.remove(&k).unwrap();
            idxs.sort_by_key(|&i| chunks[i].split_idx);
            idxs
        })
        .collect()
}

/// Reconstruct a block's contiguous text from its `pieces` (in `split_idx` order), undoing the
/// overlap [`split`] added. The inverse of `split`: a secret that `split` cut across two chunks is
/// whole again here, so a scanner sees it. `pieces` must be one block's splits, ordered.
fn reconstruct(pieces: &[&str]) -> String {
    let mut iter = pieces.iter();
    match iter.next() {
        None => String::new(),
        Some(first) => iter.fold(first.to_string(), |acc, p| stitch(&acc, p)),
    }
}

/// Group `chunks` into blocks and reconstruct each block's contiguous text in one step — the single
/// entry point both the push gate and `scrub` use to scan whole blocks. Returns, in first-seen block
/// order, each block's chunk indices (ordered by `split_idx`) paired with its reconstructed text, so
/// a per-block scan result maps straight back to the rows it covers.
pub(crate) fn reconstruct_blocks(chunks: &[Chunk]) -> Vec<(Vec<usize>, String)> {
    group_blocks(chunks)
        .into_iter()
        .map(|idxs| {
            let pieces: Vec<&str> = idxs.iter().map(|&i| chunks[i].text.as_str()).collect();
            let text = reconstruct(&pieces);
            (idxs, text)
        })
        .collect()
}

/// Re-chunk a block's (already rendered) `text` after it changed — e.g. a secret was redacted out —
/// reusing the block's identity (session, turn, block_idx, role, …) from `template`. Ids and
/// `split_idx` are regenerated from the new split count, so they stay coordinate-stable. An empty
/// result means nothing indexable survived. The pieces carry `tool_name`, the name `text` renders,
/// which a redaction of the text may have changed.
pub(crate) fn resplit(template: &Chunk, text: &str, tool_name: Option<String>) -> Vec<Chunk> {
    split(text)
        .into_iter()
        .enumerate()
        .map(|(si, piece)| Chunk {
            id: cid(&template.session_id, &template.turn_uuid, template.block_idx, si as i64),
            text: piece,
            split_idx: si as i64,
            tool_name: tool_name.clone(),
            ..(*template).clone()
        })
        .collect()
}

/// Whether an index (with `include_thinking`) stores a block of this type: it isn't a dropped
/// thinking block.
fn block_selected(block_type: &str, include_thinking: bool) -> bool {
    block_type != "thinking" || include_thinking
}

pub fn chunks_from_turns(turns: &[Turn], include_thinking: bool) -> Vec<Chunk> {
    let mut out = Vec::new();
    for turn in turns {
        for (bi, block) in turn.blocks.iter().enumerate() {
            // block_idx counts every block, so skipping a thinking block here never renumbers the
            // rest.
            if !block_selected(&block.block_type, include_thinking) {
                continue;
            }
            let rendered = render(&block.block_type, &block.text, &block.tool_name);
            for (si, piece) in split(&rendered).into_iter().enumerate() {
                out.push(Chunk {
                    id: cid(&turn.session_id, &turn.turn_uuid, bi as i64, si as i64),
                    text: piece,
                    session_id: turn.session_id.clone(),
                    workdir: turn.workdir.clone(),
                    turn_uuid: turn.turn_uuid.clone(),
                    parent_uuid: turn.parent_uuid.clone(),
                    seq: turn.seq,
                    ts: turn.ts.clone(),
                    role: turn.role.clone(),
                    block_type: block.block_type.clone(),
                    tool_name: block.tool_name.clone(),
                    source_path: turn.source_path.clone(),
                    block_idx: bi as i64,
                    split_idx: si as i64,
                    harness: turn.harness.clone(),
                    repo: String::new(),
                    tool_use_id: block.tool_use_id.clone(),
                    model: turn.model.clone(),
                    is_error: block.is_error,
                    cwd: turn.cwd.clone(),
                    prompt_tokens: turn.prompt_tokens,
                    output_tokens: turn.output_tokens,
                    cache_read_tokens: turn.cache_read_tokens,
                    cache_write_tokens: turn.cache_write_tokens,
                });
            }
        }
    }
    out
}

/// The language of a chunk's prose, as an ISO 639-3 code.
pub fn language(role: &str, block_type: &str, split_idx: i64, text: &str) -> Option<&'static str> {
    if block_type != "text" || split_idx != 0 || !matches!(role, "user" | "assistant") {
        return None;
    }
    if role == "user" && traces::is_scaffolding(text) {
        return None;
    }
    whatlang::detect(&prose(text))
        .filter(|info| info.is_reliable())
        .map(|info| info.lang().code())
}

fn prose(text: &str) -> String {
    text.split("```")
        .step_by(2)
        .flat_map(|outside| outside.split('`').step_by(2))
        .collect::<Vec<_>>()
        .join(" ")
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::traces::{Block, Turn, FORMAT_VERSION};

    fn block(block_type: &str, text: &str, tool_name: Option<&str>) -> Block {
        Block {
            block_type: block_type.into(),
            text: text.into(),
            tool_name: tool_name.map(str::to_string),
            tool_use_id: None,
            is_error: None,
        }
    }

    fn turn(blocks: Vec<Block>) -> Turn {
        Turn {
            format: FORMAT_VERSION,
            session_id: "sess".into(),
            cwd: None,
            workdir: "proj".into(),
            turn_uuid: "uuid".into(),
            parent_uuid: None,
            seq: 7,
            ts: "2026-01-01T00:00:00Z".into(),
            role: "assistant".into(),
            model: None,
            prompt_tokens: None,
            output_tokens: None,
            cache_read_tokens: None,
            cache_write_tokens: None,
            blocks,
            source_path: "/x.jsonl".into(),
            harness: "claude_code".into(),
        }
    }

    #[test]
    fn render_labels_tool_blocks() {
        assert_eq!(
            render("tool_use", r#"{"a":1}"#, &Some("Bash".into())),
            r#"[tool_use Bash] {"a":1}"#
        );
        assert_eq!(render("tool_use", "{}", &None), "[tool_use None] {}");
        assert_eq!(
            render("tool_result", "out", &Some("Read".into())),
            "[tool_result Read] out"
        );
        assert_eq!(render("tool_result", "out", &None), "[tool_result] out");
        assert_eq!(render("text", "hello", &None), "hello");
    }

    #[test]
    fn unrender_inverts_render() {
        for (block_type, text, tool_name) in [
            ("text", "hello", None),
            ("thinking", "check target triple", None),
            ("tool_use", r#"{"a":1}"#, Some("Bash")),
            ("tool_use", "{}", None),
            ("tool_use", "", Some("Bash")),
            ("tool_result", "out", Some("Read")),
            ("tool_result", "    1\tindented line", Some("Read")),
            ("tool_result", "out", None),
            ("tool_result", "", None),
        ] {
            let opt_name = tool_name.map(str::to_string);
            let rendered = render(block_type, text, &opt_name);
            assert_eq!(unrender(block_type, &rendered, tool_name), text);
        }
    }

    #[test]
    fn elides_inline_base64_payloads() {
        let text = r#"{"image_url":"data:image/png;base64,iVBORw0KGgoAAAANSUhEUg==","detail":"original"}"#;
        assert_eq!(
            elide_data_uris(text),
            r#"{"image_url":"data:image/png;base64,[elided]","detail":"original"}"#
        );
        assert_eq!(
            elide_data_uris("a data:image/gif;base64,R0lGOD b data:;base64,QUJD c"),
            "a data:image/gif;base64,[elided] b data:;base64,[elided] c"
        );
    }

    #[test]
    fn leaves_a_base64_mention_that_is_not_a_data_uri() {
        for text in [
            "encode it as ;base64,AAAA",
            "Content-Transfer-Encoding;base64,AAAA",
            "data: image/png;base64,AAAA",
            "metadata:image/png;base64,AAAA",
        ] {
            assert_eq!(elide_data_uris(text), text, "must not elide: {text}");
        }
    }

    #[test]
    fn split_keeps_short_text_whole() {
        assert_eq!(split("just a line"), vec!["just a line".to_string()]);
        assert!(split("   ").is_empty());
    }

    #[test]
    fn split_overlaps_long_text_within_max() {
        let text: String = (0..600).map(|i| format!("word{i} ")).collect();
        let pieces = split(&text);
        assert!(pieces.len() > 1, "long text should split");
        for p in &pieces {
            assert!(p.chars().count() <= MAX_CHARS, "piece exceeds MAX_CHARS");
        }
        // Consecutive pieces share the overlap region: the start of piece[1] (which
        // begins OVERLAP chars before piece[0] ended) appears inside piece[0].
        let head: String = pieces[1].chars().take(20).collect();
        assert!(pieces[0].contains(&head), "consecutive pieces should overlap");
    }

    /// A re-indexed turn dedups against the memory by id, so ids are frozen: a change to how one is
    /// derived would append every turn indexed again as new rows.
    #[test]
    fn chunk_ids_are_frozen() {
        let t = turn(vec![
            block("text", "a decision", None),
            block("tool_use", "{}", Some("Bash")),
        ]);
        let ids: Vec<String> = chunks_from_turns(std::slice::from_ref(&t), true)
            .into_iter()
            .map(|c| c.id)
            .collect();
        assert_eq!(ids, ["088ee3e13e4321bc", "4bbd19dac6de8612"]);
    }

    #[test]
    fn stitch_drops_overlap_once() {
        let overlap = "the quick brown fox jumps";
        let a = format!("HEAD {overlap}");
        let b = format!("{overlap} TAIL");
        assert_eq!(stitch(&a, &b), "HEAD the quick brown fox jumps TAIL");
    }

    #[test]
    fn stitch_does_not_over_merge_repetitive_text() {
        // Periodic text: a suffix of `a` matches a prefix of `b` at every multiple of the period, up
        // to all of it. The seam is bounded by OVERLAP, so the longest it takes is OVERLAP chars.
        let unit = "abcabcabc ";
        let a = unit.repeat(60);
        let b = unit.repeat(60);
        assert_eq!(stitch(&a, &b), format!("{a}{}", &b[OVERLAP..]));
    }

    #[test]
    fn stitch_no_overlap_concatenates() {
        assert_eq!(stitch("alpha", "beta"), "alphabeta");
    }

    #[test]
    fn reconstruct_inverts_split() {
        // A long block that splits into several overlapping pieces must reassemble to the original
        // (trimmed) text — so a scanner sees a secret split() had cut across chunk boundaries.
        let text: String = (0..600).map(|i| format!("word{i} ")).collect();
        let pieces = split(&text);
        assert!(pieces.len() > 1, "precondition: text must split");
        let refs: Vec<&str> = pieces.iter().map(String::as_str).collect();
        assert_eq!(reconstruct(&refs), text.trim());
    }

    #[test]
    fn reconstruct_handles_single_and_empty() {
        assert_eq!(reconstruct(&["whole block"]), "whole block");
        assert_eq!(reconstruct(&[]), "");
    }

    /// A transcript can log a turn again under its `turn_uuid` at a later position. Rows indexed
    /// before the indexer kept a block once hold both copies, under the same ids.
    #[test]
    fn reconstruct_blocks_keeps_a_relogged_turn_apart() {
        let long: String = (0..600).map(|i| format!("word{i} ")).collect();
        let first = turn(vec![block("text", &long, None)]);
        let mut again = turn(vec![block("text", &long, None)]);
        again.seq += 40;
        let chunks = chunks_from_turns(&[first, again], true);
        assert!(chunks.len() > 2, "precondition: the block splits");

        let blocks = reconstruct_blocks(&chunks);
        assert_eq!(blocks.len(), 2, "one block per copy");
        for (idxs, text) in &blocks {
            assert_eq!(text, long.trim());
            assert!(idxs.iter().all(|&i| chunks[i].seq == chunks[idxs[0]].seq));
        }
    }

    #[test]
    fn resplit_regenerates_ids_matching_a_fresh_chunking() {
        // Re-chunking a redacted block must yield exactly the ids/split_idx that chunks_from_turns
        // would produce for that text — so a scrub's delete-by-id + append stays coordinate-stable.
        let long: String = (0..600).map(|i| format!("word{i} ")).collect();
        let t = turn(vec![block("text", &long, None)]);
        let fresh = chunks_from_turns(std::slice::from_ref(&t), true);
        let template = fresh[0].clone();
        let rendered = render("text", &long, &None);
        let re = resplit(&template, &rendered, None);
        assert_eq!(re.len(), fresh.len());
        for (a, b) in re.iter().zip(&fresh) {
            assert_eq!(a.id, b.id);
            assert_eq!(a.split_idx, b.split_idx);
            assert_eq!(a.text, b.text);
        }
    }

    #[test]
    fn chunking_and_resplit_preserve_block_metadata() {
        let long: String = (0..600).map(|i| format!("word{i} ")).collect();
        let mut blk = block("tool_result", &long, Some("bash"));
        blk.tool_use_id = Some("call_9".into());
        blk.is_error = Some(true);
        let mut t = turn(vec![blk]);
        t.model = Some("Qwen/Qwen3.8-27B".into());
        t.cwd = Some("/home/me/llama.cpp".into());
        t.prompt_tokens = Some(159_166);
        t.output_tokens = Some(847);
        t.cache_read_tokens = Some(155_350);
        t.cache_write_tokens = Some(3_814);
        let fresh = chunks_from_turns(std::slice::from_ref(&t), true);
        let rendered = render("tool_result", &long, &Some("bash".into()));
        let re = resplit(&fresh[0], &rendered, Some("bash".into()));
        assert!(re.len() > 1);
        for c in fresh.iter().chain(&re) {
            assert_eq!(c.tool_use_id.as_deref(), Some("call_9"));
            assert_eq!(c.model.as_deref(), Some("Qwen/Qwen3.8-27B"));
            assert_eq!(c.is_error, Some(true));
            assert_eq!(c.cwd.as_deref(), Some("/home/me/llama.cpp"));
            assert_eq!(c.prompt_tokens, Some(159_166));
            assert_eq!(c.output_tokens, Some(847));
            assert_eq!(c.cache_read_tokens, Some(155_350));
            assert_eq!(c.cache_write_tokens, Some(3_814));
        }
    }

    #[test]
    fn block_idx_counts_dropped_thinking_blocks() {
        // text(0), thinking(1), text(2). With thinking excluded, the surviving text
        // blocks must keep block_idx 0 and 2 — dropping a block does not renumber.
        let t = turn(vec![
            block("text", "first", None),
            block("thinking", "secret", None),
            block("text", "third", None),
        ]);
        let with = chunks_from_turns(std::slice::from_ref(&t), true);
        assert_eq!(with.len(), 3);
        assert_eq!(with.iter().map(|c| c.block_idx).collect::<Vec<_>>(), vec![0, 1, 2]);

        let without = chunks_from_turns(std::slice::from_ref(&t), false);
        assert_eq!(without.len(), 2);
        assert_eq!(without.iter().map(|c| c.block_idx).collect::<Vec<_>>(), vec![0, 2]);
        assert!(without.iter().all(|c| c.block_type != "thinking"));
    }

    #[test]
    fn tier_of_block_maps_and_orders() {
        assert_eq!(Tier::of_block("text"), Tier::Text);
        assert_eq!(Tier::of_block("thinking"), Tier::Text);
        assert_eq!(Tier::of_block("tool_use"), Tier::ToolUse);
        assert_eq!(Tier::of_block("tool_result"), Tier::ToolResult);
        assert_eq!(Tier::of_block("mystery"), Tier::Text); // unknown folds into L1, never dropped
        assert!(Tier::Text < Tier::ToolUse && Tier::ToolUse < Tier::ToolResult);
    }

    const PORTUGUESE: &str = "Precisamos decidir se o atalho apaga o caractere à frente do cursor no campo de texto.";

    #[test]
    fn language_reads_the_prose_of_user_and_assistant_text() {
        assert_eq!(language("user", "text", 0, PORTUGUESE), Some("por"));
        let chinese = "部署失败以后，我们决定先回滚到上一个版本，再排查配置问题。";
        assert_eq!(language("assistant", "text", 0, chinese), Some("cmn"));
        let english = "We decided to roll back the deploy first, then look into the configuration drift.\n\
                       ```sh\ngit revert HEAD\n```";
        assert_eq!(language("assistant", "text", 0, english), Some("eng"));
    }

    #[test]
    fn language_skips_what_is_not_prose() {
        for (role, block_type, split_idx) in [
            ("assistant", "thinking", 0),
            ("assistant", "tool_use", 0),
            ("user", "tool_result", 0),
            ("system", "text", 0),
            ("user", "text", 1),
        ] {
            assert_eq!(
                language(role, block_type, split_idx, PORTUGUESE),
                None,
                "{role} {block_type} {split_idx}"
            );
        }
        let reminder = format!("<system-reminder>{PORTUGUESE}</system-reminder>");
        assert_eq!(language("user", "text", 0, &reminder), None);
        assert_eq!(language("assistant", "text", 0, "```rust\nfn main() {}\n```"), None);
        assert_eq!(language("user", "text", 0, "ok"), None);
    }
}

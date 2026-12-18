//! Parser for tag-delimited reasoning blocks in model output.
//!
//! Models like DeepSeek R1, QwQ, SmolLM3, and Gemma 4 use tag pairs to wrap
//! chain-of-thought reasoning content. This module provides a single parameterized
//! parser (`TagReasoningContext`) that handles different tag formats:
//!
//! - **Think tags**: `<think>...</think>` (DeepSeek R1, QwQ, SmolLM3)
//! - **Channel tags**: `<|channel>thought\n...<channel|>` (Gemma 4)
//!
//! ## Behavior
//! - Content before the open tag goes to `content`
//! - Content inside the tag pair goes to `reasoning_content`
//! - Content after the close tag goes to `content`
//! - Multiple blocks are concatenated
//! - At EOS, treat unclosed blocks as reasoning

pub const THINK_OPEN_TAG: &str = "<think>";
pub const THINK_CLOSE_TAG: &str = "</think>";

/// Default percentage of `max_tokens` allocated to the `<think>...</think>` block before
/// forcing a graceful `</think>` close so the model always has room to emit its final answer.
pub const DEFAULT_THINK_BUDGET_RATIO_PCT: usize = 85;

/// Whether the engine-level 85% think-budget guard is enabled when `max_len` is set on a
/// `<think>`-tag model. Defaults to `true`; opt out via `ENGINE_ZEN7_THINK_BUDGET_GUARD=0`.
pub fn think_budget_guard_enabled() -> bool {
    std::env::var("ENGINE_ZEN7_THINK_BUDGET_GUARD")
        .ok()
        .map(|v| {
            !matches!(
                v.trim().to_ascii_lowercase().as_str(),
                "0" | "false" | "no" | "off"
            )
        })
        .unwrap_or(true)
}

/// The sentence written before `</think>` when the thinking budget runs out.
pub const THINKING_CLOSE_LEAD: &str = "\n\nConsidering the limited time by the user, I have to give the solution based on the thinking directly now.\n";

/// The tokens that close a think block when its budget runs out: the lead
/// sentence, `</think>`, and a blank line, each tokenized with no special tokens added. `None` when
/// the tokenizer has no single `</think>` token.
pub fn thinking_close(tokenizer: &tokenizers::Tokenizer) -> anyhow::Result<Option<Vec<u32>>> {
    let Some(end) = tokenizer.token_to_id(THINK_CLOSE_TAG) else {
        return Ok(None);
    };
    let encode = |text: &str| -> anyhow::Result<Vec<u32>> {
        let encoding = tokenizer
            .encode_fast(text, false)
            .map_err(anyhow::Error::msg)?;
        Ok(encoding.get_ids().to_vec())
    };
    let mut close = encode(THINKING_CLOSE_LEAD)?;
    close.push(end);
    close.extend(encode("\n\n")?);
    Ok(Some(close))
}

/// Minimal graceful close sequence (`</think>\n\n`) used when `max_len` is too tight to fit
/// [`THINKING_CLOSE_LEAD`] while still leaving answer tokens.
pub fn thinking_close_compact(
    tokenizer: &tokenizers::Tokenizer,
) -> anyhow::Result<Option<Vec<u32>>> {
    let Some(end) = tokenizer.token_to_id(THINK_CLOSE_TAG) else {
        return Ok(None);
    };
    let encoding = tokenizer
        .encode_fast("\n\n", false)
        .map_err(anyhow::Error::msg)?;
    let mut close = Vec::with_capacity(1 + encoding.get_ids().len());
    close.push(end);
    close.extend_from_slice(encoding.get_ids());
    Ok(Some(close))
}

/// Choose the graceful close sequence for `max_len`: prefers the full [`thinking_close`] lead,
/// falling back to [`thinking_close_compact`] when `max_len` is too tight to leave answer room.
pub fn thinking_close_for_max_len(
    tokenizer: &tokenizers::Tokenizer,
    max_len: Option<usize>,
) -> anyhow::Result<Option<Vec<u32>>> {
    let Some(full) = thinking_close(tokenizer)? else {
        return Ok(None);
    };
    if let Some(limit) = max_len {
        if limit <= full.len().saturating_add(8) {
            return thinking_close_compact(tokenizer);
        }
    }
    Ok(Some(full))
}

/// Default 85% think-block token budget for a given `max_len` and `close_len`, guaranteed to
/// leave room for both the forced `</think>` close sequence and final answer tokens.
pub fn default_thinking_budget(max_len: usize, close_len: usize) -> usize {
    if max_len == 0 {
        return 0;
    }
    let eighty_five_pct = max_len.saturating_mul(DEFAULT_THINK_BUDGET_RATIO_PCT) / 100;
    let max_before_close = max_len.saturating_sub(close_len.saturating_add(1));
    eighty_five_pct.min(max_before_close)
}

/// Clamp an explicit thinking budget so `budget + close_len < max_len` always holds, ensuring
/// `</think>` completes before hitting `max_len` and never truncates mid-close with empty content.
pub fn clamp_thinking_budget(budget: usize, max_len: usize, close_len: usize) -> usize {
    if budget == 0 || max_len == 0 {
        return 0;
    }
    let max_before_close = max_len.saturating_sub(close_len.saturating_add(1));
    budget.min(max_before_close)
}

/// Resolve the effective thinking budget for a sequence given optional explicit budget, `max_len`,
/// and close-sequence token length.
pub fn resolve_effective_thinking_budget(
    explicit_budget: Option<usize>,
    max_len: Option<usize>,
    close_len: usize,
    guard_enabled: bool,
) -> Option<usize> {
    match (explicit_budget, max_len) {
        (Some(explicit), Some(limit)) if guard_enabled => {
            Some(clamp_thinking_budget(explicit, limit, close_len))
        }
        (Some(explicit), _) => Some(explicit),
        (None, Some(limit)) if guard_enabled && limit > close_len => {
            Some(default_thinking_budget(limit, close_len))
        }
        (None, _) => None,
    }
}

/// The bare channel token (used for template detection).
pub const CHANNEL_OPEN_TOKEN: &str = "<|channel>";
pub const CHANNEL_CLOSE_TOKEN: &str = "<channel|>";

/// Channel open delimiter — just the bare token, since `thought\n` is optional
/// per the model's `x-regex`: `<\|channel\>(?:thought\n)?(.+?)<channel\|>`.
pub const CHANNEL_OPEN_TAG: &str = "<|channel>";
/// Channel close delimiter (same as `CHANNEL_CLOSE_TOKEN`).
pub const CHANNEL_CLOSE_TAG: &str = "<channel|>";

/// Context for tracking tag-delimited reasoning parsing state within a sequence.
///
/// This provides incremental parsing of token streams containing reasoning tags,
/// with delta extraction for streaming responses. The open/close tag pair is
/// configurable, enabling reuse for both `<think>` tags and Gemma 4 channel tags.
pub struct TagReasoningContext {
    open_tag: String,
    close_tag: String,
    implicit_leading_reasoning_prefix: Option<String>,
    allow_implicit_leading_reasoning_prefix: bool,
    /// Optional prefix to strip from the start of each reasoning block
    /// (e.g., `"thought\n"` for Gemma 4 where it's optional per x-regex).
    reasoning_strip_prefix: Option<String>,
    /// Whether we still need to strip the reasoning prefix for the current block.
    pending_strip: bool,
    /// Accumulated final content (outside reasoning blocks)
    accumulated_content: String,
    /// Accumulated reasoning content (inside reasoning blocks)
    accumulated_reasoning: String,
    /// Whether we're currently inside a reasoning block
    in_think_block: bool,
    /// Buffer for handling partial tags split across token boundaries
    buffer: String,
    /// Length of content that has been sent (for delta tracking)
    sent_content_len: usize,
    /// Length of reasoning that has been sent (for delta tracking)
    sent_reasoning_len: usize,
    /// Buffer for handling incomplete UTF-8 byte sequences across token boundaries
    utf8_buffer: Vec<u8>,
}

impl TagReasoningContext {
    /// Create a new TagReasoningContext with default think tags.
    pub fn new() -> Self {
        Self::new_think_tags()
    }

    /// Create a TagReasoningContext for `<think>...</think>` tags.
    pub fn new_think_tags() -> Self {
        Self::with_tags(THINK_OPEN_TAG, THINK_CLOSE_TAG)
    }

    /// Create a TagReasoningContext for Gemma 4 channel tags.
    ///
    /// The open tag is `<|channel>` (bare token). The optional `thought\n`
    /// prefix that may follow is stripped from reasoning content, matching
    /// the model's `x-regex`: `<\|channel\>(?:thought\n)?(.+?)<channel\|>`.
    pub fn new_gemma_channel() -> Self {
        let mut ctx = Self::with_tags(CHANNEL_OPEN_TAG, CHANNEL_CLOSE_TAG);
        ctx.reasoning_strip_prefix = Some("thought\n".to_string());
        ctx
    }

    /// Create a Gemma 4 channel parser that also accepts a leading bare
    /// `thought\n` prefix before the first `<channel|>`.
    pub fn new_gemma_channel_with_implicit_thinking() -> Self {
        let mut ctx = Self::new_gemma_channel();
        ctx.implicit_leading_reasoning_prefix = Some("thought\n".to_string());
        ctx.allow_implicit_leading_reasoning_prefix = true;
        ctx
    }

    /// Create a TagReasoningContext that starts inside a think block.
    ///
    /// Use this when the chat template hardcodes `<think>` in the generation prompt,
    /// so the model's output starts inside the think block without an opening tag.
    pub fn new_in_think_block() -> Self {
        let mut ctx = Self::new_think_tags();
        ctx.in_think_block = true;
        ctx
    }

    fn with_tags(open: &str, close: &str) -> Self {
        Self {
            open_tag: open.to_string(),
            close_tag: close.to_string(),
            implicit_leading_reasoning_prefix: None,
            allow_implicit_leading_reasoning_prefix: false,
            reasoning_strip_prefix: None,
            pending_strip: false,
            accumulated_content: String::new(),
            accumulated_reasoning: String::new(),
            in_think_block: false,
            buffer: String::new(),
            sent_content_len: 0,
            sent_reasoning_len: 0,
            utf8_buffer: Vec::new(),
        }
    }

    /// Process incremental bytes from the model output.
    ///
    /// This method handles bytes that may contain incomplete UTF-8 sequences
    /// (e.g., multi-byte characters like emojis split across token boundaries).
    pub fn process_bytes(&mut self, bytes: &[u8]) {
        // Combine with any leftover bytes from previous calls
        self.utf8_buffer.extend_from_slice(bytes);

        // Take ownership of buffer to avoid borrow issues
        let buffer = std::mem::take(&mut self.utf8_buffer);

        // Find the longest valid UTF-8 prefix
        let valid_up_to = match std::str::from_utf8(&buffer) {
            Ok(s) => {
                // All bytes are valid UTF-8
                self.process_text(s);
                return;
            }
            Err(e) => e.valid_up_to(),
        };

        // Process the valid portion
        if valid_up_to > 0 {
            // Safety: we just verified this portion is valid UTF-8
            let valid_str = unsafe { std::str::from_utf8_unchecked(&buffer[..valid_up_to]) };
            self.process_text(valid_str);
        }

        // Keep the incomplete bytes for next time
        self.utf8_buffer = buffer[valid_up_to..].to_vec();
    }

    /// Process incremental text from the model output.
    ///
    /// This method handles text that may contain partial tags split across
    /// token boundaries by buffering potentially incomplete tags.
    pub fn process_text(&mut self, text: &str) {
        // Add new text to buffer
        self.buffer.push_str(text);

        // Process the buffer, looking for complete tags
        loop {
            if self.in_think_block {
                // Strip optional prefix (e.g., "thought\n") at the start of a
                // reasoning block. Handles the case where the prefix arrives
                // across multiple process_text() calls.
                if self.pending_strip {
                    if let Some(ref prefix) = self.reasoning_strip_prefix {
                        if self.buffer.starts_with(prefix.as_str()) {
                            self.buffer = self.buffer[prefix.len()..].to_string();
                            self.pending_strip = false;
                        } else if prefix.starts_with(&self.buffer) {
                            // Buffer is a prefix of the strip-prefix — wait for more
                            break;
                        } else {
                            // Buffer doesn't match — no prefix to strip
                            self.pending_strip = false;
                        }
                    }
                }

                // Looking for close tag
                if let Some(end_pos) = self.buffer.find(&*self.close_tag) {
                    // Found closing tag - extract reasoning content before it
                    let reasoning = self.buffer[..end_pos].to_string();
                    self.accumulated_reasoning.push_str(&reasoning);
                    self.in_think_block = false;
                    // Remove processed part including the tag
                    let new_start = end_pos + self.close_tag.len();
                    self.buffer = self.buffer[new_start..].to_string();
                } else {
                    // No complete closing tag found
                    // Check if buffer might contain a partial closing tag at the end
                    let partial_len = self.potential_partial_tag_len_for(&self.close_tag);
                    if partial_len > 0 {
                        // Keep the potential partial tag in buffer, process the rest
                        let safe_len = self.buffer.len() - partial_len;
                        if safe_len > 0 {
                            let reasoning = self.buffer[..safe_len].to_string();
                            self.accumulated_reasoning.push_str(&reasoning);
                            self.buffer = self.buffer[safe_len..].to_string();
                        }
                    } else {
                        // No partial tag, process all content
                        let buf = std::mem::take(&mut self.buffer);
                        self.accumulated_reasoning.push_str(&buf);
                    }
                    break;
                }
            } else {
                if self.allow_implicit_leading_reasoning_prefix
                    && self.accumulated_content.is_empty()
                {
                    if let Some(prefix) = &self.implicit_leading_reasoning_prefix {
                        if self.buffer.starts_with(prefix) {
                            self.in_think_block = true;
                            self.allow_implicit_leading_reasoning_prefix = false;
                            self.buffer = self.buffer[prefix.len()..].to_string();
                            continue;
                        }

                        if prefix.starts_with(&self.buffer) {
                            break;
                        }

                        self.allow_implicit_leading_reasoning_prefix = false;
                    }
                }

                // Looking for open tag
                if let Some(start_pos) = self.buffer.find(&*self.open_tag) {
                    // Found opening tag - extract content before it
                    let content = self.buffer[..start_pos].to_string();
                    self.accumulated_content.push_str(&content);
                    self.in_think_block = true;
                    // Remove processed part including the tag
                    let new_start = start_pos + self.open_tag.len();
                    self.buffer = self.buffer[new_start..].to_string();
                    // Mark that we need to strip the optional prefix (e.g., "thought\n")
                    if self.reasoning_strip_prefix.is_some() {
                        self.pending_strip = true;
                    }
                } else {
                    // No complete opening tag found
                    // Check if buffer might contain a partial opening tag at the end
                    let partial_len = self.potential_partial_tag_len_for(&self.open_tag);
                    if partial_len > 0 {
                        // Keep the potential partial tag in buffer, process the rest
                        let safe_len = self.buffer.len() - partial_len;
                        if safe_len > 0 {
                            let content = self.buffer[..safe_len].to_string();
                            self.accumulated_content.push_str(&content);
                            self.buffer = self.buffer[safe_len..].to_string();
                        }
                    } else {
                        // No partial tag, process all content
                        let buf = std::mem::take(&mut self.buffer);
                        self.accumulated_content.push_str(&buf);
                    }
                    break;
                }
            }
        }
    }

    /// Check how many characters at the end of the buffer could be the start of a tag.
    ///
    /// Returns the length of the potential partial tag, or 0 if none.
    fn potential_partial_tag_len_for(&self, tag: &str) -> usize {
        let buffer_bytes = self.buffer.as_bytes();
        let tag_bytes = tag.as_bytes();

        // Check each possible suffix of the buffer
        for suffix_len in 1..=tag.len().min(self.buffer.len()) {
            let suffix_start = self.buffer.len() - suffix_len;
            let suffix = &buffer_bytes[suffix_start..];
            let tag_prefix = &tag_bytes[..suffix_len];

            if suffix == tag_prefix {
                return suffix_len;
            }
        }
        0
    }

    /// Get the content delta since the last call.
    ///
    /// Returns new content that hasn't been sent yet, or None if no new content.
    pub fn get_content_delta(&mut self) -> Option<String> {
        if self.accumulated_content.len() > self.sent_content_len {
            let delta = self.accumulated_content[self.sent_content_len..].to_string();
            self.sent_content_len = self.accumulated_content.len();
            if delta.is_empty() {
                None
            } else {
                Some(delta)
            }
        } else {
            None
        }
    }

    /// Get the reasoning delta since the last call.
    ///
    /// Returns new reasoning content that hasn't been sent yet, or None if no new content.
    pub fn get_reasoning_delta(&mut self) -> Option<String> {
        if self.accumulated_reasoning.len() > self.sent_reasoning_len {
            let delta = self.accumulated_reasoning[self.sent_reasoning_len..].to_string();
            self.sent_reasoning_len = self.accumulated_reasoning.len();
            if delta.is_empty() {
                None
            } else {
                Some(delta)
            }
        } else {
            None
        }
    }

    /// Get the accumulated content (outside reasoning blocks).
    ///
    /// Returns None if no content has been accumulated.
    pub fn content(&self) -> Option<String> {
        if self.accumulated_content.is_empty() {
            None
        } else {
            Some(self.accumulated_content.clone())
        }
    }

    /// Get the accumulated reasoning content (inside reasoning blocks).
    ///
    /// Returns None if no reasoning content has been accumulated.
    pub fn reasoning_content(&self) -> Option<String> {
        if self.accumulated_reasoning.is_empty() {
            None
        } else {
            Some(self.accumulated_reasoning.clone())
        }
    }

    /// Finalize parsing at end of stream.
    ///
    /// If there's an unclosed reasoning block, treat any remaining buffer
    /// content as reasoning. Otherwise, treat it as content.
    pub fn finalize(&mut self) {
        // First, flush any remaining UTF-8 bytes with replacement characters
        if !self.utf8_buffer.is_empty() {
            let text = String::from_utf8_lossy(&self.utf8_buffer);
            self.buffer.push_str(&text);
            self.utf8_buffer.clear();
        }

        if !self.buffer.is_empty() {
            if self.in_think_block {
                // Unclosed reasoning block - remaining buffer is reasoning
                self.accumulated_reasoning.push_str(&self.buffer);
            } else {
                // Not in reasoning block - remaining buffer is content
                self.accumulated_content.push_str(&self.buffer);
            }
            self.buffer.clear();
        }
    }

    /// Check if currently inside a reasoning block
    pub fn is_in_think_block(&self) -> bool {
        self.in_think_block
    }
}

impl Default for TagReasoningContext {
    fn default() -> Self {
        Self::new_think_tags()
    }
}

impl super::ReasoningParser for TagReasoningContext {
    fn process_bytes(&mut self, bytes: &[u8]) {
        Self::process_bytes(self, bytes);
    }

    fn finalize(&mut self) {
        Self::finalize(self);
    }

    fn get_content_delta(&mut self) -> Option<String> {
        Self::get_content_delta(self)
    }

    fn get_reasoning_delta(&mut self) -> Option<String> {
        Self::get_reasoning_delta(self)
    }

    fn content(&self) -> Option<String> {
        Self::content(self)
    }

    fn reasoning_content(&self) -> Option<String> {
        Self::reasoning_content(self)
    }

    fn in_reasoning(&self) -> bool {
        self.in_think_block
    }
}

/// Check if a chat template uses `<think>...</think>` tags.
///
/// Returns true if the template contains both `<think>` and `</think>` markers.
pub fn is_think_tag_template(template: &str) -> bool {
    template.contains(THINK_OPEN_TAG) && template.contains(THINK_CLOSE_TAG)
}

/// Check if a chat template uses Gemma 4 channel tags.
///
/// Returns true if the template contains both `<|channel>` and `<channel|>` markers.
pub fn is_channel_tag_template(template: &str) -> bool {
    template.contains(CHANNEL_OPEN_TOKEN) && template.contains(CHANNEL_CLOSE_TOKEN)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn word_tokenizer(close_tag: bool) -> tokenizers::Tokenizer {
        let mut json = serde_json::json!({
            "version": "1.0",
            "model": {
                "type": "WordLevel",
                "vocab": {"<unk>": 0, THINKING_CLOSE_LEAD: 1, "\n\n": 2},
                "unk_token": "<unk>"
            },
            "added_tokens": []
        });
        if close_tag {
            json["added_tokens"] = serde_json::json!([{
                "id": 3, "content": THINK_CLOSE_TAG, "single_word": false, "lstrip": false,
                "rstrip": false, "normalized": false, "special": false
            }]);
        }
        json.to_string().parse().unwrap()
    }

    #[test]
    fn thinking_close_is_the_lead_then_the_close_tag_then_a_blank_line() {
        assert_eq!(
            thinking_close(&word_tokenizer(true)).unwrap(),
            Some(vec![1, 3, 2])
        );
        assert_eq!(thinking_close(&word_tokenizer(false)).unwrap(), None);
        assert_eq!(
            thinking_close_compact(&word_tokenizer(true)).unwrap(),
            Some(vec![3, 2])
        );
        assert_eq!(
            thinking_close_for_max_len(&word_tokenizer(true), Some(64)).unwrap(),
            Some(vec![1, 3, 2])
        );
        assert_eq!(
            thinking_close_for_max_len(&word_tokenizer(true), Some(8)).unwrap(),
            Some(vec![3, 2])
        );
    }

    #[test]
    fn think_budget_85_percent_guard_always_leaves_close_and_answer_room() {
        // Large STEM budgets: exact 85% ceiling leaving 15% for </think> + final answer.
        assert_eq!(default_thinking_budget(8192, 22), 6963);
        assert_eq!(default_thinking_budget(4096, 22), 3481);
        assert_eq!(default_thinking_budget(2048, 22), 1740);
        // Tight budgets: never overflows max_len mid-close; budget + close_len < max_len.
        let tight = default_thinking_budget(64, 22);
        assert_eq!(tight, 41);
        assert!(tight + 22 < 64);
        // Explicit budget near max_len gets clamped so </think> always finishes before max_len.
        assert_eq!(
            resolve_effective_thinking_budget(Some(100), Some(100), 22, true),
            Some(77)
        );
        assert_eq!(
            resolve_effective_thinking_budget(None, Some(4096), 22, true),
            Some(3481)
        );
        assert_eq!(
            resolve_effective_thinking_budget(None, Some(4096), 22, false),
            None
        );
    }

    #[test]
    fn in_reasoning_follows_the_think_block() {
        use crate::reasoning_parsers::ReasoningParser;
        let mut ctx = TagReasoningContext::new_in_think_block();
        assert!(ctx.in_reasoning());
        ctx.process_text("plan</th");
        assert!(ctx.in_reasoning());
        ctx.process_text("ink>answer");
        assert!(!ctx.in_reasoning());
        let mut ctx = TagReasoningContext::new_think_tags();
        assert!(!ctx.in_reasoning());
        ctx.process_text("<think>");
        assert!(ctx.in_reasoning());
    }

    // === Think Tag Tests ===

    #[test]
    fn test_simple_think_block() {
        let mut ctx = TagReasoningContext::new();
        ctx.process_text("<think>reasoning here</think>final content");
        ctx.finalize();

        assert_eq!(ctx.reasoning_content(), Some("reasoning here".to_string()));
        assert_eq!(ctx.content(), Some("final content".to_string()));
    }

    #[test]
    fn test_content_before_think() {
        let mut ctx = TagReasoningContext::new();
        ctx.process_text("prefix content<think>reasoning</think>suffix");
        ctx.finalize();

        assert_eq!(ctx.reasoning_content(), Some("reasoning".to_string()));
        assert_eq!(ctx.content(), Some("prefix contentsuffix".to_string()));
    }

    #[test]
    fn test_multiple_think_blocks() {
        let mut ctx = TagReasoningContext::new();
        ctx.process_text("<think>first</think>content<think>second</think>more");
        ctx.finalize();

        assert_eq!(ctx.reasoning_content(), Some("firstsecond".to_string()));
        assert_eq!(ctx.content(), Some("contentmore".to_string()));
    }

    #[test]
    fn test_incremental_parsing() {
        let mut ctx = TagReasoningContext::new();

        // Simulate tokens arriving one at a time
        ctx.process_text("<th");
        ctx.process_text("ink>");
        ctx.process_text("reas");
        ctx.process_text("oning");
        ctx.process_text("</th");
        ctx.process_text("ink>");
        ctx.process_text("final");
        ctx.finalize();

        assert_eq!(ctx.reasoning_content(), Some("reasoning".to_string()));
        assert_eq!(ctx.content(), Some("final".to_string()));
    }

    #[test]
    fn test_unclosed_think_block() {
        let mut ctx = TagReasoningContext::new();
        ctx.process_text("<think>reasoning without closing tag");
        ctx.finalize();

        assert_eq!(
            ctx.reasoning_content(),
            Some("reasoning without closing tag".to_string())
        );
        assert_eq!(ctx.content(), None);
    }

    #[test]
    fn test_no_think_blocks() {
        let mut ctx = TagReasoningContext::new();
        ctx.process_text("just regular content");
        ctx.finalize();

        assert_eq!(ctx.reasoning_content(), None);
        assert_eq!(ctx.content(), Some("just regular content".to_string()));
    }

    #[test]
    fn test_delta_tracking() {
        let mut ctx = TagReasoningContext::new();

        ctx.process_text("content1");
        assert_eq!(ctx.get_content_delta(), Some("content1".to_string()));
        assert_eq!(ctx.get_content_delta(), None); // Already sent

        ctx.process_text("content2");
        assert_eq!(ctx.get_content_delta(), Some("content2".to_string()));

        ctx.process_text("<think>reasoning");
        assert_eq!(ctx.get_reasoning_delta(), Some("reasoning".to_string()));
    }

    #[test]
    fn test_partial_tag_at_boundary() {
        let mut ctx = TagReasoningContext::new();

        // Tag split across multiple tokens
        ctx.process_text("content<");
        // The '<' should be buffered, not yet added to content
        ctx.process_text("think>reasoning</think>done");
        ctx.finalize();

        assert_eq!(ctx.reasoning_content(), Some("reasoning".to_string()));
        assert_eq!(ctx.content(), Some("contentdone".to_string()));
    }

    #[test]
    fn test_is_think_tag_template() {
        assert!(is_think_tag_template(
            "template with <think>content</think>"
        ));
        assert!(!is_think_tag_template("template without tags"));
        assert!(!is_think_tag_template("template with only <think>"));
        assert!(!is_think_tag_template("template with only </think>"));
    }

    #[test]
    fn test_empty_think_block() {
        let mut ctx = TagReasoningContext::new();
        ctx.process_text("<think></think>content");
        ctx.finalize();

        // Empty reasoning block results in empty string, which returns None
        assert_eq!(ctx.reasoning_content(), None);
        assert_eq!(ctx.content(), Some("content".to_string()));
    }

    #[test]
    fn test_nested_angle_brackets() {
        let mut ctx = TagReasoningContext::new();
        ctx.process_text("<think>some <xml> tags inside</think>final");
        ctx.finalize();

        assert_eq!(
            ctx.reasoning_content(),
            Some("some <xml> tags inside".to_string())
        );
        assert_eq!(ctx.content(), Some("final".to_string()));
    }

    #[test]
    fn test_emoji_in_content() {
        let mut ctx = TagReasoningContext::new();
        ctx.process_text("Hello \u{1f600} world");
        ctx.finalize();

        assert_eq!(ctx.content(), Some("Hello \u{1f600} world".to_string()));
    }

    #[test]
    fn test_emoji_split_across_bytes() {
        let mut ctx = TagReasoningContext::new();
        // Emoji is encoded as bytes: [0xF0, 0x9F, 0x98, 0x80]
        // Simulate it being split across multiple token boundaries
        ctx.process_bytes(b"Hi ");
        ctx.process_bytes(&[0xF0, 0x9F]); // First half of emoji
        ctx.process_bytes(&[0x98, 0x80]); // Second half of emoji
        ctx.process_bytes(b" there");
        ctx.finalize();

        assert_eq!(ctx.content(), Some("Hi \u{1f600} there".to_string()));
    }

    #[test]
    fn test_emoji_in_think_block() {
        let mut ctx = TagReasoningContext::new();
        ctx.process_text("<think>thinking \u{1f914} hard</think>result \u{2728}");
        ctx.finalize();

        assert_eq!(
            ctx.reasoning_content(),
            Some("thinking \u{1f914} hard".to_string())
        );
        assert_eq!(ctx.content(), Some("result \u{2728}".to_string()));
    }

    #[test]
    fn test_emoji_split_across_think_boundary() {
        let mut ctx = TagReasoningContext::new();
        // Emoji at the boundary of think tag
        ctx.process_bytes(b"<think>reason");
        ctx.process_bytes(&[0xF0, 0x9F]); // First half
        ctx.process_bytes(&[0x98, 0x80]); // Second half
        ctx.process_bytes(b"</think>done");
        ctx.finalize();

        assert_eq!(ctx.reasoning_content(), Some("reason\u{1f600}".to_string()));
        assert_eq!(ctx.content(), Some("done".to_string()));
    }

    #[test]
    fn test_multibyte_characters_incremental() {
        let mut ctx = TagReasoningContext::new();
        // Test with various multi-byte characters
        // is 3 bytes: [0xE4, 0xB8, 0xAD]
        ctx.process_bytes(&[0xE4]);
        ctx.process_bytes(&[0xB8]);
        ctx.process_bytes(&[0xAD]);
        ctx.process_bytes(b" text");
        ctx.finalize();

        assert_eq!(ctx.content(), Some("\u{4e2d} text".to_string()));
    }

    #[test]
    fn test_new_in_think_block() {
        // Simulate when chat template hardcodes <think> in generation prompt
        // Model output starts inside think block without opening tag
        let mut ctx = TagReasoningContext::new_in_think_block();
        ctx.process_text("reasoning here</think>final content");
        ctx.finalize();

        assert_eq!(ctx.reasoning_content(), Some("reasoning here".to_string()));
        assert_eq!(ctx.content(), Some("final content".to_string()));
    }

    #[test]
    fn test_new_in_think_block_unclosed() {
        // Model output inside think block that never closes
        let mut ctx = TagReasoningContext::new_in_think_block();
        ctx.process_text("reasoning without closing tag");
        ctx.finalize();

        assert_eq!(
            ctx.reasoning_content(),
            Some("reasoning without closing tag".to_string())
        );
        assert_eq!(ctx.content(), None);
    }

    // === Gemma Channel Tag Tests ===

    #[test]
    fn test_simple_channel_block() {
        let mut ctx = TagReasoningContext::new_gemma_channel();
        ctx.process_text("<|channel>thought\nreasoning here<channel|>final content");
        ctx.finalize();

        assert_eq!(ctx.reasoning_content(), Some("reasoning here".to_string()));
        assert_eq!(ctx.content(), Some("final content".to_string()));
    }

    #[test]
    fn test_no_channel_blocks() {
        let mut ctx = TagReasoningContext::new_gemma_channel();
        ctx.process_text("just regular content");
        ctx.finalize();

        assert_eq!(ctx.reasoning_content(), None);
        assert_eq!(ctx.content(), Some("just regular content".to_string()));
    }

    #[test]
    fn test_multiple_channel_blocks() {
        let mut ctx = TagReasoningContext::new_gemma_channel();
        ctx.process_text(
            "<|channel>thought\nfirst<channel|>content<|channel>thought\nsecond<channel|>more",
        );
        ctx.finalize();

        assert_eq!(ctx.reasoning_content(), Some("firstsecond".to_string()));
        assert_eq!(ctx.content(), Some("contentmore".to_string()));
    }

    #[test]
    fn test_channel_incremental_parsing() {
        let mut ctx = TagReasoningContext::new_gemma_channel();

        // Simulate tokens arriving one at a time
        ctx.process_text("<|chan");
        ctx.process_text("nel>thought\n");
        ctx.process_text("reas");
        ctx.process_text("oning");
        ctx.process_text("<chan");
        ctx.process_text("nel|>");
        ctx.process_text("final");
        ctx.finalize();

        assert_eq!(ctx.reasoning_content(), Some("reasoning".to_string()));
        assert_eq!(ctx.content(), Some("final".to_string()));
    }

    #[test]
    fn test_unclosed_channel_block() {
        let mut ctx = TagReasoningContext::new_gemma_channel();
        ctx.process_text("<|channel>thought\nreasoning without closing tag");
        ctx.finalize();

        assert_eq!(
            ctx.reasoning_content(),
            Some("reasoning without closing tag".to_string())
        );
        assert_eq!(ctx.content(), None);
    }

    #[test]
    fn test_empty_channel_block() {
        let mut ctx = TagReasoningContext::new_gemma_channel();
        ctx.process_text("<|channel>thought\n<channel|>content");
        ctx.finalize();

        assert_eq!(ctx.reasoning_content(), None);
        assert_eq!(ctx.content(), Some("content".to_string()));
    }

    #[test]
    fn test_content_before_channel() {
        let mut ctx = TagReasoningContext::new_gemma_channel();
        ctx.process_text("prefix<|channel>thought\nreasoning<channel|>suffix");
        ctx.finalize();

        assert_eq!(ctx.reasoning_content(), Some("reasoning".to_string()));
        assert_eq!(ctx.content(), Some("prefixsuffix".to_string()));
    }

    #[test]
    fn test_channel_delta_tracking() {
        let mut ctx = TagReasoningContext::new_gemma_channel();

        ctx.process_text("content1");
        assert_eq!(ctx.get_content_delta(), Some("content1".to_string()));
        assert_eq!(ctx.get_content_delta(), None); // Already sent

        ctx.process_text("content2");
        assert_eq!(ctx.get_content_delta(), Some("content2".to_string()));

        ctx.process_text("<|channel>thought\nreasoning");
        assert_eq!(ctx.get_reasoning_delta(), Some("reasoning".to_string()));
        assert_eq!(ctx.get_reasoning_delta(), None); // Already sent

        ctx.process_text(" more reasoning");
        assert_eq!(
            ctx.get_reasoning_delta(),
            Some(" more reasoning".to_string())
        );
    }

    #[test]
    fn test_partial_open_tag_at_boundary() {
        let mut ctx = TagReasoningContext::new_gemma_channel();

        // Tag split across multiple tokens
        ctx.process_text("content<|");
        // The '<|' should be buffered, not yet added to content
        ctx.process_text("channel>thought\nreasoning<channel|>done");
        ctx.finalize();

        assert_eq!(ctx.reasoning_content(), Some("reasoning".to_string()));
        assert_eq!(ctx.content(), Some("contentdone".to_string()));
    }

    #[test]
    fn test_partial_close_tag_at_boundary() {
        let mut ctx = TagReasoningContext::new_gemma_channel();

        ctx.process_text("<|channel>thought\nreasoning<chan");
        ctx.process_text("nel|>done");
        ctx.finalize();

        assert_eq!(ctx.reasoning_content(), Some("reasoning".to_string()));
        assert_eq!(ctx.content(), Some("done".to_string()));
    }

    #[test]
    fn test_channel_emoji_in_content() {
        let mut ctx = TagReasoningContext::new_gemma_channel();
        ctx.process_text("Hello \u{1f600} world");
        ctx.finalize();

        assert_eq!(ctx.content(), Some("Hello \u{1f600} world".to_string()));
    }

    #[test]
    fn test_channel_emoji_split_across_bytes() {
        let mut ctx = TagReasoningContext::new_gemma_channel();
        // Emoji is encoded as bytes: [0xF0, 0x9F, 0x98, 0x80]
        ctx.process_bytes(b"Hi ");
        ctx.process_bytes(&[0xF0, 0x9F]); // First half of emoji
        ctx.process_bytes(&[0x98, 0x80]); // Second half of emoji
        ctx.process_bytes(b" there");
        ctx.finalize();

        assert_eq!(ctx.content(), Some("Hi \u{1f600} there".to_string()));
    }

    #[test]
    fn test_emoji_in_channel_block() {
        let mut ctx = TagReasoningContext::new_gemma_channel();
        ctx.process_text("<|channel>thought\nthinking \u{1f914} hard<channel|>result \u{2728}");
        ctx.finalize();

        assert_eq!(
            ctx.reasoning_content(),
            Some("thinking \u{1f914} hard".to_string())
        );
        assert_eq!(ctx.content(), Some("result \u{2728}".to_string()));
    }

    #[test]
    fn test_emoji_split_across_channel_boundary() {
        let mut ctx = TagReasoningContext::new_gemma_channel();
        ctx.process_bytes(b"<|channel>thought\nreason");
        ctx.process_bytes(&[0xF0, 0x9F]); // First half
        ctx.process_bytes(&[0x98, 0x80]); // Second half
        ctx.process_bytes(b"<channel|>done");
        ctx.finalize();

        assert_eq!(ctx.reasoning_content(), Some("reason\u{1f600}".to_string()));
        assert_eq!(ctx.content(), Some("done".to_string()));
    }

    #[test]
    fn test_channel_multibyte_characters_incremental() {
        let mut ctx = TagReasoningContext::new_gemma_channel();
        // is 3 bytes: [0xE4, 0xB8, 0xAD]
        ctx.process_bytes(&[0xE4]);
        ctx.process_bytes(&[0xB8]);
        ctx.process_bytes(&[0xAD]);
        ctx.process_bytes(b" text");
        ctx.finalize();

        assert_eq!(ctx.content(), Some("\u{4e2d} text".to_string()));
    }

    #[test]
    fn test_is_channel_tag_template() {
        assert!(is_channel_tag_template(
            "template with <|channel>thought\ncontent<channel|>"
        ));
        assert!(!is_channel_tag_template("template without tags"));
        assert!(!is_channel_tag_template("template with only <|channel>"));
        assert!(!is_channel_tag_template("template with only <channel|>"));
    }

    #[test]
    fn test_is_in_channel() {
        let mut ctx = TagReasoningContext::new_gemma_channel();
        assert!(!ctx.is_in_think_block());

        ctx.process_text("<|channel>thought\n");
        assert!(ctx.is_in_think_block());

        ctx.process_text("reasoning<channel|>");
        assert!(!ctx.is_in_think_block());
    }

    #[test]
    fn test_nested_angle_brackets_in_reasoning() {
        let mut ctx = TagReasoningContext::new_gemma_channel();
        ctx.process_text("<|channel>thought\nsome <xml> tags inside<channel|>final");
        ctx.finalize();

        assert_eq!(
            ctx.reasoning_content(),
            Some("some <xml> tags inside".to_string())
        );
        assert_eq!(ctx.content(), Some("final".to_string()));
    }

    #[test]
    fn test_newlines_in_reasoning() {
        let mut ctx = TagReasoningContext::new_gemma_channel();
        ctx.process_text("<|channel>thought\nline1\nline2\nline3<channel|>answer");
        ctx.finalize();

        assert_eq!(
            ctx.reasoning_content(),
            Some("line1\nline2\nline3".to_string())
        );
        assert_eq!(ctx.content(), Some("answer".to_string()));
    }

    #[test]
    fn test_gemma_implicit_leading_thought_prefix() {
        let mut ctx = TagReasoningContext::new_gemma_channel_with_implicit_thinking();
        ctx.process_text("thought\nreasoning here<channel|>final answer");
        ctx.finalize();

        assert_eq!(ctx.reasoning_content(), Some("reasoning here".to_string()));
        assert_eq!(ctx.content(), Some("final answer".to_string()));
    }

    #[test]
    fn test_gemma_implicit_leading_thought_prefix_incremental() {
        let mut ctx = TagReasoningContext::new_gemma_channel_with_implicit_thinking();
        ctx.process_text("tho");
        assert_eq!(ctx.reasoning_content(), None);
        assert_eq!(ctx.content(), None);

        ctx.process_text("ught\nreason");
        ctx.process_text("ing<channel|>answer");
        ctx.finalize();

        assert_eq!(ctx.reasoning_content(), Some("reasoning".to_string()));
        assert_eq!(ctx.content(), Some("answer".to_string()));
    }

    #[test]
    fn test_gemma_implicit_leading_thought_prefix_falls_back_to_content() {
        let mut ctx = TagReasoningContext::new_gemma_channel_with_implicit_thinking();
        ctx.process_text("The answer starts immediately.");
        ctx.finalize();

        assert_eq!(ctx.reasoning_content(), None);
        assert_eq!(
            ctx.content(),
            Some("The answer starts immediately.".to_string())
        );
    }
}

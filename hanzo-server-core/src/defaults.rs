//! Server-wide request defaults: a value a request omits comes from here, and a value the request
//! sends always wins. The fields are `hanzo serve` flags.

use anyhow::Result;
use serde::{Deserialize, Deserializer};

/// Deserialize `served_names` / `served_name` from either a single string (with optional comma
/// separation) or a list of strings (or `null`), preserving backwards compatibility with configs
/// that set `served_name = "zen"`.
fn deserialize_served_names<'de, D>(deserializer: D) -> std::result::Result<Vec<String>, D::Error>
where
    D: Deserializer<'de>,
{
    #[derive(Deserialize)]
    #[serde(untagged)]
    enum OneOrMany {
        One(String),
        Many(Vec<String>),
    }
    let opt = Option::<OneOrMany>::deserialize(deserializer)?;
    Ok(match opt {
        None => Vec::new(),
        Some(OneOrMany::One(s)) => s.split(',').map(str::to_string).collect(),
        Some(OneOrMany::Many(v)) => v
            .into_iter()
            .flat_map(|s| s.split(',').map(str::to_string).collect::<Vec<_>>())
            .collect(),
    })
}

/// Largest whole-number default a flag may carry.
const MOST: usize = 1 << 30;

/// Defaults applied to generation requests, injected as an axum `Extension`.
#[derive(Clone, Debug, clap::Args, Deserialize)]
#[serde(default)]
pub struct Defaults {
    /// Model id(s) `/v1/models` lists and responses carry; repeat or comma-separate to serve
    /// aliases (the first name is the primary id). Unset keeps the engine's id.
    #[arg(long = "served-model-name", value_delimiter = ',')]
    #[serde(
        default,
        alias = "served_name",
        deserialize_with = "deserialize_served_names"
    )]
    pub served_names: Vec<String>,
    /// Token budget (reasoning plus answer) for chat, Responses and Messages requests that send none.
    #[arg(long, default_value_t = 8192)]
    pub max_tokens: usize,
    /// Token budget for `/v1/completions` requests that send none.
    #[arg(long, default_value_t = 128)]
    pub completion_max_tokens: usize,
    /// Largest budget a request may ask for; more is refused, never clamped.
    #[arg(long, default_value_t = 65536)]
    pub max_tokens_cap: usize,
    /// Sampling temperature (0..2) for requests that send none; unset decodes greedy.
    #[arg(long)]
    pub temperature: Option<f64>,
    /// Nucleus mass (0..1) for requests that send none.
    #[arg(long)]
    pub top_p: Option<f64>,
    /// Top-k (0 disables it) for requests that send none.
    #[arg(long)]
    pub top_k: Option<usize>,
    /// Min-p (0..1) for requests that send none.
    #[arg(long)]
    pub min_p: Option<f64>,
    /// Presence penalty (-2..2) for requests that send none.
    #[arg(long, allow_hyphen_values = true)]
    pub presence_penalty: Option<f32>,
    /// Frequency penalty (-2..2) for requests that send none.
    #[arg(long, allow_hyphen_values = true)]
    pub frequency_penalty: Option<f32>,
    /// Reasoning effort for requests that send none: minimal, low, medium, high or xhigh. Stored
    /// mapped: minimal is low, high is xhigh.
    #[arg(long)]
    pub reasoning_effort: Option<String>,
    /// Whether requests that do not say think: 1/true/yes/on or 0/false/no/off.
    #[arg(long, value_parser = clap::builder::BoolishValueParser::new())]
    pub enable_thinking: Option<bool>,
    /// Think-block budget for requests that send none.
    #[arg(long)]
    pub max_thinking_tokens: Option<usize>,
    /// Tokens kept for the answer when the think-block budget is derived from `max_tokens`.
    /// Unset is the policy `max(1024, 15% of max_tokens)`; 0 keeps no room.
    #[arg(long = "thinking-answer-room")]
    pub answer_room: Option<usize>,
    /// Default recurrent loop pass count (`1..=9`) for `InferencePolicy`.
    #[arg(long)]
    pub loop_passes: Option<u8>,
    /// Default early-halt RMS delta threshold (`[0.0, 1.0]`) for `InferencePolicy`.
    #[arg(long)]
    pub early_halt_rms: Option<f32>,
    /// Default QSA/LSA sparse-attention top-k token budget (power of 2, `256..=65536`) for `InferencePolicy`.
    #[arg(long)]
    pub qsa_top_k: Option<usize>,
    /// Default MoE router logit temperature (`[0.5, 2.0]`) for `InferencePolicy`.
    #[arg(long)]
    pub router_temp: Option<f32>,
    /// Default continuous reasoning-effort gate (`[0.0, 1.0]`) for `InferencePolicy`.
    #[arg(long)]
    pub effort_gate: Option<f32>,
}

impl Default for Defaults {
    fn default() -> Self {
        Self {
            served_names: Vec::new(),
            max_tokens: 8192,
            completion_max_tokens: 128,
            max_tokens_cap: 65536,
            temperature: None,
            top_p: None,
            top_k: None,
            min_p: None,
            presence_penalty: None,
            frequency_penalty: None,
            reasoning_effort: None,
            enable_thinking: None,
            max_thinking_tokens: None,
            answer_room: None,
            loop_passes: None,
            early_halt_rms: None,
            qsa_top_k: None,
            router_temp: None,
            effort_gate: None,
        }
    }
}

/// Refuses a value outside `lo..=hi`: defaults are never clamped.
fn within<T: PartialOrd + std::fmt::Display>(
    flag: &str,
    value: Option<T>,
    lo: T,
    hi: T,
) -> Result<()> {
    match value {
        Some(v) if !(v >= lo && v <= hi) => anyhow::bail!(
            "--{flag} {v} is outside {lo}..{hi}; values are not clamped, fix the flag"
        ),
        _ => Ok(()),
    }
}

impl Defaults {
    /// Checks every default at startup and stores `reasoning_effort` mapped. A default out of
    /// range stops the server; none is clamped.
    pub fn validated(mut self) -> Result<Self> {
        within("max-tokens", Some(self.max_tokens), 1, MOST)?;
        within(
            "completion-max-tokens",
            Some(self.completion_max_tokens),
            1,
            MOST,
        )?;
        within("max-tokens-cap", Some(self.max_tokens_cap), 1, MOST)?;
        for (flag, budget) in [
            ("max-tokens", self.max_tokens),
            ("completion-max-tokens", self.completion_max_tokens),
        ] {
            if budget > self.max_tokens_cap {
                anyhow::bail!(
                    "--{flag} {budget} is over --max-tokens-cap {}; values are not clamped, fix the flag",
                    self.max_tokens_cap
                );
            }
        }
        within("temperature", self.temperature, 0.0, 2.0)?;
        within("top-p", self.top_p, 0.0, 1.0)?;
        within("top-k", self.top_k, 0, MOST)?;
        within("min-p", self.min_p, 0.0, 1.0)?;
        within("presence-penalty", self.presence_penalty, -2.0, 2.0)?;
        within("frequency-penalty", self.frequency_penalty, -2.0, 2.0)?;
        within("max-thinking-tokens", self.max_thinking_tokens, 1, MOST)?;
        within("thinking-answer-room", self.answer_room, 0, MOST)?;
        if let Some(effort) = &self.reasoning_effort {
            let mapped = match effort.trim().to_lowercase().as_str() {
                "minimal" | "low" => "low",
                "medium" => "medium",
                "high" => "high",
                "xhigh" => "xhigh",
                "none" => anyhow::bail!(
                    "--reasoning-effort none is not a default effort; to turn thinking off by default use --enable-thinking 0"
                ),
                _ => anyhow::bail!(
                    "--reasoning-effort {effort} is not one of minimal, low, medium, high, xhigh"
                ),
            };
            self.reasoning_effort = Some(mapped.to_string());
        }
        let mut normalized = Vec::with_capacity(self.served_names.len());
        for name in &self.served_names {
            let trimmed = name.trim();
            if trimmed.is_empty() {
                anyhow::bail!("--served-model-name must not be empty");
            }
            if !normalized.iter().any(|existing| existing == trimmed) {
                normalized.push(trimmed.to_string());
            }
        }
        self.served_names = normalized;
        self.inference_policy()
            .validate()
            .map_err(anyhow::Error::msg)?;
        Ok(self)
    }

    /// Build the server-default [`hanzo_engine::InferencePolicy`] from CLI/TOML defaults.
    pub fn inference_policy(&self) -> hanzo_engine::InferencePolicy {
        hanzo_engine::InferencePolicy {
            loop_passes: self.loop_passes,
            early_halt_rms: self.early_halt_rms,
            qsa_top_k: self.qsa_top_k,
            router_temp: self.router_temp,
            effort_gate: self.effort_gate,
        }
    }

    /// Primary served model id (first entry of `--served-model-name`), if configured.
    pub fn primary_served_name(&self) -> Option<&str> {
        self.served_names.first().map(String::as_str)
    }

    /// Additional served model aliases (second and subsequent `--served-model-name` values).
    pub fn extra_served_names(&self) -> &[String] {
        if self.served_names.len() > 1 {
            &self.served_names[1..]
        } else {
            &[]
        }
    }

    /// Whether any `--served-model-name` was configured.
    pub fn has_served_names(&self) -> bool {
        !self.served_names.is_empty()
    }

    /// Resolve the `model` field carried in a response: if `requested` matches one of the
    /// configured `--served-model-name` entries, echo it; otherwise fall back to the primary
    /// served name (or `None` when `--served-model-name` is unset).
    pub fn served_name_for_request(&self, requested: &str) -> Option<String> {
        if self.served_names.is_empty() {
            return None;
        }
        if let Some(matched) = self.served_names.iter().find(|n| n.as_str() == requested) {
            Some(matched.clone())
        } else {
            self.primary_served_name().map(str::to_string)
        }
    }
}

#[cfg(test)]
mod tests {
    use clap::Parser;

    use super::*;

    #[derive(Parser)]
    struct Flags {
        #[command(flatten)]
        defaults: Defaults,
    }

    fn parse(args: &[&str]) -> Result<Defaults> {
        let mut argv = vec!["serve"];
        argv.extend_from_slice(args);
        Flags::try_parse_from(argv)?.defaults.validated()
    }

    #[test]
    fn flags_have_their_documented_defaults() {
        let d = parse(&[]).unwrap();
        assert_eq!(d.max_tokens, 8192);
        assert_eq!(d.completion_max_tokens, 128);
        assert_eq!(d.max_tokens_cap, 65536);
        assert!(!d.has_served_names() && d.temperature.is_none() && d.enable_thinking.is_none());
        let empty = Defaults::default();
        assert_eq!(empty.max_tokens, d.max_tokens);
        assert_eq!(empty.completion_max_tokens, d.completion_max_tokens);
        assert_eq!(empty.max_tokens_cap, d.max_tokens_cap);
    }

    #[test]
    fn flags_parse_and_map() {
        let d = parse(&[
            "--served-model-name",
            "zen",
            "--temperature",
            "0.6",
            "--top-k",
            "20",
            "--presence-penalty",
            "-1.5",
            "--reasoning-effort",
            "High",
            "--enable-thinking",
            "off",
            "--thinking-answer-room",
            "0",
        ])
        .unwrap();
        assert_eq!(d.primary_served_name(), Some("zen"));
        assert_eq!(d.served_names, vec!["zen"]);
        assert_eq!(d.temperature, Some(0.6));
        assert_eq!(d.top_k, Some(20));
        assert_eq!(d.presence_penalty, Some(-1.5));
        assert_eq!(d.reasoning_effort.as_deref(), Some("high"));
        assert_eq!(
            parse(&["--reasoning-effort", "xhigh"])
                .unwrap()
                .reasoning_effort
                .as_deref(),
            Some("xhigh")
        );
        assert_eq!(d.enable_thinking, Some(false));
        assert_eq!(d.answer_room, Some(0));
        assert_eq!(
            parse(&["--reasoning-effort", "minimal"])
                .unwrap()
                .reasoning_effort
                .as_deref(),
            Some("low")
        );
        assert_eq!(
            parse(&["--enable-thinking", "1"]).unwrap().enable_thinking,
            Some(true)
        );
    }

    #[test]
    fn out_of_range_defaults_are_refused() {
        let refused = [
            (
                vec!["--temperature", "2.5"],
                "--temperature 2.5 is outside 0..2; values are not clamped, fix the flag",
            ),
            (
                vec!["--top-p", "1.5"],
                "--top-p 1.5 is outside 0..1; values are not clamped, fix the flag",
            ),
            (
                vec!["--frequency-penalty", "-3"],
                "--frequency-penalty -3 is outside -2..2; values are not clamped, fix the flag",
            ),
            (
                vec!["--max-tokens", "0"],
                "--max-tokens 0 is outside 1..1073741824; values are not clamped, fix the flag",
            ),
            (
                vec!["--max-thinking-tokens", "0"],
                "--max-thinking-tokens 0 is outside 1..1073741824; values are not clamped, fix the flag",
            ),
            (
                vec!["--max-tokens", "70000"],
                "--max-tokens 70000 is over --max-tokens-cap 65536; values are not clamped, fix the flag",
            ),
            (
                vec!["--max-tokens-cap", "100"],
                "--max-tokens 8192 is over --max-tokens-cap 100; values are not clamped, fix the flag",
            ),
            (
                vec!["--reasoning-effort", "none"],
                "--reasoning-effort none is not a default effort; to turn thinking off by default use --enable-thinking 0",
            ),
            (
                vec!["--reasoning-effort", "max"],
                "--reasoning-effort max is not one of minimal, low, medium, high, xhigh",
            ),
        ];
        for (args, message) in refused {
            let e = parse(&args).expect_err("must be refused");
            assert_eq!(e.to_string(), message, "{args:?}");
        }
        assert!(parse(&["--enable-thinking", "maybe"]).is_err());
        assert!(parse(&["--max-tokens", "128", "--max-tokens-cap", "128"]).is_ok());
    }

    #[test]
    fn served_model_name_accepts_multiple_repeated_and_comma_separated() {
        let comma = parse(&["--served-model-name", "zen7,zen7-coder,gpt-4o"]).unwrap();
        assert_eq!(comma.served_names, vec!["zen7", "zen7-coder", "gpt-4o"]);
        assert_eq!(comma.primary_served_name(), Some("zen7"));
        assert_eq!(
            comma.extra_served_names(),
            &["zen7-coder".to_string(), "gpt-4o".to_string()]
        );
        assert_eq!(
            comma.served_name_for_request("zen7-coder").as_deref(),
            Some("zen7-coder")
        );
        assert_eq!(
            comma.served_name_for_request("default").as_deref(),
            Some("zen7")
        );

        let repeated = parse(&[
            "--served-model-name",
            "zen7",
            "--served-model-name",
            "zen7-coder,zen7-nvfp4",
            "--served-model-name",
            "zen7",
        ])
        .unwrap();
        assert_eq!(
            repeated.served_names,
            vec!["zen7", "zen7-coder", "zen7-nvfp4"]
        );

        // Empty or trailing-comma values are refused.
        assert!(parse(&["--served-model-name", ""]).is_err());
        assert!(parse(&["--served-model-name", "zen7,"]).is_err());
        assert!(parse(&["--served-model-name", " , "]).is_err());

        // Serde backwards compatibility: single string or array.
        let from_single: Defaults = serde_json::from_str(r#"{"served_name": "zen7"}"#).unwrap();
        assert_eq!(from_single.validated().unwrap().served_names, vec!["zen7"]);

        let from_list: Defaults =
            serde_json::from_str(r#"{"served_names": ["zen7", "zen7-coder"]}"#).unwrap();
        assert_eq!(
            from_list.validated().unwrap().served_names,
            vec!["zen7", "zen7-coder"]
        );
    }

    #[test]
    fn inference_policy_cli_flags_and_validation() {
        let d = parse(&[
            "--loop-passes",
            "3",
            "--early-halt-rms",
            "0.05",
            "--qsa-top-k",
            "2048",
            "--router-temp",
            "0.85",
            "--effort-gate",
            "0.6",
        ])
        .unwrap();
        let p = d.inference_policy();
        assert_eq!(p.loop_passes, Some(3));
        assert_eq!(p.early_halt_rms, Some(0.05));
        assert_eq!(p.qsa_top_k, Some(2048));
        assert_eq!(p.router_temp, Some(0.85));
        assert_eq!(p.effort_gate, Some(0.6));

        // Out-of-range CLI flags are refused at startup.
        assert!(parse(&["--loop-passes", "0"]).is_err());
        assert!(parse(&["--loop-passes", "10"]).is_err());
        assert!(parse(&["--early-halt-rms", "1.5"]).is_err());
        assert!(parse(&["--qsa-top-k", "300"]).is_err());
        assert!(parse(&["--router-temp", "0.2"]).is_err());
        assert!(parse(&["--effort-gate", "1.2"]).is_err());
    }
}

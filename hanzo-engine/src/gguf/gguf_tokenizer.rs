// https://github.com/huggingface/transformers/blob/8685b3c5d2dd2550527773d2a02499495a759e31/src/transformers/convert_slow_tokenizer.py

use std::sync::atomic::Ordering;

use crate::utils::gguf_metadata::ContentMetadata;
use crate::DEBUG;
use ahash::AHashMap;
use anyhow::Result;
use hanzo_ml::quantized::gguf_file::Value;
use tokenizers::pre_tokenizers::{
    sequence::Sequence,
    split::{Split, SplitPattern},
    PreTokenizerWrapper,
};
use tokenizers::tokenizer::normalizer::SplitDelimiterBehavior;
use tokenizers::{
    decoders::{
        self, byte_fallback::ByteFallback, byte_level::ByteLevel, fuse::Fuse, strip::Strip,
    },
    models::{bpe::BpeBuilder, unigram::Unigram},
    normalizers::{self, Prepend, Replace},
    processors, AddedToken, DecoderWrapper, ModelWrapper, NormalizerWrapper, Tokenizer,
};
use tracing::info;

use super::Content;

pub(crate) struct GgufTokenizerConversion {
    pub tokenizer: Tokenizer,
    pub bos: Option<String>,
    pub eos: Option<String>,
    pub unk: Option<String>,
}

struct PropsGGUF {
    model: String,
    pre: Option<String>,
    tokens: Vec<String>,
    added_tokens: Option<Vec<String>>,
    scores: Option<Vec<f32>>,
    merges: Option<Vec<String>>,
    unk: Option<u32>,
    bos: Option<u32>,
    eos: u32,
}

impl PropsGGUF {
    fn zen7_bpe(&self) -> bool {
        self.model == "gpt2"
            && matches!(self.pre.as_deref(), Some("zen7" | crate::legacy::GGUF_PRE))
    }
}

impl TryFrom<ContentMetadata<'_>> for PropsGGUF {
    type Error = anyhow::Error;

    fn try_from(c: ContentMetadata) -> Result<Self, Self::Error> {
        let required = ["model", "tokens", "eos_token_id"];
        c.has_required_keys(&required)?;

        let props = Self {
            model: c.get_value("model")?,
            pre: c.get_option_value("pre")?,
            tokens: c.get_value("tokens")?,
            added_tokens: c.get_value("added_tokens").ok(),
            scores: c.get_value("scores").ok(),
            merges: c.get_value("merges").ok(),
            unk: c.get_value("unknown_token_id").ok(),
            eos: c.get_value("eos_token_id")?,
            bos: c.get_value("bos_token_id").ok(),
        };

        // Special token ids come from untrusted GGUF metadata; reject out-of-range ids
        // so a malformed file errors instead of panicking when indexing `tokens`.
        let vocab_size = props.tokens.len();
        let check = |name: &str, id: u32| -> Result<()> {
            anyhow::ensure!(
                (id as usize) < vocab_size,
                "GGUF `{name}` token id {id} is out of bounds for vocab size {vocab_size}"
            );
            Ok(())
        };
        check("eos", props.eos)?;
        if let Some(bos) = props.bos {
            check("bos", bos)?;
        }
        if let Some(unk) = props.unk {
            check("unk", unk)?;
        }

        Ok(props)
    }
}

pub fn convert_gguf_to_hf_tokenizer<R: std::io::Seek + std::io::Read>(
    content: &Content<'_, R>,
) -> Result<GgufTokenizerConversion> {
    let metadata = ContentMetadata {
        path_prefix: "tokenizer.ggml",
        metadata: content.get_metadata(),
    };

    let token_types = metadata
        .metadata
        .get("tokenizer.ggml.token_type")
        .map(Value::to_vec)
        .transpose()?;

    let props = PropsGGUF::try_from(metadata)?;

    let (mut tokenizer, kind) = match props.model.as_str() {
        "llama" | "replit" | "t5" => unigram_tokenizer(&props)?,
        "gpt2" => bpe_tokenizer(&props)?,
        other => {
            anyhow::bail!("Tokenizer model `{other}` not supported.");
        }
    };

    // GGUF exports the Zen 7 code delimiters as control tokens. The reference
    // tokenizer keeps them atomic *and* visible when special tokens are stripped.
    let mut code = Vec::new();
    let mut special = Vec::new();
    if let Some(types) = token_types.filter(|types| types.len() == props.tokens.len()) {
        for (i, ty) in types.iter().enumerate() {
            let kind = ty.to_i32()?;
            let token = &props.tokens[i];
            if kind == 3
                && props.zen7_bpe()
                && matches!(
                    token.as_str(),
                    "<|fim_prefix|>"
                        | "<|fim_middle|>"
                        | "<|fim_suffix|>"
                        | "<|fim_pad|>"
                        | "<|repo_name|>"
                        | "<|file_sep|>"
                )
            {
                code.push(AddedToken::from(token.clone(), false).normalized(false));
            } else if kind != 1 {
                special.push(AddedToken::from(token.clone(), true));
            }
        }
    }
    if !code.is_empty() {
        tokenizer.add_tokens(&code);
    }
    let num_special_tokens = special.len();
    if !special.is_empty() {
        tokenizer.add_special_tokens(&special);
    }

    info!(
        "GGUF tokenizer model is `{model}`, kind: `{kind:?}`, num tokens: {}, num special tokens {}, num added tokens: {}, num merges: {}, num scores: {}",
        tokenizer.get_vocab_size(true),
        num_special_tokens,
        props.added_tokens.as_ref().map(|x| x.len()).unwrap_or(0),
        props.merges.as_ref().map(|x| x.len()).unwrap_or(0),
        props.scores.as_ref().map(|x| x.len()).unwrap_or(0),
        model = props.model,
    );
    if DEBUG.load(Ordering::Relaxed) {
        info!("Tokenizer: {tokenizer:?}");
    }

    let unk = match props.unk {
        Some(u) => Some(props.tokens[u as usize].clone()),
        _ => None,
    };

    let bos = match props.bos {
        Some(b) => Some(props.tokens[b as usize].clone()),
        None => None,
    };

    Ok(GgufTokenizerConversion {
        tokenizer,
        bos,
        eos: Some(props.tokens[props.eos as usize].clone()),
        unk,
    })
}

// TODO: Add support for additional tokenizer models: WordPiece, WordLevel
// https://docs.rs/tokenizers/latest/tokenizers/models/enum.ModelWrapper.html
#[derive(Debug)]
enum TokenizerKind {
    Unigram,
    Bpe,
}

fn unigram_tokenizer(p: &PropsGGUF) -> Result<(Tokenizer, TokenizerKind)> {
    let PropsGGUF { unk, eos, bos, .. } = *p;
    // Unigram (SentencePiece) default UNK is 0
    let unk = unk.unwrap_or(0);

    // Create the Tokenizer model:
    let model = {
        let vocab: Vec<(String, f64)> = {
            let Some(s) = p.scores.as_ref() else {
                anyhow::bail!(
                    "`{}` unigram tokenizer is missing required metadata `tokenizer.ggml.scores`",
                    p.model
                );
            };
            // Preserve the full `tokens` table even if trailing special/added tokens omit scores
            // in `tokenizer.ggml.scores` (SentencePiece assigns 0.0 to control/added tokens).
            p.tokens
                .iter()
                .enumerate()
                .map(|(i, tok)| {
                    let score = s.get(i).copied().unwrap_or(0.0) as f64;
                    (tok.clone(), score)
                })
                .collect()
        };

        Unigram::from(vocab, Some(unk as usize), true).map_err(anyhow::Error::msg)?
    };

    // Decoder + Normalizer config reference:
    // https://github.com/hanzoai/engine/pull/389#discussion_r1630620763
    let decoder = Decoder::Sequence(vec![
        Decoder::Replace("▁", " "),
        Decoder::ByteFallback,
        Decoder::Fuse,
        Decoder::Strip(' ', 1, 0),
    ]);

    let normalizer = Normalizer::Sequence(vec![
        Normalizer::Prepend("▁"),
        Normalizer::Replace(" ", "▁"),
    ]);

    let mut tokenizer: Tokenizer = TokenizerX::new(
        ModelWrapper::Unigram(model),
        Some(decoder),
        Some(normalizer),
    )?;

    // Add special tokens (bos, eos, unk):
    for v in [bos, Some(eos), Some(unk)].iter().flatten() {
        let tk = p.tokens[*v as usize].clone();
        tokenizer.add_special_tokens(&[AddedToken::from(tk.to_string(), true)]);
    }
    Ok((tokenizer, TokenizerKind::Unigram))
}

fn bpe_tokenizer(p: &PropsGGUF) -> Result<(Tokenizer, TokenizerKind)> {
    let merges = p
        .merges
        .as_ref()
        .ok_or_else(|| anyhow::anyhow!("BPE tokenizer must include merges"))?
        .iter()
        .enumerate()
        .map(|(i, merge)| {
            let (left, right) = merge
                .split_once(' ')
                .filter(|(l, r)| !l.is_empty() && !r.is_empty())
                .ok_or_else(|| anyhow::anyhow!("Invalid GGUF BPE merge at index {i}"))?;
            Ok((left.to_owned(), right.to_owned()))
        })
        .collect::<Result<Vec<_>>>()?;

    let mut vocab = AHashMap::new();
    for (i, token) in p.tokens.iter().enumerate() {
        #[allow(clippy::cast_possible_truncation)]
        vocab.insert(token.clone(), i as u32);
    }

    let PropsGGUF { bos, eos, unk, .. } = *p;

    let mut bpe = BpeBuilder::new().vocab_and_merges(vocab, merges);
    if let Some(unk) = unk {
        bpe = bpe.unk_token(p.tokens[unk as usize].to_string());
    };

    let bpe = bpe.build().map_err(anyhow::Error::msg)?;

    let mut tokenizer = TokenizerX::new(
        ModelWrapper::BPE(bpe),
        Some(Decoder::ByteLevel(true, true, true)),
        None,
    )?;

    // A combining mark split away from its base can prevent a learned BPE merge.
    let pattern = if p.zen7_bpe() {
        r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+|\p{N}| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+"
    } else {
        r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+"
    };
    let split = Split::new(
        SplitPattern::Regex(pattern.to_owned()),
        SplitDelimiterBehavior::Isolated,
        false,
    )
    .map_err(anyhow::Error::msg)?;

    // example:
    // "type": "ByteLevel",
    // "add_prefix_space": false,
    // "trim_offsets": false,
    // "use_regex": false
    let pre_tokenizer = Sequence::new(vec![
        PreTokenizerWrapper::Split(split),
        PreTokenizerWrapper::ByteLevel(ByteLevel::new(false, false, false)),
    ]);

    tokenizer.with_pre_tokenizer(Some(pre_tokenizer));

    tokenizer.with_decoder(Some(decoders::byte_level::ByteLevel::new(
        false, false, false,
    )));
    tokenizer.with_post_processor(Some(processors::byte_level::ByteLevel::new(
        false, false, false,
    )));

    for v in [bos, Some(eos), unk].iter().flatten() {
        let tk = p.tokens[*v as usize].clone();
        tokenizer.add_special_tokens(&[AddedToken::from(tk.to_string(), true)]);
    }

    Ok((tokenizer, TokenizerKind::Bpe))
}

// This is a workaround to have a better builder API.
// Upstream `TokenizerBuilder` is difficult to work with:
// https://github.com/huggingface/tokenizers/issues/1549
struct TokenizerX;

impl TokenizerX {
    #[allow(clippy::new_ret_no_self)]
    fn new<'a>(
        model: ModelWrapper,
        decoder: Option<Decoder<'a>>,
        normalizer: Option<Normalizer<'a>>,
    ) -> Result<Tokenizer> {
        let mut tokenizer = Tokenizer::new(model);

        // Handle local enum to remote enum type:
        if let Some(decoder) = decoder {
            let d = DecoderWrapper::try_from(decoder)?;
            tokenizer.with_decoder(Some(d));
        }
        if let Some(normalizer) = normalizer {
            let n: NormalizerWrapper = NormalizerWrapper::try_from(normalizer)?;
            tokenizer.with_normalizer(Some(n));
        }

        Ok(tokenizer)
    }
}

// Convenient alternative to upstream:
// https://docs.rs/tokenizers/latest/tokenizers/decoders/enum.DecoderWrapper.html
enum Decoder<'a> {
    ByteFallback,
    Fuse,
    Replace(&'a str, &'a str),
    Strip(char, usize, usize),
    Sequence(Vec<Self>),
    ByteLevel(bool, bool, bool),
}

// Convert into upstream type wrapped enum variants:
impl TryFrom<Decoder<'_>> for DecoderWrapper {
    type Error = anyhow::Error;

    fn try_from(variant: Decoder) -> Result<Self, Self::Error> {
        let value: DecoderWrapper = match variant {
            Decoder::ByteFallback => ByteFallback::default().into(),
            Decoder::Fuse => Fuse::default().into(),
            Decoder::Replace(pattern, content) => Replace::new(pattern, content)
                .map_err(anyhow::Error::msg)?
                .into(),
            Decoder::Strip(content, start, stop) => Strip::new(content, start, stop).into(),
            Decoder::Sequence(decoders) => {
                let seq = decoders
                    .into_iter()
                    .map(DecoderWrapper::try_from)
                    .collect::<Result<Vec<DecoderWrapper>>>()?;

                decoders::sequence::Sequence::new(seq).into()
            }
            Decoder::ByteLevel(add_prefix_space, trim_offsets, use_regex) => {
                ByteLevel::new(add_prefix_space, trim_offsets, use_regex).into()
            }
        };

        Ok(value)
    }
}

// Convenient alternative to upstream:
// https://docs.rs/tokenizers/latest/tokenizers/normalizers/enum.NormalizerWrapper.html
enum Normalizer<'a> {
    Prepend(&'a str),
    Replace(&'a str, &'a str),
    Sequence(Vec<Self>),
}

impl TryFrom<Normalizer<'_>> for NormalizerWrapper {
    type Error = anyhow::Error;

    fn try_from(variant: Normalizer) -> Result<Self, Self::Error> {
        let value: NormalizerWrapper = match variant {
            Normalizer::Prepend(prepend) => Prepend::new(prepend.to_owned()).into(),
            Normalizer::Replace(pattern, content) => Replace::new(pattern, content)
                .map_err(anyhow::Error::msg)?
                .into(),
            Normalizer::Sequence(decoders) => {
                let seq = decoders
                    .into_iter()
                    .map(NormalizerWrapper::try_from)
                    .collect::<Result<Vec<NormalizerWrapper>>>()?;

                normalizers::Sequence::new(seq).into()
            }
        };

        Ok(value)
    }
}

#[cfg(test)]
mod tests {
    use std::collections::HashSet;
    use std::io::Cursor;

    use anyhow::Result;
    use hanzo_ml::quantized::gguf_file::{self, Value};
    use tokenizers::Tokenizer;

    use super::{convert_gguf_to_hf_tokenizer, Content, GgufTokenizerConversion};

    // A tokenizer stress passage: ASCII punctuation, a newline, emoji (single, compound and a ZWJ
    // sequence), CJK and pinyin with tone marks.
    fn get_test_passage() -> String {
        "Hello, world! \n🚀 (normal) 😶‍🌫️ (compound emoji, zwj sequence) ✅ (emoji as single token)\n你好世界！\nNǐ hǎo shìjiè!".to_owned()
    }

    fn build_gguf_tokenizer(metadata: &[(&str, &Value)]) -> Result<GgufTokenizerConversion> {
        let mut buf = Cursor::new(Vec::new());
        gguf_file::write(&mut buf, metadata, &[])?;
        let mut cur = Cursor::new(buf.into_inner());
        let mut readers = [&mut cur];
        let content = Content::from_readers(&mut readers)?;
        convert_gguf_to_hf_tokenizer(&content)
    }

    /// GPT-2 byte-to-unicode table (maps all 256 bytes to distinct printable Unicode chars).
    fn gpt2_byte_to_char() -> [char; 256] {
        let mut bs: Vec<u8> = Vec::with_capacity(256);
        bs.extend(b'!'..=b'~');
        bs.extend(0xA1u8..=0xACu8);
        bs.extend(0xAEu8..=0xFFu8);

        let mut cs: Vec<u32> = bs.iter().map(|&b| b as u32).collect();
        let mut n = 0u32;
        for b in 0u8..=255 {
            if !bs.contains(&b) {
                bs.push(b);
                cs.push(256 + n);
                n += 1;
            }
        }

        let mut table = ['\0'; 256];
        for (b, c) in bs.into_iter().zip(cs) {
            table[b as usize] = char::from_u32(c).unwrap();
        }
        table
    }

    fn codec_roundtrip(
        tokenizer: &Tokenizer,
        passage: &str,
        add_special_tokens: bool,
    ) -> Result<String> {
        let tokenized = tokenizer
            .encode_fast(passage, add_special_tokens)
            .map_err(anyhow::Error::msg)?;

        // NOTE: The special tokens bool param meaning differs between encode() / decode():
        decode(tokenizer, tokenized.get_ids(), !add_special_tokens)
    }

    fn decode(
        tokenizer: &Tokenizer,
        token_ids: &[u32],
        skip_special_tokens: bool,
    ) -> Result<String> {
        tokenizer
            .decode(token_ids, skip_special_tokens)
            .map_err(anyhow::Error::msg)
    }

    fn synthetic_llama_tokenizer() -> Result<GgufTokenizerConversion> {
        let mut tokens: Vec<String> = Vec::new();
        let mut scores: Vec<f32> = Vec::new();
        let mut token_types: Vec<i32> = Vec::new();
        let mut seen: HashSet<String> = HashSet::new();

        let mut push = |tok: String, score: f32, ty: i32| {
            if seen.insert(tok.clone()) {
                tokens.push(tok);
                scores.push(score);
                token_types.push(ty);
            }
        };

        // Special tokens: UNK=0, BOS=1, EOS=2, extra control token=3
        push("<unk>".to_string(), 0.0, 2);
        push("<s>".to_string(), 0.0, 3);
        push("</s>".to_string(), 0.0, 3);
        push("<|im_end|>".to_string(), 0.0, 3);

        // Full 256 byte-fallback tokens so arbitrary UTF-8 (emoji, CJK, accents) roundtrips.
        for b in 0u8..=255 {
            push(format!("<0x{b:02X}>"), -10.0, 1);
        }

        // High-priority subword pieces to exercise Unigram Viterbi segmentation.
        for (piece, score) in [
            ("▁Hello", -1.0),
            ("▁world", -1.0),
            ("▁the", -1.0),
            ("▁quick", -1.0),
            ("▁brown", -1.0),
            ("▁fox", -1.0),
            ("▁", -3.0),
            (",", -2.0),
            ("!", -2.0),
        ] {
            push(piece.to_string(), score, 1);
        }

        // Printable ASCII characters.
        for b in b'!'..=b'~' {
            push((b as char).to_string(), -5.0, 1);
        }

        let arch = Value::String("llama".to_string());
        let model = Value::String("llama".to_string());
        let tokens_val = Value::Array(tokens.into_iter().map(Value::String).collect());
        let scores_val = Value::Array(scores.into_iter().map(Value::F32).collect());
        let types_val = Value::Array(token_types.into_iter().map(Value::I32).collect());
        let unk_id = Value::U32(0);
        let bos_id = Value::U32(1);
        let eos_id = Value::U32(2);

        build_gguf_tokenizer(&[
            ("general.architecture", &arch),
            ("tokenizer.ggml.model", &model),
            ("tokenizer.ggml.tokens", &tokens_val),
            ("tokenizer.ggml.scores", &scores_val),
            ("tokenizer.ggml.token_type", &types_val),
            ("tokenizer.ggml.unknown_token_id", &unk_id),
            ("tokenizer.ggml.bos_token_id", &bos_id),
            ("tokenizer.ggml.eos_token_id", &eos_id),
        ])
    }

    fn synthetic_gpt2_tokenizer() -> Result<GgufTokenizerConversion> {
        let byte_to_char = gpt2_byte_to_char();

        let mut tokens: Vec<String> = Vec::new();
        let mut token_types: Vec<i32> = Vec::new();
        let mut merges: Vec<String> = Vec::new();

        // Special tokens: EOS/BOS=0, UNK=1, extra control token=2
        tokens.push("<|endoftext|>".to_string());
        token_types.push(3);
        tokens.push("<|unk|>".to_string());
        token_types.push(2);
        tokens.push("<|pad|>".to_string());
        token_types.push(3);

        // Base 256 byte-level single-character tokens.
        for ch in byte_to_char {
            tokens.push(ch.to_string());
            token_types.push(1);
        }

        // Add BPE merges and their merged tokens in priority order.
        let space = byte_to_char[b' ' as usize];
        let merge_pairs = [
            ("H".to_string(), "e".to_string()),
            ("l".to_string(), "l".to_string()),
            ("He".to_string(), "ll".to_string()),
            ("Hell".to_string(), "o".to_string()),
            (space.to_string(), "w".to_string()),
            ("o".to_string(), "r".to_string()),
            ("l".to_string(), "d".to_string()),
            (format!("{space}w"), "or".to_string()),
            (format!("{space}wor"), "ld".to_string()),
            ("t".to_string(), "h".to_string()),
            ("th".to_string(), "e".to_string()),
            (space.to_string(), "t".to_string()),
            (format!("{space}t"), "h".to_string()),
            (format!("{space}th"), "e".to_string()),
        ];

        for (lhs, rhs) in merge_pairs {
            merges.push(format!("{lhs} {rhs}"));
            tokens.push(format!("{lhs}{rhs}"));
            token_types.push(1);
        }

        let arch = Value::String("gpt2".to_string());
        let model = Value::String("gpt2".to_string());
        let tokens_val = Value::Array(tokens.into_iter().map(Value::String).collect());
        let merges_val = Value::Array(merges.into_iter().map(Value::String).collect());
        let types_val = Value::Array(token_types.into_iter().map(Value::I32).collect());
        let bos_id = Value::U32(0);
        let eos_id = Value::U32(0);
        let unk_id = Value::U32(1);

        build_gguf_tokenizer(&[
            ("general.architecture", &arch),
            ("tokenizer.ggml.model", &model),
            ("tokenizer.ggml.tokens", &tokens_val),
            ("tokenizer.ggml.merges", &merges_val),
            ("tokenizer.ggml.token_type", &types_val),
            ("tokenizer.ggml.bos_token_id", &bos_id),
            ("tokenizer.ggml.eos_token_id", &eos_id),
            ("tokenizer.ggml.unknown_token_id", &unk_id),
        ])
    }

    fn marked_vowel(
        pre: Option<&str>,
        malformed_merge: bool,
        types: Option<&Value>,
    ) -> Result<GgufTokenizerConversion> {
        let bytes = gpt2_byte_to_char();
        let (first, last) = (bytes[0xcc], bytes[0x81]);
        let mut vocab: Vec<Value> = bytes
            .into_iter()
            .map(|c| Value::String(c.to_string()))
            .collect();
        vocab.push(Value::String(format!("e{first}")));
        vocab.push(Value::String(format!("e{first}{last}")));
        let tokens = Value::Array(vocab);
        let merges = Value::Array(vec![
            Value::String(if malformed_merge {
                "missing".into()
            } else {
                format!("e {first}")
            }),
            Value::String(format!("e{first} {last}")),
        ]);
        let arch = Value::String("zen7".into());
        let model = Value::String("gpt2".into());
        let eos = Value::U32(0);
        let mut metadata = vec![
            ("general.architecture", &arch),
            ("tokenizer.ggml.model", &model),
            ("tokenizer.ggml.tokens", &tokens),
            ("tokenizer.ggml.eos_token_id", &eos),
            ("tokenizer.ggml.merges", &merges),
        ];
        let pre = pre.map(|s| Value::String(s.to_owned()));
        if let Some(ref name) = pre {
            metadata.push(("tokenizer.ggml.pre", name));
        }
        if let Some(types) = types {
            metadata.push(("tokenizer.ggml.token_type", types));
        }
        build_gguf_tokenizer(&metadata)
    }

    #[test]
    fn zen7_keeps_combining_marks_in_the_bpe_piece() -> Result<()> {
        for pre in [
            Some("zen7"),
            Some(crate::legacy::GGUF_PRE),
            None,
            Some("gpt-2"),
        ] {
            let t = marked_vowel(pre, false, None)?.tokenizer;
            let encoding = t.encode("e\u{301}", false).map_err(anyhow::Error::msg)?;
            if matches!(pre, Some("zen7" | crate::legacy::GGUF_PRE)) {
                assert_eq!(encoding.get_ids(), &[257]);
            } else {
                assert_eq!(encoding.get_ids(), &[101, 204, 129]);
            }
            assert_eq!(codec_roundtrip(&t, "e\u{301}", false)?, "e\u{301}");
        }
        Ok(())
    }

    #[test]
    fn malformed_metadata_returns_errors() {
        assert!(marked_vowel(None, false, Some(&Value::U32(1))).is_err());
        let result = marked_vowel(None, true, None);
        assert!(result
            .err()
            .unwrap()
            .to_string()
            .contains("merge at index 0"));
    }

    #[test]
    fn zen7_preserves_fill_and_repository_markers() -> Result<()> {
        let markers = [
            "<|fim_prefix|>",
            "<|fim_middle|>",
            "<|fim_suffix|>",
            "<|fim_pad|>",
            "<|repo_name|>",
            "<|file_sep|>",
        ];
        let arch = Value::String("gpt2".into());
        let pre = Value::String("zen7".into());
        let vocab = Value::Array(
            std::iter::once("<|endoftext|>")
                .chain(markers)
                .chain(["<think>", "</think>", "<tool_call>"])
                .map(|s| Value::String(s.into()))
                .collect(),
        );
        let types = Value::Array(vec![Value::I32(3); 10]);
        let merges = Value::Array(Vec::new());
        let eos = Value::U32(0);
        let tokenizer = build_gguf_tokenizer(&[
            ("general.architecture", &arch),
            ("tokenizer.ggml.model", &arch),
            ("tokenizer.ggml.tokens", &vocab),
            ("tokenizer.ggml.eos_token_id", &eos),
            ("tokenizer.ggml.merges", &merges),
            ("tokenizer.ggml.token_type", &types),
            ("tokenizer.ggml.pre", &pre),
        ])?
        .tokenizer;
        let s = markers.concat();
        let enc = tokenizer
            .encode(s.as_str(), false)
            .map_err(anyhow::Error::msg)?;
        assert_eq!(enc.get_ids(), &[1, 2, 3, 4, 5, 6]);
        assert_eq!(
            decode(&tokenizer, &[0, 1, 2, 3, 4, 5, 6, 7, 8, 9], true)?,
            s
        );
        Ok(())
    }

    /// Exercise real artifacts without downloading files during tests. The GGUF reader
    /// only needs the vocabulary and tensor descriptors, not the tensor payload.
    #[test]
    #[ignore = "requires paths in HANZO_TOKENIZER_GGUF and HANZO_TOKENIZER_JSON"]
    fn compare_gguf_with_reference_tokenizer() -> Result<()> {
        let mut f =
            std::io::BufReader::new(std::fs::File::open(std::env::var("HANZO_TOKENIZER_GGUF")?)?);
        let mut readers = [&mut f];
        let content = Content::from_readers(&mut readers)?;
        let tokenizer = convert_gguf_to_hf_tokenizer(&content)?.tokenizer;
        let reference = Tokenizer::from_file(std::env::var("HANZO_TOKENIZER_JSON")?)
            .map_err(anyhow::Error::msg)?;
        let mut samples = vec![get_test_passage()];
        for s in [
            "e\u{301} a\u{308} \u{3b1}\u{301}!",
            "\u{905}\u{928}\u{941}\u{906}\u{928} \u{e44}\u{e17}\u{e22}",
            "def solve():\r\n    return 100_000 + 1\n",
            "<|repo_name|>a/b<|file_sep|>src/main.rs\n<|fim_prefix|>let x = <|fim_suffix|>;<|fim_middle|>",
            "<|im_start|>assistant\n<think>ok</think>\n<tool_call>{}</tool_call><|im_end|>",
        ] {
            samples.push(s.to_owned());
        }
        let markers = reference.get_added_tokens_decoder();
        for token in markers.values() {
            samples.push(format!("A{}B", token.content));
        }
        for passage in samples {
            let a = reference
                .encode(passage.as_str(), false)
                .map_err(anyhow::Error::msg)?;
            let b = tokenizer
                .encode(passage.as_str(), false)
                .map_err(anyhow::Error::msg)?;
            assert_eq!(b.get_ids(), a.get_ids(), "ids for {passage:?}");
            for skip in [false, true] {
                assert_eq!(
                    decode(&tokenizer, b.get_ids(), skip)?,
                    decode(&reference, a.get_ids(), skip)?,
                    "decode for {passage:?}, skip={skip}"
                );
            }
        }
        Ok(())
    }

    #[test]
    fn test_encode_decode_llama() -> Result<()> {
        let conv = synthetic_llama_tokenizer()?;
        assert_eq!(conv.unk.as_deref(), Some("<unk>"));
        assert_eq!(conv.bos.as_deref(), Some("<s>"));
        assert_eq!(conv.eos.as_deref(), Some("</s>"));

        let tokenizer = &conv.tokenizer;
        let passage = get_test_passage();

        // Exact roundtrip across ASCII, newlines, emoji, ZWJ, CJK, and pinyin via ByteFallback.
        let decoded = codec_roundtrip(tokenizer, &passage, false)?;
        assert_eq!(decoded, passage);

        // Verify Unigram picks multi-character subword pieces instead of single bytes.
        let enc = tokenizer
            .encode("Hello, world!", false)
            .map_err(anyhow::Error::msg)?;
        assert_eq!(enc.get_tokens(), &["▁Hello", ",", "▁world", "!"]);
        let enc_fast = tokenizer
            .encode_fast("Hello, world!", false)
            .map_err(anyhow::Error::msg)?;
        assert_eq!(enc_fast.get_ids(), enc.get_ids());
        assert_eq!(
            decode(tokenizer, enc_fast.get_ids(), true)?,
            "Hello, world!"
        );

        // Verify special tokens (BOS/EOS + token_type != 1) are retained vs stripped.
        let hello_id = tokenizer.token_to_id("▁Hello").unwrap();
        let world_id = tokenizer.token_to_id("▁world").unwrap();
        let im_end_id = tokenizer.token_to_id("<|im_end|>").unwrap();
        let with_special = [1u32, hello_id, world_id, im_end_id, 2u32];
        let kept = decode(tokenizer, &with_special, false)?;
        assert!(kept.contains("<s>"), "expected BOS in {kept:?}");
        assert!(kept.contains("<|im_end|>"), "expected special in {kept:?}");
        assert!(kept.contains("</s>"), "expected EOS in {kept:?}");
        let stripped = decode(tokenizer, &with_special, true)?;
        assert_eq!(stripped, "Hello world");

        Ok(())
    }

    #[test]
    fn test_encode_decode_gpt2() -> Result<()> {
        let conv = synthetic_gpt2_tokenizer()?;
        assert_eq!(conv.bos.as_deref(), Some("<|endoftext|>"));
        assert_eq!(conv.eos.as_deref(), Some("<|endoftext|>"));
        assert_eq!(conv.unk.as_deref(), Some("<|unk|>"));

        let tokenizer = &conv.tokenizer;
        let passage = get_test_passage();

        // Exact roundtrip across ASCII, newlines, emoji, ZWJ, CJK, and pinyin via ByteLevel.
        let decoded = codec_roundtrip(tokenizer, &passage, false)?;
        assert_eq!(decoded, passage);

        // Verify BPE merges are applied in priority order.
        let enc = tokenizer
            .encode("Hello, world!", false)
            .map_err(anyhow::Error::msg)?;
        assert_eq!(enc.get_tokens(), &["Hello", ",", "Ġworld", "!"]);
        let enc_fast = tokenizer
            .encode_fast("Hello, world!", false)
            .map_err(anyhow::Error::msg)?;
        assert_eq!(enc_fast.get_ids(), enc.get_ids());
        assert_eq!(
            decode(tokenizer, enc_fast.get_ids(), true)?,
            "Hello, world!"
        );

        // Verify special tokens are retained vs stripped on decode.
        let hello_id = tokenizer.token_to_id("Hello").unwrap();
        let world_id = tokenizer.token_to_id("Ġworld").unwrap();
        let pad_id = tokenizer.token_to_id("<|pad|>").unwrap();
        let with_special = [0u32, hello_id, world_id, pad_id, 0u32];
        let kept = decode(tokenizer, &with_special, false)?;
        assert!(kept.contains("<|endoftext|>"), "expected EOS in {kept:?}");
        assert!(kept.contains("<|pad|>"), "expected <|pad|> in {kept:?}");
        let stripped = decode(tokenizer, &with_special, true)?;
        assert_eq!(stripped, "Hello world");

        Ok(())
    }

    #[test]
    fn test_invalid_gguf_tokenizer_metadata_errors() {
        let arch = Value::String("llama".to_string());
        let model = Value::String("llama".to_string());
        let tokens = Value::Array(vec![Value::String("<unk>".to_string())]);
        let scores = Value::Array(vec![Value::F32(0.0)]);
        let bad_eos = Value::U32(99);

        let err = build_gguf_tokenizer(&[
            ("general.architecture", &arch),
            ("tokenizer.ggml.model", &model),
            ("tokenizer.ggml.tokens", &tokens),
            ("tokenizer.ggml.scores", &scores),
            ("tokenizer.ggml.eos_token_id", &bad_eos),
        ])
        .err()
        .expect("out-of-bounds eos_token_id must error");
        assert!(
            err.to_string().contains("out of bounds"),
            "unexpected error: {err}"
        );

        let unsupported = Value::String("unsupported_model".to_string());
        let ok_eos = Value::U32(0);
        let err = build_gguf_tokenizer(&[
            ("general.architecture", &arch),
            ("tokenizer.ggml.model", &unsupported),
            ("tokenizer.ggml.tokens", &tokens),
            ("tokenizer.ggml.eos_token_id", &ok_eos),
        ])
        .err()
        .expect("unsupported tokenizer model must error");
        assert!(
            err.to_string().contains("not supported"),
            "unexpected error: {err}"
        );
    }

    #[test]
    fn test_encode_decode_t5_unigram_and_trailing_score_padding() -> Result<()> {
        let arch = Value::String("llama".to_string());
        let model = Value::String("t5".to_string());
        let tokens = Value::Array(vec![
            Value::String("<s>".to_string()),
            Value::String("<pad>".to_string()),
            Value::String("</s>".to_string()),
            Value::String("<unk>".to_string()),
            Value::String("▁hello".to_string()),
            Value::String("▁world".to_string()),
            Value::String("<mask>".to_string()),
        ]);
        // Deliberately omit the trailing added-token score for `<mask>` to ensure vocab is not truncated.
        let scores = Value::Array(vec![
            Value::F32(0.0),
            Value::F32(0.0),
            Value::F32(0.0),
            Value::F32(0.0),
            Value::F32(-1.0),
            Value::F32(-1.0),
        ]);
        let types = Value::Array(vec![
            Value::I32(3),
            Value::I32(3),
            Value::I32(3),
            Value::I32(2),
            Value::I32(1),
            Value::I32(1),
            Value::I32(3),
        ]);
        let bos_id = Value::U32(0);
        let eos_id = Value::U32(2);
        let unk_id = Value::U32(3);

        let conv = build_gguf_tokenizer(&[
            ("general.architecture", &arch),
            ("tokenizer.ggml.model", &model),
            ("tokenizer.ggml.tokens", &tokens),
            ("tokenizer.ggml.scores", &scores),
            ("tokenizer.ggml.token_type", &types),
            ("tokenizer.ggml.bos_token_id", &bos_id),
            ("tokenizer.ggml.eos_token_id", &eos_id),
            ("tokenizer.ggml.unknown_token_id", &unk_id),
        ])?;

        assert_eq!(conv.bos.as_deref(), Some("<s>"));
        assert_eq!(conv.eos.as_deref(), Some("</s>"));
        assert_eq!(conv.unk.as_deref(), Some("<unk>"));
        assert_eq!(conv.tokenizer.token_to_id("<mask>"), Some(6));

        let enc = conv
            .tokenizer
            .encode("hello world", false)
            .map_err(anyhow::Error::msg)?;
        assert_eq!(enc.get_tokens(), &["▁hello", "▁world"]);
        assert_eq!(decode(&conv.tokenizer, enc.get_ids(), true)?, "hello world");
        Ok(())
    }
}

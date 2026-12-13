use std::sync::Arc;

use anyhow::Result;
use llguidance::{api::TopLevelGrammar, ParserFactory};
use tokenizers::Tokenizer;

use crate::Constraint;

pub fn build_llg_factory(tokenizer: Tokenizer, eos_tok: Option<u32>) -> Result<Arc<ParserFactory>> {
    // Collect special token info before from_tokenizer() consumes the tokenizer.
    let added_special: Vec<(u32, String)> = tokenizer
        .get_added_tokens_decoder()
        .into_iter()
        .filter(|(_, at)| at.special)
        .map(|(id, at)| (id, at.content))
        .collect();

    let bt = toktrie_hf_tokenizers::ByteTokenizer::from_tokenizer(tokenizer)?;
    let mut info = bt.tokrx_info();
    let mut token_bytes = bt.token_bytes();
    // Align LLGuidance's EOS token with the pipeline's chat/generation EOS token (e.g.
    // `<|im_end|>` on Zen 7 rather than `<|endoftext|>`), so grammar termination emits
    // a token in `eos_tok` instead of looping an unrecognized EOS until `max_tokens`.
    if let Some(eos) = eos_tok {
        if (eos as usize) < token_bytes.len() {
            info.tok_eos = eos;
        }
    }

    // Fix up special tokens that from_tokenizer() may have missed.
    // Tekken tokenizers add special tokens to the BPE base vocab first, which can
    // prevent the toktrie builder from applying the SPECIAL_TOKEN_MARKER prefix.
    for (id, content) in &added_special {
        let idx = *id as usize;
        if idx < token_bytes.len()
            && (token_bytes[idx].is_empty()
                || token_bytes[idx][0] != toktrie::TokTrie::SPECIAL_TOKEN_MARKER)
        {
            let mut bytes = content.as_bytes().to_vec();
            bytes.insert(0, toktrie::TokTrie::SPECIAL_TOKEN_MARKER);
            token_bytes[idx] = bytes;
        }
    }

    let tok_trie = toktrie::TokTrie::from(&info, &token_bytes);
    let env = toktrie_hf_tokenizers::ByteTokenizerEnv {
        tokenizer: bt,
        tok_trie,
    }
    .to_env();
    let factory = ParserFactory::new_simple(&env)?;
    Ok(Arc::new(factory))
}

pub fn llg_grammar_from_constraint(constraint: &Constraint) -> Result<Option<TopLevelGrammar>> {
    let grm = match constraint {
        Constraint::Regex(regex) => TopLevelGrammar::from_regex(regex),
        Constraint::Lark(lark) => TopLevelGrammar::from_lark(lark.clone()),
        Constraint::JsonSchema(value) => TopLevelGrammar::from_json_schema(value.clone()),
        Constraint::Llguidance(value) => value.clone(),
        Constraint::None => return Ok(None),
    };
    Ok(Some(grm))
}

pub fn constraint_from_llg_grammar(
    factory: &ParserFactory,
    grm: TopLevelGrammar,
) -> Result<llguidance::Matcher> {
    let parser = factory.create_parser(grm)?;
    Ok(llguidance::Matcher::new(Ok(parser)))
}

#[cfg(test)]
mod tests {
    use super::build_llg_factory;
    use tokenizers::Tokenizer;

    fn test_tokenizer_with_two_eos() -> (Tokenizer, u32, u32) {
        let vocab = serde_json::json!({
            "a": 0, "{": 1, "}": 2,
            "<|endoftext|>": 3,
            "<|im_end|>": 4
        });
        let special = |id: u32, content: &str| {
            serde_json::json!({
                "id": id,
                "content": content,
                "single_word": false,
                "lstrip": false,
                "rstrip": false,
                "normalized": false,
                "special": true
            })
        };
        let byte_level = serde_json::json!({
            "type": "ByteLevel",
            "add_prefix_space": false,
            "trim_offsets": true,
            "use_regex": true
        });
        let tok: Tokenizer = serde_json::json!({
            "version": "1.0",
            "truncation": null,
            "padding": null,
            "added_tokens": [special(3, "<|endoftext|>"), special(4, "<|im_end|>")],
            "normalizer": null,
            "pre_tokenizer": byte_level,
            "post_processor": null,
            "decoder": byte_level,
            "model": {"type": "BPE", "vocab": vocab, "merges": []}
        })
        .to_string()
        .parse()
        .unwrap();
        (tok, 3, 4)
    }

    #[test]
    fn build_llg_factory_aligns_eos_with_chat_eos() {
        let (tok, default_eos, im_end) = test_tokenizer_with_two_eos();

        let aligned = build_llg_factory(tok.clone(), Some(im_end)).unwrap();
        assert_eq!(aligned.tok_env().tok_trie().eos_token(), im_end);

        let unaligned = build_llg_factory(tok.clone(), None).unwrap();
        assert_eq!(unaligned.tok_env().tok_trie().eos_token(), default_eos);

        let oob = build_llg_factory(tok, Some(999_999)).unwrap();
        assert_eq!(oob.tok_env().tok_trie().eos_token(), default_eos);
    }
}

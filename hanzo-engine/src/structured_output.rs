//! Strict JSON Schema validation for structured output responses.
//!
//! When a request specifies `response_format: { type: "json_schema" | "json_object" }`
//! (or a JSON Schema grammar), grammar-constrained decoding forces tokens directly into
//! `message.content` (never `reasoning_content`). This module validates the finalized
//! `content` against the requested schema so truncated (`max_tokens`), empty, or
//! non-conforming structured outputs surface an explicit error instead of silently
//! returning HTTP 200 with invalid JSON.

use serde_json::Value;

/// Prefix carried by structured-output validation errors returned as `Response::ModelError`.
pub const STRUCTURED_OUTPUT_INVALID_PREFIX: &str = "structured output validation failed:";

const MAX_SCHEMA_DEPTH: usize = 64;

/// Validates `content` against `schema`.
///
/// Returns `Ok(())` only when `content` is non-empty valid JSON that satisfies `schema`.
/// Returns `Err(message)` prefixed with [`STRUCTURED_OUTPUT_INVALID_PREFIX`] otherwise.
pub fn validate_structured_json(content: Option<&str>, schema: &Value) -> Result<(), String> {
    let raw = match content {
        Some(s) if !s.trim().is_empty() => s.trim(),
        _ => {
            return Err(format!(
                "{STRUCTURED_OUTPUT_INVALID_PREFIX} model produced empty content (expected valid JSON matching schema)"
            ));
        }
    };

    let parsed: Value = serde_json::from_str(raw).map_err(|e| {
        format!("{STRUCTURED_OUTPUT_INVALID_PREFIX} output is not valid or complete JSON ({e})")
    })?;

    validate_value(schema, schema, &parsed, "$", 0)
        .map_err(|reason| format!("{STRUCTURED_OUTPUT_INVALID_PREFIX} {reason}"))
}

fn resolve_ref<'a>(root: &'a Value, reference: &str) -> Result<&'a Value, String> {
    if reference == "#" {
        return Ok(root);
    }
    let Some(pointer) = reference.strip_prefix('#') else {
        return Err(format!("unsupported external $ref `{reference}`"));
    };
    root.pointer(pointer)
        .ok_or_else(|| format!("unresolved JSON Schema $ref `{reference}`"))
}

fn validate_value(
    root: &Value,
    schema: &Value,
    value: &Value,
    path: &str,
    depth: usize,
) -> Result<(), String> {
    if depth > MAX_SCHEMA_DEPTH {
        return Err(format!("{path}: schema recursion depth exceeded"));
    }

    match schema {
        Value::Bool(true) => return Ok(()),
        Value::Bool(false) => return Err(format!("{path}: value disallowed by false schema")),
        Value::Object(_) => {}
        _ => return Ok(()),
    }

    let obj = schema.as_object().unwrap();

    if let Some(reference) = obj.get("$ref").and_then(Value::as_str) {
        let target = resolve_ref(root, reference)?;
        validate_value(root, target, value, path, depth + 1)?;
    }

    if let Some(expected) = obj.get("const") {
        if value != expected {
            return Err(format!("{path}: expected const {expected}, got {value}"));
        }
    }

    if let Some(allowed) = obj.get("enum").and_then(Value::as_array) {
        if !allowed.iter().any(|candidate| candidate == value) {
            return Err(format!("{path}: value {value} is not in enum {allowed:?}"));
        }
    }

    let nullable = obj
        .get("nullable")
        .and_then(Value::as_bool)
        .unwrap_or(false);

    if let Some(ty) = obj.get("type") {
        if !(nullable && value.is_null()) && !matches_type(value, ty) {
            return Err(format!(
                "{path}: expected type {ty}, got {}",
                json_type_name(value)
            ));
        }
    }

    if let Some(all_of) = obj.get("allOf").and_then(Value::as_array) {
        for sub in all_of {
            validate_value(root, sub, value, path, depth + 1)?;
        }
    }

    if let Some(any_of) = obj.get("anyOf").and_then(Value::as_array) {
        if !any_of
            .iter()
            .any(|sub| validate_value(root, sub, value, path, depth + 1).is_ok())
        {
            return Err(format!("{path}: value did not match anyOf schema branch"));
        }
    }

    if let Some(one_of) = obj.get("oneOf").and_then(Value::as_array) {
        let matches = one_of
            .iter()
            .filter(|sub| validate_value(root, sub, value, path, depth + 1).is_ok())
            .count();
        if matches != 1 {
            return Err(format!(
                "{path}: expected exactly 1 oneOf branch match, got {matches}"
            ));
        }
    }

    if let Some(not_schema) = obj.get("not") {
        if validate_value(root, not_schema, value, path, depth + 1).is_ok() {
            return Err(format!("{path}: value matched disallowed `not` schema"));
        }
    }

    match value {
        Value::Object(map) => {
            if let Some(required) = obj.get("required").and_then(Value::as_array) {
                for key in required.iter().filter_map(Value::as_str) {
                    if !map.contains_key(key) {
                        return Err(format!("{path}: missing required property `{key}`"));
                    }
                }
            }

            let properties = obj.get("properties").and_then(Value::as_object);
            if let Some(props) = properties {
                for (key, prop_schema) in props {
                    if let Some(prop_val) = map.get(key) {
                        let child_path = format!("{path}.{key}");
                        validate_value(root, prop_schema, prop_val, &child_path, depth + 1)?;
                    }
                }
            }

            if let Some(additional) = obj.get("additionalProperties") {
                for (key, prop_val) in map {
                    let is_declared = properties.is_some_and(|p| p.contains_key(key));
                    if is_declared {
                        continue;
                    }
                    match additional {
                        Value::Bool(false) => {
                            return Err(format!("{path}: unexpected additional property `{key}`"));
                        }
                        Value::Bool(true) => {}
                        sub_schema => {
                            let child_path = format!("{path}.{key}");
                            validate_value(root, sub_schema, prop_val, &child_path, depth + 1)?;
                        }
                    }
                }
            }
        }
        Value::Array(items) => {
            if let Some(min_items) = obj.get("minItems").and_then(Value::as_u64) {
                if (items.len() as u64) < min_items {
                    return Err(format!(
                        "{path}: array length {} is less than minItems {min_items}",
                        items.len()
                    ));
                }
            }
            if let Some(max_items) = obj.get("maxItems").and_then(Value::as_u64) {
                if (items.len() as u64) > max_items {
                    return Err(format!(
                        "{path}: array length {} exceeds maxItems {max_items}",
                        items.len()
                    ));
                }
            }
            if obj.get("uniqueItems").and_then(Value::as_bool) == Some(true) {
                for i in 0..items.len() {
                    if items[i + 1..].contains(&items[i]) {
                        return Err(format!("{path}: duplicate array items violate uniqueItems"));
                    }
                }
            }
            if let Some(item_schema) = obj.get("items") {
                for (idx, item) in items.iter().enumerate() {
                    let child_path = format!("{path}[{idx}]");
                    validate_value(root, item_schema, item, &child_path, depth + 1)?;
                }
            }
        }
        Value::String(s) => {
            let char_len = s.chars().count() as u64;
            if let Some(min_len) = obj.get("minLength").and_then(Value::as_u64) {
                if char_len < min_len {
                    return Err(format!(
                        "{path}: string length {char_len} is less than minLength {min_len}"
                    ));
                }
            }
            if let Some(max_len) = obj.get("maxLength").and_then(Value::as_u64) {
                if char_len > max_len {
                    return Err(format!(
                        "{path}: string length {char_len} exceeds maxLength {max_len}"
                    ));
                }
            }
        }
        Value::Number(n) => {
            if let Some(val) = n.as_f64() {
                if let Some(min) = obj.get("minimum").and_then(Value::as_f64) {
                    if val < min {
                        return Err(format!("{path}: {val} is less than minimum {min}"));
                    }
                }
                if let Some(max) = obj.get("maximum").and_then(Value::as_f64) {
                    if val > max {
                        return Err(format!("{path}: {val} exceeds maximum {max}"));
                    }
                }
                if let Some(min) = obj.get("exclusiveMinimum").and_then(Value::as_f64) {
                    if val <= min {
                        return Err(format!(
                            "{path}: {val} must be greater than exclusiveMinimum {min}"
                        ));
                    }
                }
                if let Some(max) = obj.get("exclusiveMaximum").and_then(Value::as_f64) {
                    if val >= max {
                        return Err(format!(
                            "{path}: {val} must be less than exclusiveMaximum {max}"
                        ));
                    }
                }
            }
        }
        Value::Bool(_) | Value::Null => {}
    }

    Ok(())
}

fn matches_type(value: &Value, ty: &Value) -> bool {
    match ty {
        Value::String(single) => matches_single_type(value, single),
        Value::Array(types) => types
            .iter()
            .filter_map(Value::as_str)
            .any(|single| matches_single_type(value, single)),
        _ => true,
    }
}

fn matches_single_type(value: &Value, ty: &str) -> bool {
    match ty {
        "object" => value.is_object(),
        "array" => value.is_array(),
        "string" => value.is_string(),
        "boolean" => value.is_boolean(),
        "null" => value.is_null(),
        "number" => value.is_number(),
        "integer" => match value {
            Value::Number(n) => {
                n.is_i64()
                    || n.is_u64()
                    || n.as_f64()
                        .is_some_and(|f| f.is_finite() && f.fract() == 0.0)
            }
            _ => false,
        },
        _ => true,
    }
}

fn json_type_name(value: &Value) -> &'static str {
    match value {
        Value::Null => "null",
        Value::Bool(_) => "boolean",
        Value::Number(_) => "number",
        Value::String(_) => "string",
        Value::Array(_) => "array",
        Value::Object(_) => "object",
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn quote_card_schema() -> Value {
        json!({
            "type": "object",
            "properties": {
                "symbol": { "type": "string" },
                "price": { "type": "number" },
                "stance": { "type": "string", "enum": ["bull", "bear", "neutral"] }
            },
            "required": ["symbol", "price", "stance"],
            "additionalProperties": false
        })
    }

    #[test]
    fn valid_quote_card_passes() {
        let out = r#"{"symbol":"AAPL","price":225.5,"stance":"bull"}"#;
        assert!(validate_structured_json(Some(out), &quote_card_schema()).is_ok());
    }

    #[test]
    fn empty_or_none_content_fails_explicitly() {
        let err_none = validate_structured_json(None, &quote_card_schema()).unwrap_err();
        assert!(err_none.starts_with(STRUCTURED_OUTPUT_INVALID_PREFIX));
        let err_blank = validate_structured_json(Some("   "), &quote_card_schema()).unwrap_err();
        assert!(err_blank.starts_with(STRUCTURED_OUTPUT_INVALID_PREFIX));
    }

    #[test]
    fn truncated_or_malformed_json_fails_explicitly() {
        let truncated = r#"{"symbol":"AAPL","price":225."#;
        let err = validate_structured_json(Some(truncated), &quote_card_schema()).unwrap_err();
        assert!(err.starts_with(STRUCTURED_OUTPUT_INVALID_PREFIX));
        assert!(err.contains("not valid or complete JSON"));
    }

    #[test]
    fn schema_violations_are_caught() {
        let schema = quote_card_schema();
        // Missing required field
        assert!(
            validate_structured_json(Some(r#"{"symbol":"AAPL","price":225.5}"#), &schema).is_err()
        );
        // Invalid enum value
        assert!(validate_structured_json(
            Some(r#"{"symbol":"AAPL","price":225.5,"stance":"moon"}"#),
            &schema
        )
        .is_err());
        // Extra property when additionalProperties: false
        assert!(validate_structured_json(
            Some(r#"{"symbol":"AAPL","price":225.5,"stance":"bull","extra":1}"#),
            &schema
        )
        .is_err());
        // Wrong property type
        assert!(validate_structured_json(
            Some(r#"{"symbol":"AAPL","price":"225.5","stance":"bull"}"#),
            &schema
        )
        .is_err());
    }

    #[test]
    fn supports_refs_nested_arrays_and_union_types() {
        let schema = json!({
            "$defs": {
                "Item": {
                    "type": "object",
                    "properties": {
                        "name": { "type": "string", "minLength": 1 },
                        "qty": { "type": "integer", "minimum": 1 },
                        "note": { "type": ["string", "null"] }
                    },
                    "required": ["name", "qty"],
                    "additionalProperties": false
                }
            },
            "type": "object",
            "properties": {
                "items": {
                    "type": "array",
                    "items": { "$ref": "#/$defs/Item" },
                    "minItems": 1
                }
            },
            "required": ["items"],
            "additionalProperties": false
        });
        assert!(validate_structured_json(
            Some(r#"{"items":[{"name":"apple","qty":2,"note":null}]}"#),
            &schema
        )
        .is_ok());
        assert!(validate_structured_json(
            Some(r#"{"items":[{"name":"apple","qty":2.5}]}"#),
            &schema
        )
        .is_err());
        assert!(validate_structured_json(Some(r#"{"items":[]}"#), &schema).is_err());
    }
}

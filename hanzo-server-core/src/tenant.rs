//! The org a request runs as: its prefix-cache partition and the owner of what it stores.

use axum::http::HeaderMap;
use hanzo_engine::Request;

/// The caller's org, set by the gateway in front of the engine from the validated principal.
pub const ORG_HEADER: &str = "x-org-id";

/// The caller's org, which owns whatever the request stores and is the only org that can read it.
pub fn org(headers: &HeaderMap) -> Option<String> {
    headers
        .get(ORG_HEADER)
        .and_then(|v| v.to_str().ok())
        .map(str::trim)
        .filter(|org| !org.is_empty())
        .map(str::to_owned)
}

/// The cache salt for a request: its caller's org, then the salt the request asked for within
/// that org. Both parts are encoded together so a requested salt can never equal another org's.
pub fn cache_salt(headers: &HeaderMap, requested: Option<String>) -> Option<String> {
    salt(org(headers).as_deref(), requested)
}

/// [`cache_salt`] for an org already read with [`org`].
pub fn salt(org: Option<&str>, requested: Option<String>) -> Option<String> {
    let requested = requested.filter(|salt| !salt.is_empty());
    if org.is_none() && requested.is_none() {
        return None;
    }
    Some(serde_json::json!([org, requested]).to_string())
}

/// Authorized programmable memory bank namespaces derived from the gateway-validated caller org.
///
/// - Authenticated org (`Some(org)`): authorizes `org/{org}`, `tenant/{org}`, exact `{org}` (only
///   when `org` contains no path separator `/`), and shared `"public"` banks.
/// - Unauthenticated caller (`None`): fails closed to `["public"]` only so private tenant banks
///   are never readable without an authenticated principal.
pub fn memory_namespaces(org: Option<&str>) -> Vec<String> {
    let mut namespaces = vec!["public".to_owned()];
    if let Some(org) = org.map(str::trim).filter(|o| !o.is_empty()) {
        namespaces.push(format!("org/{org}"));
        namespaces.push(format!("tenant/{org}"));
        if !org.contains('/') && org != "public" {
            namespaces.push(org.to_owned());
        }
    }
    namespaces
}

/// Puts `request` in the prefix-cache partition `salt` from [`cache_salt`] and fails closed on
/// programmable memory namespaces (`["public"]`) if not already scoped by [`partition_for_org`].
pub fn partition(request: &mut Request, salt: Option<String>) {
    if let Request::Normal(request) = request {
        request.cache_salt = salt;
        if request.memory_namespaces.is_none() {
            request.memory_namespaces = Some(memory_namespaces(None));
        }
    }
}

/// Puts `request` in both the prefix-cache partition AND authorized programmable memory namespace
/// scope derived from an already-validated caller `org`.
pub fn partition_for_org(request: &mut Request, org: Option<&str>, requested_salt: Option<String>) {
    if let Request::Normal(request) = request {
        request.cache_salt = salt(org, requested_salt);
        request.memory_namespaces = Some(memory_namespaces(org));
    }
}

/// Convenience wrapper around [`partition_for_org`] reading `x-org-id` directly from `headers`.
pub fn partition_for_headers(
    request: &mut Request,
    headers: &HeaderMap,
    requested_salt: Option<String>,
) {
    let caller_org = org(headers);
    partition_for_org(request, caller_org.as_deref(), requested_salt);
}

#[cfg(test)]
mod tests {
    use super::*;
    use hanzo_engine::{NormalRequest, RequestMessage, SamplingParams};

    fn from(org: &str) -> HeaderMap {
        let mut headers = HeaderMap::new();
        headers.insert(ORG_HEADER, org.parse().unwrap());
        headers
    }

    #[test]
    fn the_org_is_trimmed_and_never_empty() {
        assert_eq!(org(&from(" acme ")), Some("acme".into()));
        assert_eq!(org(&from(" ")), None);
        assert_eq!(org(&HeaderMap::new()), None);
    }

    #[test]
    fn no_org_and_no_salt_shares_the_unsalted_cache() {
        assert_eq!(cache_salt(&HeaderMap::new(), None), None);
        assert_eq!(cache_salt(&from(" "), Some(String::new())), None);
    }

    #[test]
    fn orgs_are_partitioned() {
        let acme = cache_salt(&from("acme"), None);
        assert!(acme.is_some());
        assert_ne!(acme, cache_salt(&from("evil"), None));
        assert_eq!(acme, cache_salt(&from("acme"), None));
    }

    #[test]
    fn a_requested_salt_cannot_reach_another_org() {
        let acme = cache_salt(&from("acme"), None);
        let forged = [
            cache_salt(&HeaderMap::new(), Some("acme".into())),
            cache_salt(&HeaderMap::new(), acme.clone()),
            cache_salt(&from("evil"), Some("acme".into())),
            cache_salt(&from("evil"), acme.clone()),
        ];
        for salt in forged {
            assert_ne!(salt, acme);
        }
    }

    #[test]
    fn a_requested_salt_narrows_within_the_org() {
        let base = cache_salt(&from("acme"), None);
        let narrowed = cache_salt(&from("acme"), Some("user-7".into()));
        assert_ne!(narrowed, base);
        assert_eq!(narrowed, cache_salt(&from("acme"), Some("user-7".into())));
    }

    #[test]
    fn memory_namespaces_derived_from_validated_org_and_fail_closed() {
        let (tx, _rx) = tokio::sync::mpsc::channel(1);
        let make_req = || {
            Request::Normal(Box::new(NormalRequest::new_simple(
                RequestMessage::Completion {
                    text: "hi".into(),
                    echo_prompt: false,
                    best_of: None,
                },
                SamplingParams::deterministic(),
                tx.clone(),
                0,
                None,
                None,
            )))
        };

        // 1. Unauthenticated caller fails closed to ["public"] only.
        let mut unauth = make_req();
        partition_for_headers(&mut unauth, &HeaderMap::new(), None);
        let Request::Normal(unauth_req) = unauth else {
            unreachable!();
        };
        assert_eq!(unauth_req.memory_namespaces, Some(vec!["public".into()]));

        // 2. Authenticated org gets org/{id}, tenant/{id}, {id}, and public — never another org!
        let mut acme = make_req();
        partition_for_headers(&mut acme, &from("acme"), Some("sess-1".into()));
        let Request::Normal(acme_req) = acme else {
            unreachable!();
        };
        let acme_ns = acme_req.memory_namespaces.expect("acme namespaces");
        assert!(acme_ns.contains(&"public".to_owned()));
        assert!(acme_ns.contains(&"org/acme".to_owned()));
        assert!(acme_ns.contains(&"tenant/acme".to_owned()));
        assert!(acme_ns.contains(&"acme".to_owned()));
        assert!(!acme_ns.contains(&"tenant/evil".to_owned()));
        assert!(acme_req.cache_salt.is_some());

        // 3. Forged requested salt cannot expand memory namespaces to another org.
        let mut evil = make_req();
        partition_for_headers(&mut evil, &from("evil"), Some("acme".into()));
        let Request::Normal(evil_req) = evil else {
            unreachable!();
        };
        let evil_ns = evil_req.memory_namespaces.expect("evil namespaces");
        assert!(!evil_ns.contains(&"tenant/acme".to_owned()));
        assert!(!evil_ns.contains(&"org/acme".to_owned()));
        assert!(!evil_ns.contains(&"acme".to_owned()));
    }
}

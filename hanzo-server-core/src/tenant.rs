//! The org a request runs as: its prefix-cache partition and the owner of what it stores.

use axum::http::HeaderMap;
use hanzo_engine::Request;

/// The caller's org, set by the gateway in front of the engine from the validated principal.
pub const ORG_HEADER: &str = "x-org-id";

/// The caller's requested project scope (`[A-Za-z0-9._-]`, 1..=64 chars).
/// Never trusted on its own: [`authorized_project`] binds it to an authenticated principal
/// (`x-org-id` / valid admin bearer / gateway-injected `x-hanzo-authorized-projects` allowlist).
pub const PROJECT_HEADER: &str = "x-project-id";

/// Comma-separated list of project IDs authorized for the authenticated principal (set by the
/// gateway from verified membership). When present, `x-project-id` must be an exact member.
pub const AUTHORIZED_PROJECTS_HEADER: &str = "x-hanzo-authorized-projects";

/// The caller's org, which owns whatever the request stores and is the only org that can read it.
pub fn org(headers: &HeaderMap) -> Option<String> {
    headers
        .get(ORG_HEADER)
        .and_then(|v| v.to_str().ok())
        .map(str::trim)
        .filter(|org| !org.is_empty())
        .map(str::to_owned)
}

/// Syntactically validated `x-project-id` header value (does NOT check principal authorization;
/// use [`authorized_project`] for request routing and memory scope authorization).
pub fn project(headers: &HeaderMap) -> Option<String> {
    headers
        .get(PROJECT_HEADER)
        .and_then(|v| v.to_str().ok())
        .map(str::trim)
        .filter(|p| is_valid_project_id(p))
        .map(str::to_owned)
}

/// Parse the gateway-injected `x-hanzo-authorized-projects` allowlist (if present).
pub fn authorized_projects_allowlist(headers: &HeaderMap) -> Option<Vec<String>> {
    headers
        .get(AUTHORIZED_PROJECTS_HEADER)
        .and_then(|v| v.to_str().ok())
        .map(|raw| {
            raw.split(',')
                .map(str::trim)
                .filter(|p| is_valid_project_id(p))
                .map(str::to_owned)
                .collect()
        })
}

/// Resolve the caller's **authorized** project scope (fail-closed):
///
/// 1. `x-project-id` must pass strict syntax validation ([`is_valid_project_id`]).
/// 2. If `x-hanzo-authorized-projects` is present, `x-project-id` MUST appear in that allowlist
///    (spoofed project IDs outside membership are rejected even for authenticated orgs).
/// 3. Otherwise, an authenticated principal (`x-org-id`, or a valid memory-admin bearer token) or
///    explicit local single-user opt-in (`ENGINE_ALLOW_LOCAL_PROJECT_HEADER=1`) is required.
/// 4. Unauthenticated callers with a raw `x-project-id` fail closed to `None` (`["public"]` only).
pub fn authorized_project(headers: &HeaderMap) -> Option<String> {
    let requested = project(headers)?;
    if let Some(allowlist) = authorized_projects_allowlist(headers) {
        return allowlist.iter().any(|p| p == &requested).then_some(requested);
    }
    let has_org = org(headers).is_some();
    let has_admin = crate::memory_banks::authorize_memory_admin(headers).is_ok();
    let local_opt_in = hanzo_engine::engine_env_var(
        "ENGINE_ALLOW_LOCAL_PROJECT_HEADER",
        "HANZO_ALLOW_LOCAL_PROJECT_HEADER",
    )
    .ok()
    .is_some_and(|v| matches!(v.trim(), "1" | "true" | "TRUE" | "yes"));
    if has_org || has_admin || local_opt_in {
        Some(requested)
    } else {
        None
    }
}

/// Strictly validate a project ID (`[A-Za-z0-9._-]`, 1..=64 chars, no `..`).
pub fn is_valid_project_id(id: &str) -> bool {
    !id.is_empty()
        && id.len() <= 64
        && !id.contains("..")
        && id
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'.' | b'_' | b'-'))
}

/// Canonical private namespace for a project's `.hmem` memory bank.
///
/// Always private by default — never `"public"`. Identical project IDs across distinct
/// organizations map to disjoint namespaces (`org/<o>/project/<p>`).
pub fn project_namespace(org: Option<&str>, project_id: &str) -> String {
    match org.map(str::trim).filter(|o| !o.is_empty()) {
        Some(o) => format!("org/{o}/project/{project_id}"),
        None => format!("project/{project_id}"),
    }
}

/// Organization-qualified, revision-specific virtual SKU identifier for a project's
/// `CompressedDeltaBundle`, preventing collisions across organizations with identical project IDs
/// and across concurrent revisions during atomic hot-swap/rollback.
pub fn project_delta_sku(org: Option<&str>, project_id: &str, revision: &str) -> String {
    match org.map(str::trim).filter(|o| !o.is_empty()) {
        Some(o) => format!("org:{o}:project:{project_id}:rev:{revision}"),
        None => format!("local:project:{project_id}:rev:{revision}"),
    }
}

/// The cache salt for a request: its caller's org, authorized project, then the requested salt.
pub fn cache_salt(headers: &HeaderMap, requested: Option<String>) -> Option<String> {
    salt_for_project(
        org(headers).as_deref(),
        authorized_project(headers).as_deref(),
        requested,
    )
}

/// [`cache_salt`] for an org already read with [`org`].
pub fn salt(org: Option<&str>, requested: Option<String>) -> Option<String> {
    let requested = requested.filter(|salt| !salt.is_empty());
    if org.is_none() && requested.is_none() {
        return None;
    }
    Some(serde_json::json!([org, requested]).to_string())
}

/// Prefix-cache salt binding caller org, optional project scope, and requested salt.
/// When `project` is `None`, matches [`salt`] verbatim for backwards compatibility.
pub fn salt_for_project(
    org: Option<&str>,
    project: Option<&str>,
    requested: Option<String>,
) -> Option<String> {
    let project = project.map(str::trim).filter(|p| is_valid_project_id(p));
    let Some(project) = project else {
        return salt(org, requested);
    };
    let requested = requested.filter(|s| !s.is_empty());
    Some(serde_json::json!([org, format!("project/{project}"), requested]).to_string())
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

/// Authorized programmable memory bank namespaces for `(org, project)`.
///
/// - Project banks live in `project/{project}` (local single-org) or `org/{org}/project/{project}`
///   (multi-org) and are NEVER authorized for any other project or for unscoped callers.
pub fn memory_namespaces_for_project(org: Option<&str>, project: Option<&str>) -> Vec<String> {
    let mut namespaces = memory_namespaces(org);
    if let Some(p) = project.map(str::trim).filter(|p| is_valid_project_id(p)) {
        namespaces.push(project_namespace(org, p));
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

/// Convenience wrapper reading `x-org-id` and principal-verified [`authorized_project`] from
/// `headers` to partition both prefix-cache salt and authorized programmable memory namespaces.
pub fn partition_for_headers(
    request: &mut Request,
    headers: &HeaderMap,
    requested_salt: Option<String>,
) {
    let caller_org = org(headers);
    let caller_project = authorized_project(headers);
    if let Request::Normal(req) = request {
        req.cache_salt = salt_for_project(
            caller_org.as_deref(),
            caller_project.as_deref(),
            requested_salt,
        );
        req.memory_namespaces = Some(memory_namespaces_for_project(
            caller_org.as_deref(),
            caller_project.as_deref(),
        ));
    }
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

    #[test]
    fn project_headers_isolate_memory_namespaces_and_cache_salt() {
        // 1. Unauthenticated spoofed `x-project-id` fails closed (returns None, public-only).
        let mut h_spoof = HeaderMap::new();
        h_spoof.insert(PROJECT_HEADER, "proj-alpha".parse().unwrap());
        assert_eq!(authorized_project(&h_spoof), None);
        assert_eq!(cache_salt(&h_spoof, None), None);

        // 2. Authenticated org + allowlist rejects spoofed project outside membership.
        let mut h_org_spoof = HeaderMap::new();
        h_org_spoof.insert(ORG_HEADER, "acme".parse().unwrap());
        h_org_spoof.insert(AUTHORIZED_PROJECTS_HEADER, "proj-beta".parse().unwrap());
        h_org_spoof.insert(PROJECT_HEADER, "proj-alpha".parse().unwrap());
        assert_eq!(authorized_project(&h_org_spoof), None);

        // 3. Authenticated org + allowlist authorizes exact member only.
        let mut h_a = HeaderMap::new();
        h_a.insert(ORG_HEADER, "org-a".parse().unwrap());
        h_a.insert(AUTHORIZED_PROJECTS_HEADER, "shared-proj, other".parse().unwrap());
        h_a.insert(PROJECT_HEADER, "shared-proj".parse().unwrap());

        let mut h_b = HeaderMap::new();
        h_b.insert(ORG_HEADER, "org-b".parse().unwrap());
        h_b.insert(AUTHORIZED_PROJECTS_HEADER, "shared-proj".parse().unwrap());
        h_b.insert(PROJECT_HEADER, "shared-proj".parse().unwrap());

        let mut h_bad = HeaderMap::new();
        h_bad.insert(ORG_HEADER, "org-a".parse().unwrap());
        h_bad.insert(PROJECT_HEADER, "../escape".parse().unwrap());
        assert_eq!(authorized_project(&h_bad), None);

        assert_eq!(authorized_project(&h_a).as_deref(), Some("shared-proj"));
        assert_eq!(authorized_project(&h_b).as_deref(), Some("shared-proj"));

        // Identical project_id across distinct organizations maps to disjoint namespaces, salts, and delta SKUs.
        let ns_a = memory_namespaces_for_project(org(&h_a).as_deref(), authorized_project(&h_a).as_deref());
        let ns_b = memory_namespaces_for_project(org(&h_b).as_deref(), authorized_project(&h_b).as_deref());
        assert!(ns_a.contains(&"org/org-a/project/shared-proj".to_owned()));
        assert!(!ns_a.contains(&"org/org-b/project/shared-proj".to_owned()));
        assert!(!ns_a.contains(&"project/shared-proj".to_owned()));
        assert!(ns_b.contains(&"org/org-b/project/shared-proj".to_owned()));
        assert!(!ns_b.contains(&"org/org-a/project/shared-proj".to_owned()));

        assert_ne!(cache_salt(&h_a, None), cache_salt(&h_b, None));
        assert_ne!(
            project_delta_sku(Some("org-a"), "shared-proj", "rev-0001"),
            project_delta_sku(Some("org-b"), "shared-proj", "rev-0001")
        );
        assert_ne!(
            project_delta_sku(Some("org-a"), "shared-proj", "rev-0001"),
            project_delta_sku(Some("org-a"), "shared-proj", "rev-0002")
        );
    }
}

//! The org a request runs as: its prefix-cache partition and the owner of what it stores.

use axum::http::HeaderMap;
use hanzo_engine::Request;

/// The caller's org, set by the gateway in front of the engine from the validated principal.
pub const ORG_HEADER: &str = "x-org-id";

/// The caller's requested project scope (`[A-Za-z0-9._-]`, 1..=64 chars).
/// Never trusted on its own: [`authorized_project`] requires a verified principal AND verified
/// project membership (`x-hanzo-authorized-projects`) in hosted mode.
pub const PROJECT_HEADER: &str = "x-project-id";

/// Comma-separated list of project IDs authorized for the authenticated principal (set by the
/// trusted gateway from verified membership). Required in hosted mode; `x-project-id` must be an
/// exact member.
pub const AUTHORIZED_PROJECTS_HEADER: &str = "x-hanzo-authorized-projects";

/// Shared secret header set by the trusted ingress gateway (`ENGINE_GATEWAY_SHARED_SECRET` /
/// `HANZO_GATEWAY_SHARED_SECRET`). When configured, caller-supplied identity headers without a
/// matching constant-time gateway credential are stripped and ignored at ingress.
pub const GATEWAY_AUTH_HEADER: &str = "x-hanzo-gateway-auth";

/// Optional isolated evaluation probe header (`[A-Za-z0-9._-]`, 1..=64 chars). Only honored for
/// admin-authenticated eval traffic; normal project traffic never routes to `eval_probe` bindings.
pub const EVAL_PROBE_HEADER: &str = "x-hanzo-eval-probe";

pub(crate) fn constant_time_eq(a: &[u8], b: &[u8]) -> bool {
    if a.len() != b.len() {
        return false;
    }
    let mut diff = 0u8;
    for (&x, &y) in a.iter().zip(b.iter()) {
        diff |= x ^ y;
    }
    diff == 0
}

/// Returns the configured hosted gateway shared secret (`ENGINE_GATEWAY_SHARED_SECRET` or
/// `HANZO_GATEWAY_SHARED_SECRET`), if non-empty.
pub fn configured_gateway_secret() -> Option<String> {
    hanzo_engine::engine_env_var(
        "ENGINE_GATEWAY_SHARED_SECRET",
        "HANZO_GATEWAY_SHARED_SECRET",
    )
    .ok()
    .map(|v| v.trim().to_owned())
    .filter(|v| !v.is_empty())
}

/// Returns `true` iff `ENGINE_GATEWAY_SHARED_SECRET` is configured AND `x-hanzo-gateway-auth`
/// matches it in constant time.
pub fn is_trusted_gateway_context(headers: &HeaderMap) -> bool {
    let Some(expected) = configured_gateway_secret() else {
        return false;
    };
    let Some(presented) = headers
        .get(GATEWAY_AUTH_HEADER)
        .and_then(|v| v.to_str().ok())
        .map(str::trim)
        .filter(|v| !v.is_empty())
    else {
        return false;
    };
    constant_time_eq(presented.as_bytes(), expected.as_bytes())
}

/// Explicit single-user local mode (`ENGINE_ALLOW_LOCAL_PROJECT_HEADER=1`), strictly disabled
/// whenever hosted gateway authentication (`ENGINE_GATEWAY_SHARED_SECRET`) is configured.
pub fn is_local_single_user_mode() -> bool {
    if configured_gateway_secret().is_some() {
        return false;
    }
    hanzo_engine::engine_env_var(
        "ENGINE_ALLOW_LOCAL_PROJECT_HEADER",
        "HANZO_ALLOW_LOCAL_PROJECT_HEADER",
    )
    .ok()
    .is_some_and(|v| matches!(v.trim(), "1" | "true" | "TRUE" | "yes"))
}

/// Strip untrusted caller-supplied identity headers at ingress when hosted gateway auth is
/// configured and the request did NOT present a valid `x-hanzo-gateway-auth` credential.
/// Prevents direct callers from forging `x-org-id`, `x-project-id`, `x-hanzo-authorized-projects`,
/// or `x-hanzo-eval-probe` when reaching Engine directly.
pub fn sanitize_ingress_headers(headers: &HeaderMap) -> HeaderMap {
    let mut out = headers.clone();
    if configured_gateway_secret().is_some() && !is_trusted_gateway_context(headers) {
        out.remove(ORG_HEADER);
        out.remove(PROJECT_HEADER);
        out.remove(AUTHORIZED_PROJECTS_HEADER);
        out.remove(EVAL_PROBE_HEADER);
    }
    out
}

/// The caller's org, which owns whatever the request stores and is the only org that can read it.
/// Fails closed to `None` when hosted gateway auth is configured and the request is not from the
/// trusted gateway.
pub fn org(headers: &HeaderMap) -> Option<String> {
    if configured_gateway_secret().is_some() && !is_trusted_gateway_context(headers) {
        return None;
    }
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
    if configured_gateway_secret().is_some() && !is_trusted_gateway_context(headers) {
        return None;
    }
    headers
        .get(PROJECT_HEADER)
        .and_then(|v| v.to_str().ok())
        .map(str::trim)
        .filter(|p| is_valid_project_id(p))
        .map(str::to_owned)
}

/// Parse the gateway-injected `x-hanzo-authorized-projects` allowlist (if present and from a
/// trusted context).
pub fn authorized_projects_allowlist(headers: &HeaderMap) -> Option<Vec<String>> {
    if configured_gateway_secret().is_some() && !is_trusted_gateway_context(headers) {
        return None;
    }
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

/// Parse the optional isolated `x-hanzo-eval-probe` identifier (strict syntax validation).
pub fn eval_probe_id(headers: &HeaderMap) -> Option<String> {
    if configured_gateway_secret().is_some() && !is_trusted_gateway_context(headers) {
        return None;
    }
    headers
        .get(EVAL_PROBE_HEADER)
        .and_then(|v| v.to_str().ok())
        .map(str::trim)
        .filter(|p| is_valid_project_id(p))
        .map(str::to_owned)
}

/// Resolve the caller's **authorized** project scope (strictly fail-closed):
///
/// 1. `x-project-id` must pass strict syntax validation ([`is_valid_project_id`]).
/// 2. Principal authentication is checked FIRST — caller-supplied `x-hanzo-authorized-projects`
///    or `x-org-id` headers alone are NEVER trusted:
///    - **Hosted mode (default):** requires EITHER a verified trusted gateway context
///      (`x-hanzo-gateway-auth` matching `ENGINE_GATEWAY_SHARED_SECRET`) OR a verified Hanzo IAM
///      SuperAdmin / authorized app JWT (when gateway secret is unset) **AND** verified project
///      membership (`x-hanzo-authorized-projects` MUST be present and MUST contain `x-project-id`).
///      A bare `x-org-id` header without verified project membership is ALWAYS rejected.
///    - **Explicit single-user local mode:** only when `ENGINE_ALLOW_LOCAL_PROJECT_HEADER=1` is
///      explicitly configured AND `ENGINE_GATEWAY_SHARED_SECRET` is NOT set AND `x-org-id` is
///      absent (local single-tenant only; if an allowlist is sent it must still contain the ID).
/// 3. Direct unauthenticated callers or missing/forged membership fail closed to `None`.
pub fn authorized_project(headers: &HeaderMap) -> Option<String> {
    let requested = project(headers)?;

    let gateway_configured = configured_gateway_secret().is_some();
    let trusted_gateway = is_trusted_gateway_context(headers);
    let valid_admin = crate::memory_banks::authorize_memory_admin_cached(headers).is_ok();

    // Hosted / authenticated path: require verified principal AND explicit project membership!
    let principal_authenticated = if gateway_configured {
        trusted_gateway
    } else {
        valid_admin
    };

    if principal_authenticated {
        if let Some(allowlist) = authorized_projects_allowlist(headers) {
            return allowlist
                .iter()
                .any(|p| p == &requested)
                .then_some(requested);
        }
        // In explicit single-user local mode (gateway auth unset, no org header), allow an
        // authenticated local admin to route `x-project-id` / `x-hanzo-eval-probe` without
        // requiring a gateway-injected `x-hanzo-authorized-projects` header — matching
        // `authorize_project_scope` in `learning.rs`.
        if !gateway_configured && is_local_single_user_mode() && org(headers).is_none() {
            return Some(requested);
        }
        return None;
    }

    // Strictly separate single-user local mode (never active when hosted gateway auth is set,
    // and never bypasses org-scoped multi-tenant membership).
    if is_local_single_user_mode() && org(headers).is_none() {
        if let Some(allowlist) = authorized_projects_allowlist(headers) {
            return allowlist
                .iter()
                .any(|p| p == &requested)
                .then_some(requested);
        }
        return Some(requested);
    }

    None
}

/// Strictly validate a project or probe ID (`[A-Za-z0-9._-]`, 1..=64 chars, no `..`).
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

/// Isolated namespace for `EvalProbe` staging so evaluation traffic NEVER touches or replaces the
/// active qualified production namespace.
pub fn eval_probe_namespace(probe_id: &str, org: Option<&str>, project_id: &str) -> String {
    format!("eval/{probe_id}/{}", project_namespace(org, project_id))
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

/// Isolated virtual SKU identifier for an `EvalProbe` candidate `CompressedDeltaBundle`.
pub fn eval_probe_delta_sku(
    probe_id: &str,
    org: Option<&str>,
    project_id: &str,
    revision: &str,
) -> String {
    format!(
        "eval:{probe_id}:{}",
        project_delta_sku(org, project_id, revision)
    )
}

/// Returns `true` if `model` matches an internal private project or eval-probe delta SKU name.
/// External inference callers MUST NOT directly select internal delta SKUs unless authorized for
/// that exact `(org, project)` (and `eval_probe_id` if probe).
pub fn is_internal_project_delta_sku(model: &str) -> bool {
    let m = model.trim();
    m.starts_with("project:")
        || m.contains(":project:")
        || m.starts_with("eval:")
        || m.starts_with("eval_probe:")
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
        let _g = crate::memory_banks::tests::ENV_LOCK.lock().unwrap();
        assert_eq!(org(&from(" acme ")), Some("acme".into()));
        assert_eq!(org(&from(" ")), None);
        assert_eq!(org(&HeaderMap::new()), None);
    }

    #[test]
    fn no_org_and_no_salt_shares_the_unsalted_cache() {
        let _g = crate::memory_banks::tests::ENV_LOCK.lock().unwrap();
        assert_eq!(cache_salt(&HeaderMap::new(), None), None);
        assert_eq!(cache_salt(&from(" "), Some(String::new())), None);
    }

    #[test]
    fn orgs_are_partitioned() {
        let _g = crate::memory_banks::tests::ENV_LOCK.lock().unwrap();
        let acme = cache_salt(&from("acme"), None);
        assert!(acme.is_some());
        assert_ne!(acme, cache_salt(&from("evil"), None));
        assert_eq!(acme, cache_salt(&from("acme"), None));
    }

    #[test]
    fn a_requested_salt_cannot_reach_another_org() {
        let _g = crate::memory_banks::tests::ENV_LOCK.lock().unwrap();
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
        let _g = crate::memory_banks::tests::ENV_LOCK.lock().unwrap();
        let base = cache_salt(&from("acme"), None);
        let narrowed = cache_salt(&from("acme"), Some("user-7".into()));
        assert_ne!(narrowed, base);
        assert_eq!(narrowed, cache_salt(&from("acme"), Some("user-7".into())));
    }

    #[test]
    fn memory_namespaces_derived_from_validated_org_and_fail_closed() {
        let _g = crate::memory_banks::tests::ENV_LOCK.lock().unwrap();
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
        let _guard = crate::memory_banks::tests::ENV_LOCK.lock().unwrap();
        std::env::remove_var("ENGINE_GATEWAY_SHARED_SECRET");
        std::env::remove_var("HANZO_GATEWAY_SHARED_SECRET");
        std::env::remove_var("ENGINE_ALLOW_LOCAL_PROJECT_HEADER");
        std::env::remove_var("HANZO_ALLOW_LOCAL_PROJECT_HEADER");

        // 1. Direct unauthenticated caller forging x-org-id + x-project-id + x-hanzo-authorized-projects
        //    MUST fail closed (`None`) — allowlist is NEVER trusted without an authenticated principal!
        let mut h_forged_direct = HeaderMap::new();
        h_forged_direct.insert(ORG_HEADER, "org-a".parse().unwrap());
        h_forged_direct.insert(PROJECT_HEADER, "shared-proj".parse().unwrap());
        h_forged_direct.insert(AUTHORIZED_PROJECTS_HEADER, "shared-proj".parse().unwrap());
        assert_eq!(authorized_project(&h_forged_direct), None);

        // 2. Hosted gateway mode: configure shared secret.
        let gw_cred = "gw-test";
        std::env::set_var("ENGINE_GATEWAY_SHARED_SECRET", gw_cred);

        // Direct caller without gateway credential -> ingress strips all identity headers, org & project = None!
        let stripped = sanitize_ingress_headers(&h_forged_direct);
        assert!(stripped.get(ORG_HEADER).is_none());
        assert!(stripped.get(PROJECT_HEADER).is_none());
        assert!(stripped.get(AUTHORIZED_PROJECTS_HEADER).is_none());
        assert_eq!(org(&h_forged_direct), None);
        assert_eq!(authorized_project(&h_forged_direct), None);

        // Trusted gateway with bare x-org-id but MISSING project membership -> REJECTED!
        let mut h_missing_membership = HeaderMap::new();
        h_missing_membership.insert(GATEWAY_AUTH_HEADER, gw_cred.parse().unwrap());
        h_missing_membership.insert(ORG_HEADER, "org-a".parse().unwrap());
        h_missing_membership.insert(PROJECT_HEADER, "shared-proj".parse().unwrap());
        assert_eq!(authorized_project(&h_missing_membership), None);

        // Trusted gateway with wrong project membership -> REJECTED!
        let mut h_wrong_membership = h_missing_membership.clone();
        h_wrong_membership.insert(AUTHORIZED_PROJECTS_HEADER, "other-proj".parse().unwrap());
        assert_eq!(authorized_project(&h_wrong_membership), None);

        // Trusted gateway + verified project membership -> AUTHORIZED for exact member!
        let mut h_a = HeaderMap::new();
        h_a.insert(GATEWAY_AUTH_HEADER, gw_cred.parse().unwrap());
        h_a.insert(ORG_HEADER, "org-a".parse().unwrap());
        h_a.insert(
            AUTHORIZED_PROJECTS_HEADER,
            "shared-proj, other".parse().unwrap(),
        );
        h_a.insert(PROJECT_HEADER, "shared-proj".parse().unwrap());

        let mut h_b = HeaderMap::new();
        h_b.insert(GATEWAY_AUTH_HEADER, gw_cred.parse().unwrap());
        h_b.insert(ORG_HEADER, "org-b".parse().unwrap());
        h_b.insert(AUTHORIZED_PROJECTS_HEADER, "shared-proj".parse().unwrap());
        h_b.insert(PROJECT_HEADER, "shared-proj".parse().unwrap());

        let mut h_bad = HeaderMap::new();
        h_bad.insert(GATEWAY_AUTH_HEADER, gw_cred.parse().unwrap());
        h_bad.insert(ORG_HEADER, "org-a".parse().unwrap());
        h_bad.insert(AUTHORIZED_PROJECTS_HEADER, "../escape".parse().unwrap());
        h_bad.insert(PROJECT_HEADER, "../escape".parse().unwrap());
        assert_eq!(authorized_project(&h_bad), None);

        assert_eq!(authorized_project(&h_a).as_deref(), Some("shared-proj"));
        assert_eq!(authorized_project(&h_b).as_deref(), Some("shared-proj"));

        // Hosted gateway mode disables single-user local opt-in even if env var is accidentally set!
        std::env::set_var("ENGINE_ALLOW_LOCAL_PROJECT_HEADER", "1");
        assert!(!is_local_single_user_mode());
        assert_eq!(authorized_project(&h_forged_direct), None);

        // Identical project_id across distinct organizations maps to disjoint namespaces, salts, and delta SKUs.
        let ns_a = memory_namespaces_for_project(
            org(&h_a).as_deref(),
            authorized_project(&h_a).as_deref(),
        );
        let ns_b = memory_namespaces_for_project(
            org(&h_b).as_deref(),
            authorized_project(&h_b).as_deref(),
        );
        assert!(ns_a.contains(&"org/org-a/project/shared-proj".to_owned()));
        assert!(!ns_a.contains(&"org/org-b/project/shared-proj".to_owned()));
        assert!(!ns_a.contains(&"project/shared-proj".to_owned()));
        assert!(ns_b.contains(&"org/org-b/project/shared-proj".to_owned()));
        assert!(!ns_b.contains(&"org/org-a/project/shared-proj".to_owned()));

        assert_ne!(cache_salt(&h_a, None), cache_salt(&h_b, None));
        let sku_a = project_delta_sku(Some("org-a"), "shared-proj", "rev-0001");
        let sku_b = project_delta_sku(Some("org-b"), "shared-proj", "rev-0001");
        let sku_probe = eval_probe_delta_sku("probe-1", Some("org-a"), "shared-proj", "rev-0001");
        assert_ne!(sku_a, sku_b);
        assert_ne!(
            sku_a,
            project_delta_sku(Some("org-a"), "shared-proj", "rev-0002")
        );
        assert!(is_internal_project_delta_sku(&sku_a));
        assert!(is_internal_project_delta_sku(&sku_probe));
        assert!(is_internal_project_delta_sku("local:project:p1:rev:r1"));
        assert!(is_internal_project_delta_sku("project:p1:rev:r1"));
        assert!(is_internal_project_delta_sku("eval_probe:probe-1:p1"));
        assert!(!is_internal_project_delta_sku("zen7"));
        assert!(!is_internal_project_delta_sku("default"));

        // 3. Separate single-user local mode (only when gateway secret is unset and no org header).
        std::env::remove_var("ENGINE_GATEWAY_SHARED_SECRET");
        assert!(is_local_single_user_mode());
        let mut h_local = HeaderMap::new();
        h_local.insert(PROJECT_HEADER, "my-local-repo".parse().unwrap());
        assert_eq!(
            authorized_project(&h_local).as_deref(),
            Some("my-local-repo")
        );
        // Even in local mode, sending an org header without authentication does not bypass hosted membership.
        let mut h_local_with_org = h_local.clone();
        h_local_with_org.insert(ORG_HEADER, "org-a".parse().unwrap());
        assert_eq!(authorized_project(&h_local_with_org), None);

        // Local single-user mode with an authenticated admin header (required for eval_probe)
        // must ALSO authorize x-project-id without requiring x-hanzo-authorized-projects.
        std::env::set_var("HANZO_MEMORY_ADMIN_TOKEN", "local-admin-secret");
        let mut h_local_admin = h_local.clone();
        h_local_admin.insert(
            axum::http::header::AUTHORIZATION,
            "Bearer local-admin-secret".parse().unwrap(),
        );
        h_local_admin.insert(EVAL_PROBE_HEADER, "probe-1".parse().unwrap());
        assert_eq!(
            authorized_project(&h_local_admin).as_deref(),
            Some("my-local-repo")
        );
        // If an explicit allowlist IS sent in local admin mode, it is still enforced.
        let mut h_local_admin_mismatch = h_local_admin.clone();
        h_local_admin_mismatch.insert(AUTHORIZED_PROJECTS_HEADER, "other-repo".parse().unwrap());
        assert_eq!(authorized_project(&h_local_admin_mismatch), None);

        std::env::remove_var("HANZO_MEMORY_ADMIN_TOKEN");
        std::env::remove_var("ENGINE_ALLOW_LOCAL_PROJECT_HEADER");
    }
}

// Copyright (C) 2026, Hanzo AI, Inc. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Hanzo IAM (`hanzo.id`) JWT verification for administrative engine surfaces
//! (`/v1/lsa` mutations, `/v1/memory/banks/*` mutations, `/v1/learning/*`).
//!
//! Zero static shared secrets: every admin request must carry a `Bearer` JWT signed
//! by a trusted Hanzo IAM issuer (verified against the issuer's JWKS via RS256/RS384/
//! RS512 or ES256/ES384). After cryptographic verification, two caller classes are
//! admitted:
//!
//! 1. **SuperAdmin human** (`type` absent/empty): home organization (`orgs[0].org`,
//!    falling back to `owner` when `orgs` is absent) is verbatim `"admin"` — matching
//!    `hanzo.ai/authz.Claims.Sudo`. Brand org admins (`owner == "hanzo"`, `isAdmin`)
//!    and secondary memberships in `"admin"` are refused with `403`.
//! 2. **Authorized IAM service application** (`type == "application"`, minted via
//!    `client_credentials` or workload assertion): `sub` matches an entry in
//!    `ENGINE_ADMIN_APPS` (default: `admin/hanzo-cloud`).

use std::sync::{Arc, OnceLock, RwLock};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use axum::http::{header::AUTHORIZATION, HeaderMap, StatusCode};
use axum::Json;
use base64::engine::general_purpose::URL_SAFE_NO_PAD;
use base64::Engine as _;
use ring_crypto::signature::{
    RsaPublicKeyComponents, UnparsedPublicKey, ECDSA_P256_SHA256_FIXED, ECDSA_P384_SHA384_FIXED,
    RSA_PKCS1_2048_8192_SHA256, RSA_PKCS1_2048_8192_SHA384, RSA_PKCS1_2048_8192_SHA512,
};
use serde::Deserialize;
use serde_json::{json, Value};

const DEFAULT_JWKS_URL: &str = "https://hanzo.id/.well-known/jwks";
const DEFAULT_ISSUERS: &[&str] = &[
    "https://hanzo.id",
    "https://hanzo.ai",
    "https://lux.id",
    "https://zoolabs.id",
    "https://pars.id",
];
const DEFAULT_ALLOWED_APPS: &[&str] = &["admin/hanzo-cloud"];
const JWKS_TTL: Duration = Duration::from_secs(300);
const MISS_REFRESH_COOLDOWN: Duration = Duration::from_secs(30);
const CLOCK_SKEW_SECS: u64 = 60;
const HTTP_TIMEOUT: Duration = Duration::from_secs(10);

/// Why an admin bearer was refused.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum AuthError {
    /// Missing, malformed, static, expired, untrusted-issuer, or bad-signature bearer (HTTP 401).
    Unauthorized(&'static str),
    /// Valid IAM JWT whose principal does not hold engine admin authority (HTTP 403).
    Forbidden(&'static str),
}

impl AuthError {
    pub fn into_http(self) -> (StatusCode, Json<Value>) {
        match self {
            AuthError::Unauthorized(msg) => (
                StatusCode::UNAUTHORIZED,
                Json(json!({
                    "error": {
                        "message": msg,
                        "type": "unauthorized"
                    }
                })),
            ),
            AuthError::Forbidden(msg) => (
                StatusCode::FORBIDDEN,
                Json(json!({
                    "error": {
                        "message": msg,
                        "type": "forbidden"
                    }
                })),
            ),
        }
    }
}

/// Configuration for Hanzo IAM JWT verification on engine admin surfaces.
#[derive(Clone, Debug)]
pub struct IamConfig {
    pub jwks_url: String,
    pub issuers: Vec<String>,
    pub allowed_apps: Vec<String>,
}

impl IamConfig {
    /// Reads IAM verification config from the environment:
    /// - `IAM_JWKS_URL` (explicit JWKS URI), else `{IAM_URL}/v1/iam/.well-known/jwks`,
    ///   else `{IAM_ISSUER}/.well-known/jwks`, else `https://hanzo.id/.well-known/jwks`.
    /// - `IAM_ISSUERS` / `IAM_ISSUER` (comma-separated trusted issuers; defaults to the
    ///   canonical Hanzo IAM issuer set).
    /// - `ENGINE_ADMIN_APPS` (comma-separated IAM app subjects allowed as
    ///   `type == "application"`; defaults to `admin/hanzo-cloud`).
    pub fn from_env() -> IamConfig {
        Self::from_lookup(|k| std::env::var(k).unwrap_or_default())
    }

    pub(crate) fn from_lookup(env: impl Fn(&str) -> String) -> IamConfig {
        let jwks_url = {
            let explicit = env("IAM_JWKS_URL").trim().to_string();
            let iam_url = env("IAM_URL").trim().trim_end_matches('/').to_string();
            let issuer = env("IAM_ISSUER")
                .split(',')
                .next()
                .unwrap_or("")
                .trim()
                .trim_end_matches('/')
                .to_string();
            if !explicit.is_empty() {
                explicit
            } else if !iam_url.is_empty() {
                format!("{iam_url}/v1/iam/.well-known/jwks")
            } else if !issuer.is_empty() {
                format!("{issuer}/.well-known/jwks")
            } else {
                DEFAULT_JWKS_URL.to_string()
            }
        };

        let raw_issuers = {
            let multi = env("IAM_ISSUERS");
            if !multi.trim().is_empty() {
                multi
            } else {
                env("IAM_ISSUER")
            }
        };
        let mut issuers: Vec<String> = raw_issuers
            .split(',')
            .map(|s| s.trim().trim_end_matches('/').to_string())
            .filter(|s| !s.is_empty())
            .collect();
        if issuers.is_empty() {
            issuers = DEFAULT_ISSUERS.iter().map(|s| (*s).to_string()).collect();
        } else {
            let has_hanzo = issuers
                .iter()
                .any(|i| i == "https://hanzo.id" || i == "https://hanzo.ai");
            if has_hanzo {
                for alias in ["https://hanzo.id", "https://hanzo.ai"] {
                    if !issuers.iter().any(|i| i == alias) {
                        issuers.push(alias.to_string());
                    }
                }
            }
        }

        let raw_apps = env("ENGINE_ADMIN_APPS");
        let mut allowed_apps: Vec<String> = raw_apps
            .split(',')
            .map(|s| s.trim().to_string())
            .filter(|s| !s.is_empty())
            .collect();
        if allowed_apps.is_empty() {
            allowed_apps = DEFAULT_ALLOWED_APPS
                .iter()
                .map(|s| (*s).to_string())
                .collect();
        }

        IamConfig {
            jwks_url,
            issuers,
            allowed_apps,
        }
    }
}

#[derive(Clone, Debug, Deserialize)]
struct JwksDoc {
    #[serde(default)]
    keys: Vec<Jwk>,
}

#[derive(Clone, Debug, Deserialize)]
struct Jwk {
    kty: String,
    #[serde(default)]
    kid: Option<String>,
    #[serde(default)]
    alg: Option<String>,
    #[serde(default, rename = "use")]
    key_use: Option<String>,
    #[serde(default)]
    n: Option<String>,
    #[serde(default)]
    e: Option<String>,
    #[serde(default)]
    crv: Option<String>,
    #[serde(default)]
    x: Option<String>,
    #[serde(default)]
    y: Option<String>,
}

#[derive(Debug, Deserialize)]
struct JwtHeader {
    alg: String,
    #[serde(default)]
    kid: Option<String>,
}

#[derive(Debug, Deserialize)]
struct OrgRef {
    org: String,
}

#[derive(Debug, Deserialize)]
struct JwtClaims {
    #[serde(default)]
    iss: Option<String>,
    #[serde(default)]
    sub: Option<String>,
    #[serde(default)]
    exp: Option<u64>,
    #[serde(default)]
    nbf: Option<u64>,
    #[serde(default)]
    owner: Option<String>,
    #[serde(default, rename = "type")]
    kind: Option<String>,
    #[serde(default)]
    orgs: Vec<OrgRef>,
}

struct JwksCache {
    keys: Vec<Jwk>,
    fetched_at: Option<Instant>,
    last_miss_refresh: Option<Instant>,
}

enum JwksSource {
    Http {
        client: reqwest::Client,
        url: String,
        cache: RwLock<JwksCache>,
    },
    Static(Vec<Jwk>),
}

/// Verifies Hanzo IAM Bearer JWTs against JWKS and enforces SuperAdmin / allowed app authorization.
pub struct IamVerifier {
    source: JwksSource,
    issuers: Vec<String>,
    allowed_apps: Vec<String>,
}

struct ParsedJwt<'a> {
    header: JwtHeader,
    claims: JwtClaims,
    signing_input: String,
    sig_bytes: Vec<u8>,
    _marker: std::marker::PhantomData<&'a ()>,
}

impl IamVerifier {
    pub fn from_config(cfg: IamConfig) -> Result<IamVerifier, String> {
        let mut builder = reqwest::Client::builder().timeout(HTTP_TIMEOUT);
        if cfg.jwks_url.starts_with("http://127.0.0.1")
            || cfg.jwks_url.starts_with("http://localhost")
            || cfg.jwks_url.starts_with("http://[::1]")
        {
            builder = builder.no_proxy();
        }
        let client = builder
            .build()
            .map_err(|e| format!("iam jwks client: {e}"))?;
        Ok(IamVerifier {
            source: JwksSource::Http {
                client,
                url: cfg.jwks_url,
                cache: RwLock::new(JwksCache {
                    keys: Vec::new(),
                    fetched_at: None,
                    last_miss_refresh: None,
                }),
            },
            issuers: normalize_issuers(cfg.issuers),
            allowed_apps: cfg.allowed_apps,
        })
    }

    pub fn from_jwks(
        jwks_json: &str,
        issuers: Vec<String>,
        allowed_apps: Vec<String>,
    ) -> Result<IamVerifier, String> {
        let doc: JwksDoc =
            serde_json::from_str(jwks_json).map_err(|e| format!("parse jwks: {e}"))?;
        Ok(IamVerifier {
            source: JwksSource::Static(doc.keys),
            issuers: normalize_issuers(issuers),
            allowed_apps,
        })
    }

    fn parse_and_check_claims<'a>(
        &self,
        auth_header: &'a str,
        now: SystemTime,
    ) -> Result<ParsedJwt<'a>, AuthError> {
        let token = auth_header
            .strip_prefix("Bearer ")
            .or_else(|| auth_header.strip_prefix("bearer "))
            .map(str::trim)
            .filter(|t| !t.is_empty())
            .ok_or(AuthError::Unauthorized("bearer token required"))?;

        let mut parts = token.split('.');
        let (Some(head_b64), Some(pay_b64), Some(sig_b64), None) =
            (parts.next(), parts.next(), parts.next(), parts.next())
        else {
            return Err(AuthError::Unauthorized("invalid bearer token"));
        };

        let head_bytes = URL_SAFE_NO_PAD
            .decode(head_b64)
            .map_err(|_| AuthError::Unauthorized("invalid token header"))?;
        let header: JwtHeader = serde_json::from_slice(&head_bytes)
            .map_err(|_| AuthError::Unauthorized("invalid token header"))?;
        if !is_allowed_alg(&header.alg) {
            return Err(AuthError::Unauthorized("unsupported signing algorithm"));
        }

        let pay_bytes = URL_SAFE_NO_PAD
            .decode(pay_b64)
            .map_err(|_| AuthError::Unauthorized("invalid token payload"))?;
        let claims: JwtClaims = serde_json::from_slice(&pay_bytes)
            .map_err(|_| AuthError::Unauthorized("invalid token payload"))?;

        let iss = claims
            .iss
            .as_deref()
            .map(|s| s.trim().trim_end_matches('/'))
            .filter(|s| !s.is_empty())
            .ok_or(AuthError::Unauthorized("missing issuer"))?;
        if !self.issuers.iter().any(|allowed| allowed == iss) {
            return Err(AuthError::Unauthorized("untrusted issuer"));
        }

        let now_secs = now.duration_since(UNIX_EPOCH).unwrap_or_default().as_secs();
        let exp = claims.exp.ok_or(AuthError::Unauthorized("missing exp"))?;
        if now_secs > exp.saturating_add(CLOCK_SKEW_SECS) {
            return Err(AuthError::Unauthorized("token expired"));
        }
        if let Some(nbf) = claims.nbf {
            if now_secs.saturating_add(CLOCK_SKEW_SECS) < nbf {
                return Err(AuthError::Unauthorized("token not yet valid"));
            }
        }

        let sig_bytes = URL_SAFE_NO_PAD
            .decode(sig_b64)
            .map_err(|_| AuthError::Unauthorized("invalid signature encoding"))?;

        Ok(ParsedJwt {
            header,
            claims,
            signing_input: format!("{head_b64}.{pay_b64}"),
            sig_bytes,
            _marker: std::marker::PhantomData,
        })
    }

    fn check_principal(&self, claims: &JwtClaims) -> Result<(), AuthError> {
        match claims.kind.as_deref().unwrap_or("") {
            "application" => {
                let sub = claims.sub.as_deref().unwrap_or("");
                if !sub.is_empty() && self.allowed_apps.iter().any(|a| a == sub) {
                    Ok(())
                } else {
                    Err(AuthError::Forbidden(
                        "application is not authorized for engine admin",
                    ))
                }
            }
            "" => {
                let is_super = if !claims.orgs.is_empty() {
                    claims.orgs[0].org == "admin"
                } else {
                    claims.owner.as_deref() == Some("admin")
                };
                if is_super {
                    Ok(())
                } else {
                    Err(AuthError::Forbidden("superadmin required"))
                }
            }
            _ => Err(AuthError::Forbidden(
                "principal not authorized for engine admin",
            )),
        }
    }

    fn find_key_cached(&self, kid: Option<&str>, alg: &str) -> Result<Jwk, AuthError> {
        match &self.source {
            JwksSource::Static(keys) => {
                select_key(keys, kid, alg).ok_or(AuthError::Unauthorized("unknown signing key"))
            }
            JwksSource::Http { cache, .. } => {
                let now = Instant::now();
                let guard = cache
                    .read()
                    .map_err(|_| AuthError::Unauthorized("iam jwks cache poisoned"))?;
                let fresh = guard
                    .fetched_at
                    .is_some_and(|t| now.saturating_duration_since(t) < JWKS_TTL);
                if fresh {
                    select_key(&guard.keys, kid, alg)
                        .ok_or(AuthError::Unauthorized("unknown signing key"))
                } else {
                    Err(AuthError::Unauthorized("iam jwks unavailable"))
                }
            }
        }
    }

    async fn find_key(&self, kid: Option<&str>, alg: &str) -> Result<Jwk, AuthError> {
        match &self.source {
            JwksSource::Static(keys) => {
                select_key(keys, kid, alg).ok_or(AuthError::Unauthorized("unknown signing key"))
            }
            JwksSource::Http { client, url, cache } => {
                let now = Instant::now();
                let was_fresh = {
                    let guard = cache
                        .read()
                        .map_err(|_| AuthError::Unauthorized("iam jwks cache poisoned"))?;
                    let fresh = guard
                        .fetched_at
                        .is_some_and(|t| now.saturating_duration_since(t) < JWKS_TTL);
                    if fresh {
                        if let Some(k) = select_key(&guard.keys, kid, alg) {
                            return Ok(k);
                        }
                        let cooling = guard.last_miss_refresh.is_some_and(|t| {
                            now.saturating_duration_since(t) < MISS_REFRESH_COOLDOWN
                        });
                        if cooling {
                            return Err(AuthError::Unauthorized("unknown signing key"));
                        }
                    }
                    fresh
                };

                let resp = client.get(url).send().await.map_err(|e| {
                    tracing::warn!(url = %url, err = %e, "iam: jwks fetch failed");
                    AuthError::Unauthorized("iam jwks unavailable")
                })?;
                if !resp.status().is_success() {
                    tracing::warn!(url = %url, status = %resp.status(), "iam: jwks fetch non-200");
                    return Err(AuthError::Unauthorized("iam jwks unavailable"));
                }
                let body = resp
                    .bytes()
                    .await
                    .map_err(|_| AuthError::Unauthorized("iam jwks unreadable"))?;
                let doc: JwksDoc = serde_json::from_slice(&body)
                    .map_err(|_| AuthError::Unauthorized("iam jwks invalid"))?;

                let mut guard = cache
                    .write()
                    .map_err(|_| AuthError::Unauthorized("iam jwks cache poisoned"))?;
                guard.keys = doc.keys;
                guard.fetched_at = Some(now);
                if was_fresh {
                    guard.last_miss_refresh = Some(now);
                }
                select_key(&guard.keys, kid, alg)
                    .ok_or(AuthError::Unauthorized("unknown signing key"))
            }
        }
    }

    pub async fn verify(&self, auth_header: &str, now: SystemTime) -> Result<(), AuthError> {
        let parsed = self.parse_and_check_claims(auth_header, now)?;
        let jwk = self
            .find_key(parsed.header.kid.as_deref(), &parsed.header.alg)
            .await?;
        verify_signature(
            &jwk,
            &parsed.header.alg,
            parsed.signing_input.as_bytes(),
            &parsed.sig_bytes,
        )?;
        self.check_principal(&parsed.claims)
    }

    pub fn verify_cached(&self, auth_header: &str, now: SystemTime) -> Result<(), AuthError> {
        let parsed = self.parse_and_check_claims(auth_header, now)?;
        let jwk = self.find_key_cached(parsed.header.kid.as_deref(), &parsed.header.alg)?;
        verify_signature(
            &jwk,
            &parsed.header.alg,
            parsed.signing_input.as_bytes(),
            &parsed.sig_bytes,
        )?;
        self.check_principal(&parsed.claims)
    }
}

fn normalize_issuers(issuers: Vec<String>) -> Vec<String> {
    issuers
        .into_iter()
        .map(|s| s.trim().trim_end_matches('/').to_string())
        .filter(|s| !s.is_empty())
        .collect()
}

fn is_allowed_alg(alg: &str) -> bool {
    matches!(alg, "RS256" | "RS384" | "RS512" | "ES256" | "ES384")
}

fn kty_matches_alg(kty: &str, alg: &str) -> bool {
    match alg {
        "RS256" | "RS384" | "RS512" => kty == "RSA",
        "ES256" | "ES384" => kty == "EC",
        _ => false,
    }
}

fn key_compatible(k: &Jwk, alg: &str) -> bool {
    if !kty_matches_alg(&k.kty, alg) {
        return false;
    }
    if let Some(u) = k.key_use.as_deref() {
        if u != "sig" {
            return false;
        }
    }
    if let Some(ka) = k.alg.as_deref() {
        if ka != alg {
            return false;
        }
    }
    true
}

fn select_key(keys: &[Jwk], kid: Option<&str>, alg: &str) -> Option<Jwk> {
    if let Some(wanted) = kid {
        return keys
            .iter()
            .find(|k| k.kid.as_deref() == Some(wanted) && key_compatible(k, alg))
            .cloned();
    }
    let mut compat = keys.iter().filter(|k| key_compatible(k, alg));
    let first = compat.next()?;
    if compat.next().is_some() {
        return None;
    }
    Some(first.clone())
}

fn strip_leading_zeros(bytes: &[u8]) -> &[u8] {
    let idx = bytes.iter().position(|&b| b != 0).unwrap_or(bytes.len());
    &bytes[idx..]
}

fn pad_coord(bytes: &[u8], len: usize) -> Option<Vec<u8>> {
    if bytes.len() > len {
        return None;
    }
    let mut out = vec![0u8; len];
    out[len - bytes.len()..].copy_from_slice(bytes);
    Some(out)
}

fn verify_signature(
    jwk: &Jwk,
    alg: &str,
    signing_input: &[u8],
    sig: &[u8],
) -> Result<(), AuthError> {
    match alg {
        "RS256" | "RS384" | "RS512" => {
            let n_raw = URL_SAFE_NO_PAD
                .decode(
                    jwk.n
                        .as_deref()
                        .ok_or(AuthError::Unauthorized("invalid rsa jwk"))?,
                )
                .map_err(|_| AuthError::Unauthorized("invalid rsa jwk"))?;
            let e_raw = URL_SAFE_NO_PAD
                .decode(
                    jwk.e
                        .as_deref()
                        .ok_or(AuthError::Unauthorized("invalid rsa jwk"))?,
                )
                .map_err(|_| AuthError::Unauthorized("invalid rsa jwk"))?;
            let n = strip_leading_zeros(&n_raw);
            let e = strip_leading_zeros(&e_raw);
            if n.is_empty() || e.is_empty() {
                return Err(AuthError::Unauthorized("invalid rsa jwk"));
            }
            let ring_alg = match alg {
                "RS256" => &RSA_PKCS1_2048_8192_SHA256,
                "RS384" => &RSA_PKCS1_2048_8192_SHA384,
                "RS512" => &RSA_PKCS1_2048_8192_SHA512,
                _ => unreachable!(),
            };
            RsaPublicKeyComponents { n, e }
                .verify(ring_alg, signing_input, sig)
                .map_err(|_| AuthError::Unauthorized("invalid token signature"))
        }
        "ES256" | "ES384" => {
            let (want_crv, coord_len, ring_alg) = match alg {
                "ES256" => ("P-256", 32usize, &ECDSA_P256_SHA256_FIXED),
                "ES384" => ("P-384", 48usize, &ECDSA_P384_SHA384_FIXED),
                _ => unreachable!(),
            };
            if jwk.crv.as_deref() != Some(want_crv) {
                return Err(AuthError::Unauthorized("jwk curve mismatch"));
            }
            let x_raw = URL_SAFE_NO_PAD
                .decode(
                    jwk.x
                        .as_deref()
                        .ok_or(AuthError::Unauthorized("invalid ec jwk"))?,
                )
                .map_err(|_| AuthError::Unauthorized("invalid ec jwk"))?;
            let y_raw = URL_SAFE_NO_PAD
                .decode(
                    jwk.y
                        .as_deref()
                        .ok_or(AuthError::Unauthorized("invalid ec jwk"))?,
                )
                .map_err(|_| AuthError::Unauthorized("invalid ec jwk"))?;
            let x =
                pad_coord(&x_raw, coord_len).ok_or(AuthError::Unauthorized("invalid ec jwk"))?;
            let y =
                pad_coord(&y_raw, coord_len).ok_or(AuthError::Unauthorized("invalid ec jwk"))?;
            let mut point = Vec::with_capacity(1 + 2 * coord_len);
            point.push(0x04);
            point.extend_from_slice(&x);
            point.extend_from_slice(&y);
            UnparsedPublicKey::new(ring_alg, &point)
                .verify(signing_input, sig)
                .map_err(|_| AuthError::Unauthorized("invalid token signature"))
        }
        _ => Err(AuthError::Unauthorized("unsupported signing algorithm")),
    }
}

static DEFAULT_VERIFIER: OnceLock<Result<Arc<IamVerifier>, String>> = OnceLock::new();

#[cfg(test)]
static TEST_OVERRIDE: OnceLock<RwLock<Option<Arc<IamVerifier>>>> = OnceLock::new();

fn active_verifier() -> Result<Arc<IamVerifier>, AuthError> {
    #[cfg(test)]
    {
        if let Some(lock) = TEST_OVERRIDE.get() {
            if let Ok(guard) = lock.read() {
                if let Some(v) = guard.as_ref() {
                    return Ok(v.clone());
                }
            }
        }
    }
    let res = DEFAULT_VERIFIER
        .get_or_init(|| IamVerifier::from_config(IamConfig::from_env()).map(Arc::new));
    res.as_ref()
        .cloned()
        .map_err(|_| AuthError::Unauthorized("iam verifier unavailable"))
}

fn bearer_header(headers: &HeaderMap) -> &str {
    headers
        .get(AUTHORIZATION)
        .and_then(|v| v.to_str().ok())
        .unwrap_or("")
}

/// Authorizes an admin request asynchronously using Hanzo IAM (`hanzo.id`) JWKS JWT verification.
pub async fn authorize_admin(headers: &HeaderMap) -> Result<(), (StatusCode, Json<Value>)> {
    let verifier = active_verifier().map_err(AuthError::into_http)?;
    verifier
        .verify(bearer_header(headers), SystemTime::now())
        .await
        .map_err(AuthError::into_http)
}

/// Authorizes an admin request synchronously against the cached Hanzo IAM JWKS (fails closed if cold).
pub fn authorize_admin_cached(headers: &HeaderMap) -> Result<(), (StatusCode, Json<Value>)> {
    let verifier = active_verifier().map_err(AuthError::into_http)?;
    verifier
        .verify_cached(bearer_header(headers), SystemTime::now())
        .map_err(AuthError::into_http)
}

#[cfg(test)]
pub(crate) mod test_support {
    use super::*;
    use ring_crypto::rand::SystemRandom;
    use ring_crypto::signature::{EcdsaKeyPair, KeyPair, ECDSA_P256_SHA256_FIXED_SIGNING};

    pub const TEST_ISSUER: &str = "https://hanzo.id";
    pub const TEST_KID: &str = "cert-admin-test";

    /// Installs an ephemeral ES256 JWKS verifier for the lifetime of the guard.
    /// Hold `crate::memory_banks::tests::ENV_LOCK` while this guard is active.
    pub struct TestIamGuard {
        kp: EcdsaKeyPair,
        kid: String,
        prev: Option<Arc<IamVerifier>>,
    }

    impl TestIamGuard {
        pub fn install() -> Self {
            Self::install_with_kid(TEST_KID)
        }

        pub fn install_with_kid(kid: &str) -> Self {
            let (kp, jwks) = generate_ec_key(kid);
            let verifier = Arc::new(
                IamVerifier::from_jwks(
                    &jwks,
                    vec![TEST_ISSUER.into()],
                    vec!["admin/hanzo-cloud".into()],
                )
                .unwrap(),
            );
            let lock = TEST_OVERRIDE.get_or_init(|| RwLock::new(None));
            let prev = lock.write().unwrap().replace(verifier);
            Self {
                kp,
                kid: kid.to_string(),
                prev,
            }
        }

        pub fn sign(&self, claims: &Value) -> String {
            sign_es256(&self.kp, &self.kid, claims)
        }

        pub fn superadmin_jwt(&self) -> String {
            let exp = SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .unwrap()
                .as_secs()
                + 3600;
            self.sign(&json!({
                "iss": TEST_ISSUER,
                "sub": "admin/z",
                "owner": "admin",
                "orgs": [{"org": "admin", "role": "owner"}],
                "exp": exp,
            }))
        }

        pub fn service_jwt(&self, sub: &str) -> String {
            let exp = SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .unwrap()
                .as_secs()
                + 3600;
            self.sign(&json!({
                "iss": TEST_ISSUER,
                "sub": sub,
                "type": "application",
                "owner": "hanzo",
                "exp": exp,
            }))
        }
    }

    impl Drop for TestIamGuard {
        fn drop(&mut self) {
            if let Some(lock) = TEST_OVERRIDE.get() {
                if let Ok(mut guard) = lock.write() {
                    *guard = self.prev.take();
                }
            }
        }
    }

    pub fn generate_ec_key(kid: &str) -> (EcdsaKeyPair, String) {
        let rng = SystemRandom::new();
        let pkcs8 = EcdsaKeyPair::generate_pkcs8(&ECDSA_P256_SHA256_FIXED_SIGNING, &rng).unwrap();
        let kp = EcdsaKeyPair::from_pkcs8(&ECDSA_P256_SHA256_FIXED_SIGNING, pkcs8.as_ref(), &rng)
            .unwrap();
        let pub_bytes = kp.public_key().as_ref();
        assert_eq!(pub_bytes[0], 0x04);
        assert_eq!(pub_bytes.len(), 65);
        let jwks = json!({
            "keys": [{
                "kty": "EC",
                "crv": "P-256",
                "alg": "ES256",
                "use": "sig",
                "kid": kid,
                "x": URL_SAFE_NO_PAD.encode(&pub_bytes[1..33]),
                "y": URL_SAFE_NO_PAD.encode(&pub_bytes[33..65]),
            }]
        })
        .to_string();
        (kp, jwks)
    }

    pub fn sign_es256(kp: &EcdsaKeyPair, kid: &str, claims: &Value) -> String {
        let header =
            URL_SAFE_NO_PAD.encode(json!({"alg": "ES256", "typ": "JWT", "kid": kid}).to_string());
        let payload = URL_SAFE_NO_PAD.encode(claims.to_string());
        let input = format!("{header}.{payload}");
        let rng = SystemRandom::new();
        let sig = kp.sign(&rng, input.as_bytes()).unwrap();
        format!("{input}.{}", URL_SAFE_NO_PAD.encode(sig.as_ref()))
    }
}

#[cfg(test)]
mod tests {
    use super::test_support::*;
    use super::*;

    #[test]
    fn iam_config_derives_jwks_and_issuers_from_env() {
        let c = IamConfig::from_lookup(|_| String::new());
        assert_eq!(c.jwks_url, "https://hanzo.id/.well-known/jwks");
        assert!(c.issuers.iter().any(|i| i == "https://hanzo.id"));
        assert_eq!(c.allowed_apps, vec!["admin/hanzo-cloud"]);

        let c = IamConfig::from_lookup(|k| match k {
            "IAM_URL" => "http://iam.hanzo.svc/".into(),
            "IAM_ISSUER" => "https://hanzo.ai".into(),
            "ENGINE_ADMIN_APPS" => "admin/hanzo-cloud, admin/ops-bot".into(),
            _ => String::new(),
        });
        assert_eq!(c.jwks_url, "http://iam.hanzo.svc/v1/iam/.well-known/jwks");
        assert!(c.issuers.contains(&"https://hanzo.ai".to_string()));
        assert!(c.issuers.contains(&"https://hanzo.id".to_string()));
        assert_eq!(c.allowed_apps, vec!["admin/hanzo-cloud", "admin/ops-bot"]);
    }

    #[tokio::test]
    async fn verifies_jwks_over_http_and_handles_key_rotation() {
        use tokio::io::{AsyncReadExt, AsyncWriteExt};
        use tokio::net::TcpListener;

        let (kp1, jwks1) = generate_ec_key("k1");
        let (kp2, jwks2) = generate_ec_key("k2");
        let current = std::sync::Arc::new(std::sync::Mutex::new(jwks1));
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let state = current.clone();
        let server = tokio::spawn(async move {
            for _ in 0..4 {
                let Ok((mut sock, _)) = listener.accept().await else {
                    break;
                };
                let mut buf = [0u8; 1024];
                let _ = sock.read(&mut buf).await;
                let body = state.lock().unwrap().clone();
                let resp = format!(
                    "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                    body.len(),
                    body
                );
                let _ = sock.write_all(resp.as_bytes()).await;
                let _ = sock.shutdown().await;
            }
        });

        let verifier = IamVerifier::from_config(IamConfig {
            jwks_url: format!("http://{addr}/v1/iam/.well-known/jwks"),
            issuers: vec!["https://hanzo.id".into()],
            allowed_apps: vec!["admin/hanzo-cloud".into()],
        })
        .unwrap();

        let now = UNIX_EPOCH + Duration::from_secs(1_790_856_000);
        let tok1 = sign_es256(
            &kp1,
            "k1",
            &json!({"iss": "https://hanzo.id", "sub": "admin/z", "owner": "admin", "orgs": [{"org": "admin", "role": "owner"}], "exp": 1_790_860_000}),
        );
        assert_eq!(
            verifier.verify(&format!("Bearer {tok1}"), now).await,
            Ok(())
        );
        // Cached sync check passes once JWKS is warm.
        assert_eq!(
            verifier.verify_cached(&format!("Bearer {tok1}"), now),
            Ok(())
        );

        *current.lock().unwrap() = jwks2;
        let tok2 = sign_es256(
            &kp2,
            "k2",
            &json!({"iss": "https://hanzo.id", "sub": "admin/hanzo-cloud", "type": "application", "owner": "hanzo", "exp": 1_790_860_000}),
        );
        assert_eq!(
            verifier.verify(&format!("Bearer {tok2}"), now).await,
            Ok(())
        );

        let tok3 = sign_es256(
            &kp2,
            "k3-unknown",
            &json!({"iss": "https://hanzo.id", "sub": "admin/hanzo-cloud", "type": "application", "owner": "hanzo", "exp": 1_790_860_000}),
        );
        assert!(matches!(
            verifier.verify(&format!("Bearer {tok3}"), now).await,
            Err(AuthError::Unauthorized(_))
        ));

        server.abort();
    }

    #[tokio::test]
    async fn verifies_rs256_jwk_and_rejects_static_and_non_admin_tokens() {
        let jwks = r#"{"keys":[{"kty":"RSA","kid":"cert-admin-rs256","alg":"RS256","use":"sig","n":"kbIq69HKNb5aN8QRH8aLmrwCZKPKNrq-D4ETifXhewqDrzIuBq0OqPZ306Nqo7aiavpYglvzNWJyoyY6AzuqqWLod88A26LTCS-GjoytLfAH1Jvi7HWv_ZlUmu7gEIU1KWKwwzZf_Gr7dX1PnWWBMv_hq7aUwFTdvArQuPVi2ZJblW8KfGN6lTeC52McGa5MzrTgzAD4BB5wDrpuMwh6hjzv54naRNlq5bfrn7dU1UnnBUsYilhP3FrUd60DecOFYdIAA3OBqUxx8feYVxspkbo3JIPZ13wVlEFu_eqp0cOarAdXyV3OExyCTMjjYCsB9s3G4V32IygcEVKmcYCHJw","e":"AQAB"}]}"#;
        let super_jwt = "eyJhbGciOiJSUzI1NiIsInR5cCI6IkpXVCIsImtpZCI6ImNlcnQtYWRtaW4tcnMyNTYifQ.eyJpc3MiOiJodHRwczovL2hhbnpvLmlkIiwic3ViIjoiYWRtaW4veiIsIm93bmVyIjoiYWRtaW4iLCJvcmdzIjpbeyJvcmciOiJhZG1pbiIsInJvbGUiOiJvd25lciJ9XSwiZXhwIjoxNzkwODYwMDAwfQ.ZA6uC10-RN4C-it6jfLApaMs2S-enNvaUkwtBUHc-Qpt-ydJxiy9Y62ZtR_assMpIipv1h94W33jC4RXVHkSKS8gw2H-tBMz3gnVo0bf03_2GYZyUwBtHTUhNAoWvuCMj56JH8rp2KJdxy_lrpsph91JHsIeVfxRv-OEmZmAEUu1duoL0hALSj2Ri3wjXAyw5uAJPqQ_3XAFlPVn2peWkskv38e7TMhZ13xBj0tSFBZTSfBg6zJlwoiQcH7t-999NJTzhFrf3nggKVIaDJeiK05O6SbMzaqnxwlMtK-x1h-8J8MAEMtrKEOmlIHMqEtvozO4flPcIa16kKBGDkHyaw";
        let user_jwt = "eyJhbGciOiJSUzI1NiIsInR5cCI6IkpXVCIsImtpZCI6ImNlcnQtYWRtaW4tcnMyNTYifQ.eyJpc3MiOiJodHRwczovL2hhbnpvLmlkIiwic3ViIjoiaGFuem8vYWxpY2UiLCJvd25lciI6ImhhbnpvIiwib3JncyI6W3sib3JnIjoiaGFuem8iLCJyb2xlIjoiYWRtaW4ifV0sImV4cCI6MTc5MDg2MDAwMH0.We6b6EYb7bk0Kuq2CnovXz-7dMpRFFnCMJEl1-s7JFopd4j954UeRmuYAnYuul-TvIK6QynI64zCQHcPh07ArNnUpp0rjnfpFmhc8OI4abW59VVjJHwue_NNlnJdYRsOjURAeRBrKBxZzc4T-VdvbepVbXH2MT9ba9b_3kt6W9nOLBB8_mJaRDJd9wLt6VmpefIwMVCksWQ-AdDxYyD4tPxXJbxfxdvWoA6IHQrifDaP0i1g4dUIDYo3-VrgCKxx8IaxmonjVeutXHYuTBPC82izx6FW57IwkWAb7lSBVdk-QMeat8FHhYWdo-SHAebZdv69TNYsiDD0j4g2obYAQg";
        let verifier = IamVerifier::from_jwks(
            jwks,
            vec!["https://hanzo.id".into()],
            vec!["admin/hanzo-cloud".into()],
        )
        .unwrap();
        let now = UNIX_EPOCH + Duration::from_secs(1_790_856_000);

        assert_eq!(
            verifier.verify(&format!("Bearer {super_jwt}"), now).await,
            Ok(())
        );
        assert!(matches!(
            verifier.verify(&format!("Bearer {user_jwt}"), now).await,
            Err(AuthError::Forbidden(_))
        ));
        assert!(matches!(
            verifier.verify("Bearer static-admin-token", now).await,
            Err(AuthError::Unauthorized(_))
        ));
        assert!(matches!(
            verifier.verify(&format!("Bearer {super_jwt}x"), now).await,
            Err(AuthError::Unauthorized(_))
        ));
    }
}

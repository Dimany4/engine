//! Deterministic Enso policy. Construct a registry from healthy, authorized
//! endpoints and intersect caller consent with operator policy before routing.
//! A route is a suggestion; dispatch must still enforce residency and safety.
use crate::{
    Backend, Classifier, Heuristic, Level, Modality, ModelCard, Registry, Request, Route,
    RoutePolicy, Slo, User,
};

/// Local only by default. Never loads a model, opens a socket or reads a prompt file.
#[derive(Default)]
pub struct Enso<'a> {
    pub cloud: &'a [(&'a str, &'a str)],
}

impl RoutePolicy for Enso<'_> {
    fn route(&self, req: &Request, _: &User, slo: &Slo, registry: &Registry) -> Route {
        let modality = req.target_modality();
        // The public model card has no quality or latency telemetry.
        if !matches!(modality, Modality::Text | Modality::Vision)
            || slo.max_latency_ms != 0.0
            || slo.min_quality != 0.0
            || !slo.max_cost.is_finite()
            || slo.max_cost < 0.0
        {
            return Route::refused(0.0);
        }
        let task = Heuristic.classify(req);
        let key = |m: &ModelCard| (!m.backend.is_local(), !m.tasks.contains(&task));
        let best = registry
            .for_task(task)
            .filter(|m| {
                let cost = m.cost_per_1k;
                !m.id.trim().is_empty()
                    && m.id != crate::REFUSED_MODEL
                    && (!(req.has_media || modality == Modality::Vision) || m.vision)
                    && req.approx_tokens <= m.max_context
                    && cost.is_finite()
                    && cost >= 0.0
                    && (slo.max_cost == 0.0 || cost <= f64::from(slo.max_cost))
                    && match &m.backend {
                        Backend::Local { .. } => true,
                        Backend::Cloud { provider } => {
                            !provider.trim().is_empty()
                                && self.cloud.contains(&(provider.as_str(), m.id.as_str()))
                        }
                    }
            })
            .min_by(|a, b| {
                key(a)
                    .cmp(&key(b))
                    .then_with(|| a.cost_per_1k.total_cmp(&b.cost_per_1k))
                    .then_with(|| a.id.cmp(&b.id))
            });
        let Some(card) = best else {
            return Route::refused(0.0);
        };
        // Dispatch resolves by ID. Ambiguity could switch a local choice to a remote endpoint.
        if registry.models.iter().filter(|m| m.id == card.id).count() != 1 {
            return Route::refused(0.0);
        }
        Route {
            model: card.id.clone(),
            level: Level::Balanced,
            modality,
            confidence: crate::route::COLD_START_CONFIDENCE,
        }
    }
}

/// Borrow the immutable registry once. Rebuild when health, placement or
/// pricing changes. Caller-specific cloud consent is checked on every lookup.
pub struct PreparedEnso<'r> {
    buckets: [Vec<(&'r ModelCard, bool)>; 8],
}

impl Enso<'_> {
    pub fn prepare(registry: &Registry) -> PreparedEnso<'_> {
        let mut counts = std::collections::HashMap::new();
        for card in &registry.models {
            *counts.entry(card.id.as_str()).or_insert(0usize) += 1;
        }
        let buckets = crate::Task::ALL.map(|task| {
            let mut entries:Vec<_>=registry.for_task(task)
                .filter(|m| !m.id.trim().is_empty() && m.id != crate::REFUSED_MODEL
                    && m.cost_per_1k.is_finite() && m.cost_per_1k>=0.0
                    && !matches!(&m.backend,Backend::Cloud{provider} if provider.trim().is_empty()))
                .map(|m|(m,counts[m.id.as_str()]==1)).collect();
            let key = |m: &ModelCard| (!m.backend.is_local(), !m.tasks.contains(&task));
            entries.sort_unstable_by(|(a, _), (b, _)| {
                key(a)
                    .cmp(&key(b))
                    .then_with(|| a.cost_per_1k.total_cmp(&b.cost_per_1k))
                    .then_with(|| a.id.cmp(&b.id))
            });
            entries
        });
        PreparedEnso { buckets }
    }
}

impl PreparedEnso<'_> {
    /// The classifier can suggest a task only. It cannot expand permissions.
    pub fn route_with(
        &self,
        policy: &Enso<'_>,
        req: &Request,
        slo: &Slo,
        classifier: &dyn Classifier,
    ) -> Route {
        let modality = req.target_modality();
        if !matches!(modality, Modality::Text | Modality::Vision)
            || slo.max_latency_ms != 0.0
            || slo.min_quality != 0.0
            || !slo.max_cost.is_finite()
            || slo.max_cost < 0.0
        {
            return Route::refused(0.0);
        }
        let task = req.task_hint.unwrap_or_else(|| classifier.classify(req));
        for &(card, unique) in &self.buckets[task.index()] {
            if req.approx_tokens > card.max_context
                || ((req.has_media || modality == Modality::Vision) && !card.vision)
                || (slo.max_cost > 0.0 && card.cost_per_1k > f64::from(slo.max_cost))
            {
                continue;
            }
            if let Backend::Cloud { provider } = &card.backend {
                if !policy
                    .cloud
                    .contains(&(provider.as_str(), card.id.as_str()))
                {
                    continue;
                }
            }
            if !unique {
                return Route::refused(0.0);
            }
            return Route {
                model: card.id.clone(),
                level: Level::Balanced,
                modality,
                confidence: crate::route::COLD_START_CONFIDENCE,
            };
        }
        Route::refused(0.0)
    }

    pub fn route(&self, policy: &Enso<'_>, req: &Request, slo: &Slo) -> Route {
        self.route_with(policy, req, slo, &FastRules)
    }
}

// The legacy classifier scans the entire prompt separately for each keyword.
// Visit ASCII bytes once and keep the best priority seen, even if it occurred
// later in the prompt. Unicode stays on the original case-folding path.
struct FastRules;
impl Classifier for FastRules {
    fn classify(&self, req: &Request) -> crate::Task {
        use crate::Task::*;
        if req.task_hint.is_some()
            || req.has_media
            || req.approx_tokens >= 32_000
            || !req.text.is_ascii()
        {
            return Heuristic.classify(req);
        }
        let bytes = req.text.as_bytes();
        let mut best = if req.approx_tokens <= 16 {
            CheapChat
        } else {
            General
        };
        for (i, b) in bytes.iter().enumerate() {
            let at = |s: &[u8]| {
                bytes[i..]
                    .get(..s.len())
                    .is_some_and(|v| v.eq_ignore_ascii_case(s))
            };
            match b.to_ascii_lowercase() {
                b'`' if at(b"```") => return Code,
                b'c' if at(b"code") || at(b"compile") => return Code,
                b'f' if at(b"function") => return Code,
                b'b' if at(b"bug") => return Code,
                b's' if at(b"stack trace") => return Code,
                b'r' if at(b"refactor") => return Code,
                b'p' if at(b"prove") => best = Math,
                b't' if at(b"theorem") => best = Math,
                b'i' if at(b"integral") => best = Math,
                b'e' if at(b"equation") => best = Math,
                b'c' if at(b"calculate") => best = Math,
                b's' if at(b"solve for") => best = Math,
                _ if best == Math => continue,
                b'w' if at(b"why") => best = Reasoning,
                b'r' if at(b"reason") => best = Reasoning,
                b's' if at(b"step by step") => best = Reasoning,
                b'a' if at(b"analyze") => best = Reasoning,
                b'e' if at(b"explain how") => best = Reasoning,
                b't' if at(b"trade-off") => best = Reasoning,
                _ if best == Reasoning => continue,
                b'w' if at(b"write a story") => best = Creative,
                b'p' if at(b"poem") => best = Creative,
                b'c' if at(b"creative") => best = Creative,
                b'i' if at(b"imagine") => best = Creative,
                b'b' if at(b"brainstorm") => best = Creative,
                _ => {}
            }
        }
        best
    }
}

#[cfg(test)]
#[test]
fn fast_rules_preserve_precedence() {
    let cases = [
        "```",
        "Code",
        "function",
        "BUG",
        "compile",
        "stack trace",
        "refactor",
        "prove",
        "theorem",
        "integral",
        "equation",
        "calculate",
        "solve for",
        "why",
        "reason",
        "step by step",
        "analyze",
        "explain how",
        "trade-off",
        "write a story",
        "poem",
        "creative",
        "imagine",
        "brainstorm",
        "ø",
        "",
        "hello",
    ];
    for a in cases {
        for b in cases {
            let q = Request {
                text: format!("{a} {b}"),
                ..Default::default()
            };
            assert_eq!(FastRules.classify(&q), Heuristic.classify(&q), "{}", q.text);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Task;
    fn card(id: &str, backend: Backend) -> ModelCard {
        ModelCard {
            id: id.into(),
            backend,
            tasks: vec![Task::General],
            max_context: 4096,
            vision: false,
            cost_per_1k: 1.,
        }
    }
    fn remote() -> ModelCard {
        card(
            "other",
            Backend::Cloud {
                provider: "partner".into(),
            },
        )
    }
    fn pick(p: &Enso, pool: Vec<ModelCard>, req: Request, slo: Slo) -> Route {
        p.route(&req, &User::anonymous(), &slo, &Registry::new(pool))
    }
    #[test]
    fn consent_is_exact_and_local_wins() {
        let p = Enso {
            cloud: &[("partner", "other")],
        };
        let run = |p: &Enso, pool| pick(p, pool, Request::default(), Slo::default());
        assert!(run(&Enso::default(), vec![remote()]).is_refused());
        assert!(run(
            &Enso {
                cloud: &[("wrong", "other")]
            },
            vec![remote()]
        )
        .is_refused());
        assert_eq!(run(&p, vec![remote()]).model, "other");
        let local = card("zen7", Backend::Local { est_bytes: 1 });
        assert_eq!(run(&p, vec![remote(), local]).model, "zen7");
        assert!(run(
            &p,
            vec![remote(), card("other", Backend::Local { est_bytes: 1 })]
        )
        .is_refused());
    }
    #[test]
    fn unsupported_requests_fail_closed() {
        let p = Enso {
            cloud: &[("partner", "other")],
        };
        for req in [
            Request {
                approx_tokens: 4097,
                ..Default::default()
            },
            Request {
                has_media: true,
                ..Default::default()
            },
            Request {
                modality_hint: Some(Modality::Audio),
                ..Default::default()
            },
        ] {
            assert!(pick(&p, vec![remote()], req, Slo::default()).is_refused());
        }
        for cap in [0.5, f32::NAN] {
            assert!(pick(
                &p,
                vec![remote()],
                Request::default(),
                Slo {
                    max_cost: cap,
                    ..Default::default()
                }
            )
            .is_refused());
        }
    }
}

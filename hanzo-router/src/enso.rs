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

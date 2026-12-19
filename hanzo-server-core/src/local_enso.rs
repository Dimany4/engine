//! Local virtual chat model. No learned assets or remote provider dispatch.
use crate::{decisions::KaiExtension, openai::ChatCompletionRequest};
use either::Either;
use hanzo_engine::{Hanzo, ModelStatus};
use hanzo_router::{Backend, Enso, ModelCard, Registry, Request, Slo, Task};
use std::sync::OnceLock;

pub(crate) fn mode() -> Option<&'static str> {
    static MODE: OnceLock<Option<String>> = OnceLock::new();
    MODE.get_or_init(|| {
        std::env::var("HANZO_ENSO_DECISION_MODEL")
            .ok()
            .map(|x| x.trim().to_owned())
            .filter(|x| !x.is_empty())
    })
    .as_deref()
}

pub(crate) fn loaded(state: &Hanzo, id: &str) -> bool {
    matches!(state.get_model_status(id), Ok(Some(ModelStatus::Loaded)))
}

pub(crate) fn available(base: bool, coder: bool, mode: &str, kai: &KaiExtension) -> bool {
    if !base || !coder || mode == "rules" {
        return base || coder;
    }
    #[cfg(feature = "kai")]
    {
        kai.0.as_ref().is_some_and(|k| k.supports_enso(mode))
    }
    #[cfg(not(feature = "kai"))]
    {
        let _ = kai;
        false
    }
}

fn pool() -> &'static hanzo_router::enso::PreparedEnso<'static> {
    static REGISTRY: OnceLock<Registry> = OnceLock::new();
    static POLICY: OnceLock<hanzo_router::enso::PreparedEnso<'static>> = OnceLock::new();
    POLICY.get_or_init(|| {
        Enso::prepare(REGISTRY.get_or_init(|| {
            Registry::new(
                [("zen7", Task::General), ("zen7-coder", Task::Code)]
                    .into_iter()
                    .map(|(id, task)| ModelCard {
                        id: id.to_owned(),
                        backend: Backend::Local { est_bytes: 0 },
                        tasks: vec![task],
                        max_context: usize::MAX,
                        vision: false,
                        cost_per_1k: 0.0,
                    })
                    .collect(),
            )
        }))
    })
}

fn latest(req: &ChatCompletionRequest) -> String {
    const LIMIT: usize = 4096;
    match &req.messages {
        Either::Right(s) => s.chars().take(LIMIT).collect(),
        Either::Left(msgs) => {
            let Some(content) = msgs
                .iter()
                .rev()
                .find(|m| m.role == "user")
                .and_then(|m| m.content.as_deref())
            else {
                return String::new();
            };
            match content {
                Either::Left(s) => s.chars().take(LIMIT).collect(),
                Either::Right(parts) => parts
                    .iter()
                    .filter_map(|part| part.get("text"))
                    .filter_map(|value| match &**value {
                        Either::Left(s) => Some(s),
                        _ => None,
                    })
                    .flat_map(|s| s.chars().chain(std::iter::once(' ')))
                    .take(LIMIT)
                    .collect(),
            }
        }
    }
}

pub(crate) async fn pick(
    req: &ChatCompletionRequest,
    base: bool,
    coder: bool,
    mode: &str,
    kai: &KaiExtension,
) -> Option<String> {
    match (base, coder) {
        (false, false) => return None,
        (true, false) => return Some("zen7".into()),
        (false, true) => return Some("zen7-coder".into()),
        _ => {}
    }
    let text = latest(req);
    let task_hint = if mode == "rules" {
        None
    } else {
        #[cfg(feature = "kai")]
        {
            Some(kai.0.as_ref()?.enso_task(mode, &text).await?)
        }
        #[cfg(not(feature = "kai"))]
        {
            let _ = kai;
            return None;
        }
    };
    // The selected engine still enforces its actual context and modality limits.
    let route = pool().route(
        &Enso::default(),
        &Request {
            text,
            task_hint,
            ..Default::default()
        },
        &Slo::default(),
    );
    (!route.is_refused()).then_some(route.model)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[tokio::test]
    async fn local_dispatch() {
        let mut req:ChatCompletionRequest=serde_json::from_value(serde_json::json!({
        "model":"enso","messages":[{"role":"user","content":"fix this code"},{"role":"assistant","content":"ok"},{"role":"user","content":"write a poem"}]
    })).unwrap();
        let kai = KaiExtension::default();
        assert!(!available(false, false, "rules", &kai));
        assert!(!available(true, true, "missing", &kai));
        assert!(available(true, false, "rules", &kai));
        assert!(available(true, true, "rules", &kai));
        assert_eq!(
            pick(&req, true, true, "rules", &kai).await.as_deref(),
            Some("zen7")
        );
        req.messages = Either::Right("界".repeat(5000));
        assert_eq!(latest(&req).chars().count(), 4096);
        req.messages = Either::Right("debug this function".into());
        assert_eq!(
            pick(&req, true, true, "rules", &kai).await.as_deref(),
            Some("zen7-coder")
        );
        assert!(pick(&req, true, true, "missing", &kai).await.is_none());
        assert!(pick(&req, false, false, "rules", &kai).await.is_none());
        assert_eq!(
            pick(&req, true, false, "rules", &kai).await.as_deref(),
            Some("zen7")
        );
        assert_eq!(
            pick(&req, false, true, "rules", &kai).await.as_deref(),
            Some("zen7-coder")
        );
    }
}

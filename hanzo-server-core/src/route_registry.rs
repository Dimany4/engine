#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct RouteInfo {
    pub path: &'static str,
    pub methods: &'static str,
    pub kind: RouteKind,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum RouteKind {
    OpenAi,
    Anthropic,
    Hanzo,
    Docs,
    Ui,
}

impl RouteInfo {
    pub const fn new(path: &'static str, methods: &'static str, kind: RouteKind) -> Self {
        Self {
            path,
            methods,
            kind,
        }
    }
}

pub const CHAT_COMPLETIONS_ROUTE: RouteInfo =
    RouteInfo::new("/v1/chat/completions", "POST", RouteKind::OpenAi);
pub const AI_CHAT_COMPLETIONS_ROUTE: RouteInfo =
    RouteInfo::new("/v1/ai/chat/completions", "POST", RouteKind::Hanzo);
pub const ANTHROPIC_MESSAGES_ROUTE: RouteInfo =
    RouteInfo::new("/v1/messages", "POST", RouteKind::Anthropic);
pub const ANTHROPIC_COUNT_TOKENS_ROUTE: RouteInfo =
    RouteInfo::new("/v1/messages/count_tokens", "POST", RouteKind::Anthropic);
pub const COMPLETIONS_ROUTE: RouteInfo =
    RouteInfo::new("/v1/completions", "POST", RouteKind::OpenAi);
pub const DECISIONS_ROUTE: RouteInfo = RouteInfo::new("/v1/decisions", "POST", RouteKind::Hanzo);
pub const AI_DECISIONS_ROUTE: RouteInfo =
    RouteInfo::new("/v1/ai/decisions", "POST", RouteKind::Hanzo);
pub const EMBEDDINGS_ROUTE: RouteInfo = RouteInfo::new("/v1/embeddings", "POST", RouteKind::OpenAi);
pub const MODELS_ROUTE: RouteInfo = RouteInfo::new("/v1/models", "GET", RouteKind::OpenAi);
pub const AI_MODELS_ROUTE: RouteInfo = RouteInfo::new("/v1/ai/models", "GET", RouteKind::Hanzo);
pub const UNLOAD_MODEL_ROUTE: RouteInfo =
    RouteInfo::new("/v1/models/unload", "POST", RouteKind::Hanzo);
pub const RELOAD_MODEL_ROUTE: RouteInfo =
    RouteInfo::new("/v1/models/reload", "POST", RouteKind::Hanzo);
pub const MODEL_STATUS_ROUTE: RouteInfo =
    RouteInfo::new("/v1/models/status", "POST", RouteKind::Hanzo);
pub const TUNE_MODEL_ROUTE: RouteInfo = RouteInfo::new("/v1/models/tune", "POST", RouteKind::Hanzo);
pub const SYSTEM_INFO_ROUTE: RouteInfo = RouteInfo::new("/v1/system/info", "GET", RouteKind::Hanzo);
pub const SYSTEM_DOCTOR_ROUTE: RouteInfo =
    RouteInfo::new("/v1/system/doctor", "POST", RouteKind::Hanzo);
pub const LSA_CONFIG_ROUTE: RouteInfo =
    RouteInfo::new("/v1/lsa", "GET, POST, DELETE", RouteKind::Hanzo);
pub const MEMORY_BANKS_ROUTE: RouteInfo =
    RouteInfo::new("/v1/memory/banks", "GET", RouteKind::Hanzo);
pub const MEMORY_BANKS_MOUNT_ROUTE: RouteInfo =
    RouteInfo::new("/v1/memory/banks/mount", "POST", RouteKind::Hanzo);
pub const MEMORY_BANKS_UNMOUNT_ROUTE: RouteInfo =
    RouteInfo::new("/v1/memory/banks/unmount", "POST", RouteKind::Hanzo);
pub const MEMORY_BANKS_ROLLBACK_ROUTE: RouteInfo =
    RouteInfo::new("/v1/memory/banks/rollback", "POST", RouteKind::Hanzo);
pub const LEARNING_IDENTITY_ROUTE: RouteInfo =
    RouteInfo::new("/v1/learning/identity", "GET", RouteKind::Hanzo);
pub const LEARNING_COMPILE_ROUTE: RouteInfo =
    RouteInfo::new("/v1/learning/compile", "POST", RouteKind::Hanzo);
pub const NEURAL_EDIT_ROUTE: RouteInfo =
    RouteInfo::new("/v1/neural-edit", "POST", RouteKind::Hanzo);
pub const LEARNING_JOB_ROUTE: RouteInfo =
    RouteInfo::new("/v1/learning/jobs/{job_id}", "GET", RouteKind::Hanzo);
pub const LEARNING_EVALUATE_ROUTE: RouteInfo =
    RouteInfo::new("/v1/learning/evaluate", "POST", RouteKind::Hanzo);
pub const LEARNING_ACTIVATE_ROUTE: RouteInfo =
    RouteInfo::new("/v1/learning/activate", "POST", RouteKind::Hanzo);
pub const LEARNING_DEACTIVATE_ROUTE: RouteInfo =
    RouteInfo::new("/v1/learning/deactivate", "POST", RouteKind::Hanzo);
pub const LEARNING_STATUS_ROUTE: RouteInfo =
    RouteInfo::new("/v1/learning/status", "GET", RouteKind::Hanzo);
pub const LEARNING_POLICY_ROUTE: RouteInfo =
    RouteInfo::new("/v1/learning/policy", "PUT", RouteKind::Hanzo);
pub const LEARNING_MEMORIES_ROUTE: RouteInfo =
    RouteInfo::new("/v1/learning/memories", "GET, POST", RouteKind::Hanzo);
pub const LEARNING_MEMORY_ROUTE: RouteInfo = RouteInfo::new(
    "/v1/learning/memories/{entry_id}",
    "GET, DELETE",
    RouteKind::Hanzo,
);
pub const LEARNING_SKILLS_ROUTE: RouteInfo =
    RouteInfo::new("/v1/learning/skills", "GET, POST", RouteKind::Hanzo);
pub const LEARNING_SKILLS_INVALIDATE_ROUTE: RouteInfo = RouteInfo::new(
    "/v1/learning/skills/invalidate",
    "POST",
    RouteKind::Hanzo,
);
pub const LEARNING_SWEEP_ROUTE: RouteInfo =
    RouteInfo::new("/v1/learning/sweep", "POST", RouteKind::Hanzo);
pub const LEARNING_CHECKPOINTS_ROUTE: RouteInfo =
    RouteInfo::new("/v1/learning/checkpoints", "GET", RouteKind::Hanzo);
pub const LEARNING_CHECKPOINTS_EXPORT_ROUTE: RouteInfo = RouteInfo::new(
    "/v1/learning/checkpoints/export",
    "POST",
    RouteKind::Hanzo,
);
pub const LEARNING_CHECKPOINTS_IMPORT_ROUTE: RouteInfo = RouteInfo::new(
    "/v1/learning/checkpoints/import",
    "POST",
    RouteKind::Hanzo,
);
pub const LEARNING_CHECKPOINTS_ROLLBACK_ROUTE: RouteInfo = RouteInfo::new(
    "/v1/learning/checkpoints/rollback",
    "POST",
    RouteKind::Hanzo,
);
pub const LEARNING_RESET_ROUTE: RouteInfo =
    RouteInfo::new("/v1/learning/reset", "DELETE", RouteKind::Hanzo);
pub const LATENT_EDIT_CAPABILITIES_ROUTE: RouteInfo =
    RouteInfo::new("/v1/latent-edits/capabilities", "GET", RouteKind::Hanzo);
pub const LATENT_EDIT_HANDLES_ROUTE: RouteInfo =
    RouteInfo::new("/v1/latent-edits/handles", "POST", RouteKind::Hanzo);
pub const LATENT_EDIT_HANDLE_ROUTE: RouteInfo = RouteInfo::new(
    "/v1/latent-edits/handles/{handle_id}",
    "DELETE",
    RouteKind::Hanzo,
);
pub const HEALTH_ROUTE: RouteInfo = RouteInfo::new("/health", "GET", RouteKind::Hanzo);
/// Prometheus text: the request totals and the engine's load.
pub const METRICS_ROUTE: RouteInfo = RouteInfo::new("/metrics", "GET", RouteKind::Hanzo);
/// The prefix cache's counters.
pub const CACHE_ROUTE: RouteInfo = RouteInfo::new("/cache", "GET", RouteKind::Hanzo);
pub const ROOT_ROUTE: RouteInfo = RouteInfo::new("/", "GET", RouteKind::Hanzo);
pub const RE_ISQ_ROUTE: RouteInfo = RouteInfo::new("/re_isq", "POST", RouteKind::Hanzo);
/// The production model-routing contract consumed by hanzoai/ai cloud-api's
/// `router.Client`. Base path (no `/v1`) is fixed by the merged Go client.
pub const ROUTE_ROUTE: RouteInfo = RouteInfo::new("/route", "POST", RouteKind::Hanzo);
/// The routing decision for a request, without classifying it.
pub const ROUTING_ROUTE: RouteInfo = RouteInfo::new("/v1/route", "POST", RouteKind::Hanzo);
pub const IMAGE_GENERATION_ROUTE: RouteInfo =
    RouteInfo::new("/v1/images/generations", "POST", RouteKind::OpenAi);
pub const TRYON_GENERATION_ROUTE: RouteInfo =
    RouteInfo::new("/v1/images/tryon", "POST", RouteKind::Hanzo);
pub const FILES_ROUTE: RouteInfo = RouteInfo::new("/v1/files", "GET", RouteKind::OpenAi);
pub const FILE_ROUTE: RouteInfo =
    RouteInfo::new("/v1/files/{id}", "GET, DELETE", RouteKind::OpenAi);
pub const FILE_CONTENT_ROUTE: RouteInfo =
    RouteInfo::new("/v1/files/{id}/content", "GET", RouteKind::OpenAi);
pub const SPEECH_GENERATION_ROUTE: RouteInfo =
    RouteInfo::new("/v1/audio/speech", "POST", RouteKind::OpenAi);
pub const MUSIC_GENERATION_ROUTE: RouteInfo =
    RouteInfo::new("/v1/audio/music", "POST", RouteKind::OpenAi);
pub const AUDIO_TRANSCRIPTION_ROUTE: RouteInfo =
    RouteInfo::new("/v1/audio/transcriptions", "POST", RouteKind::OpenAi);
pub const VIDEO_GENERATION_ROUTE: RouteInfo =
    RouteInfo::new("/v1/videos", "POST", RouteKind::OpenAi);
pub const VIDEO_JOB_ROUTE: RouteInfo = RouteInfo::new("/v1/videos/{id}", "GET", RouteKind::OpenAi);
pub const VIDEO_CONTENT_ROUTE: RouteInfo =
    RouteInfo::new("/v1/videos/{id}/content", "GET", RouteKind::OpenAi);
pub const THREED_GENERATION_ROUTE: RouteInfo = RouteInfo::new("/v1/3d", "POST", RouteKind::Hanzo);
pub const THREED_JOB_ROUTE: RouteInfo = RouteInfo::new("/v1/3d/{id}", "GET", RouteKind::Hanzo);
pub const THREED_CONTENT_ROUTE: RouteInfo =
    RouteInfo::new("/v1/3d/{id}/content", "GET", RouteKind::Hanzo);
pub const ANIMATE_ROUTE: RouteInfo = RouteInfo::new("/v1/animate", "POST", RouteKind::Hanzo);
pub const LIPSYNC_ROUTE: RouteInfo = RouteInfo::new("/v1/video/lipsync", "POST", RouteKind::Hanzo);
pub const AGENT_APPROVAL_ROUTE: RouteInfo = RouteInfo::new(
    "/v1/agent/approvals/{approval_id}",
    "POST",
    RouteKind::Hanzo,
);
pub const RESPONSES_ROUTE: RouteInfo = RouteInfo::new("/v1/responses", "POST", RouteKind::OpenAi);
pub const RESPONSE_ROUTE: RouteInfo = RouteInfo::new(
    "/v1/responses/{response_id}",
    "GET, DELETE",
    RouteKind::OpenAi,
);
pub const CANCEL_RESPONSE_ROUTE: RouteInfo = RouteInfo::new(
    "/v1/responses/{response_id}/cancel",
    "POST",
    RouteKind::OpenAi,
);
pub const SESSION_ROUTE: RouteInfo = RouteInfo::new(
    "/v1/sessions/{session_id}",
    "GET, PUT, DELETE",
    RouteKind::Hanzo,
);
pub const TRAINING_CLIENTS_ROUTE: RouteInfo =
    RouteInfo::new("/v1/train/clients", "GET, POST", RouteKind::Hanzo);
pub const TRAINING_CLIENT_ROUTE: RouteInfo =
    RouteInfo::new("/v1/train/clients/{id}", "GET, DELETE", RouteKind::Hanzo);
pub const TRAINING_FORWARD_BACKWARD_ROUTE: RouteInfo = RouteInfo::new(
    "/v1/train/clients/{id}/forward_backward",
    "POST",
    RouteKind::Hanzo,
);
pub const TRAINING_OPTIM_STEP_ROUTE: RouteInfo = RouteInfo::new(
    "/v1/train/clients/{id}/optim_step",
    "POST",
    RouteKind::Hanzo,
);
pub const TRAINING_SAMPLE_ROUTE: RouteInfo =
    RouteInfo::new("/v1/train/clients/{id}/sample", "POST", RouteKind::Hanzo);
pub const TRAINING_SAVE_WEIGHTS_ROUTE: RouteInfo = RouteInfo::new(
    "/v1/train/clients/{id}/save_weights",
    "POST",
    RouteKind::Hanzo,
);
pub const WORLDS_INFERENCE_ROUTE: RouteInfo =
    RouteInfo::new("/v1/worlds/{world}/inference", "POST", RouteKind::Hanzo);

/// Every route the router registers, besides the docs.
pub const API_ROUTES: &[RouteInfo] = &[
    ROOT_ROUTE,
    HEALTH_ROUTE,
    METRICS_ROUTE,
    CACHE_ROUTE,
    MODELS_ROUTE,
    AI_MODELS_ROUTE,
    UNLOAD_MODEL_ROUTE,
    RELOAD_MODEL_ROUTE,
    MODEL_STATUS_ROUTE,
    TUNE_MODEL_ROUTE,
    SYSTEM_INFO_ROUTE,
    SYSTEM_DOCTOR_ROUTE,
    LSA_CONFIG_ROUTE,
    MEMORY_BANKS_ROUTE,
    MEMORY_BANKS_MOUNT_ROUTE,
    MEMORY_BANKS_UNMOUNT_ROUTE,
    MEMORY_BANKS_ROLLBACK_ROUTE,
    LEARNING_IDENTITY_ROUTE,
    LEARNING_COMPILE_ROUTE,
    NEURAL_EDIT_ROUTE,
    LEARNING_JOB_ROUTE,
    LEARNING_EVALUATE_ROUTE,
    LEARNING_ACTIVATE_ROUTE,
    LEARNING_DEACTIVATE_ROUTE,
    LEARNING_STATUS_ROUTE,
    LEARNING_POLICY_ROUTE,
    LEARNING_MEMORIES_ROUTE,
    LEARNING_MEMORY_ROUTE,
    LEARNING_SKILLS_ROUTE,
    LEARNING_SKILLS_INVALIDATE_ROUTE,
    LEARNING_SWEEP_ROUTE,
    LEARNING_CHECKPOINTS_ROUTE,
    LEARNING_CHECKPOINTS_EXPORT_ROUTE,
    LEARNING_CHECKPOINTS_IMPORT_ROUTE,
    LEARNING_CHECKPOINTS_ROLLBACK_ROUTE,
    LEARNING_RESET_ROUTE,
    LATENT_EDIT_CAPABILITIES_ROUTE,
    LATENT_EDIT_HANDLES_ROUTE,
    LATENT_EDIT_HANDLE_ROUTE,
    CHAT_COMPLETIONS_ROUTE,
    AI_CHAT_COMPLETIONS_ROUTE,
    RESPONSES_ROUTE,
    RESPONSE_ROUTE,
    CANCEL_RESPONSE_ROUTE,
    ANTHROPIC_MESSAGES_ROUTE,
    ANTHROPIC_COUNT_TOKENS_ROUTE,
    COMPLETIONS_ROUTE,
    DECISIONS_ROUTE,
    AI_DECISIONS_ROUTE,
    EMBEDDINGS_ROUTE,
    IMAGE_GENERATION_ROUTE,
    TRYON_GENERATION_ROUTE,
    VIDEO_GENERATION_ROUTE,
    VIDEO_JOB_ROUTE,
    VIDEO_CONTENT_ROUTE,
    THREED_GENERATION_ROUTE,
    THREED_JOB_ROUTE,
    THREED_CONTENT_ROUTE,
    SPEECH_GENERATION_ROUTE,
    MUSIC_GENERATION_ROUTE,
    AUDIO_TRANSCRIPTION_ROUTE,
    ANIMATE_ROUTE,
    LIPSYNC_ROUTE,
    FILES_ROUTE,
    FILE_ROUTE,
    FILE_CONTENT_ROUTE,
    SESSION_ROUTE,
    AGENT_APPROVAL_ROUTE,
    RE_ISQ_ROUTE,
    TRAINING_CLIENTS_ROUTE,
    TRAINING_CLIENT_ROUTE,
    TRAINING_FORWARD_BACKWARD_ROUTE,
    TRAINING_OPTIM_STEP_ROUTE,
    TRAINING_SAMPLE_ROUTE,
    TRAINING_SAVE_WEIGHTS_ROUTE,
    WORLDS_INFERENCE_ROUTE,
    ROUTE_ROUTE,
    ROUTING_ROUTE,
];

/// The `/v1` paths the router registers, sorted, each once.
pub fn v1_paths() -> Vec<&'static str> {
    let mut paths: Vec<&'static str> = API_ROUTES
        .iter()
        .map(|route| route.path)
        .filter(|path| path.starts_with("/v1/"))
        .collect();
    paths.sort_unstable();
    paths.dedup();
    paths
}

#[cfg(feature = "swagger-ui")]
pub const SWAGGER_ROUTES: &[RouteInfo] = &[
    RouteInfo::new("/api-doc/openapi.json", "GET", RouteKind::Docs),
    RouteInfo::new("/docs", "GET", RouteKind::Docs),
    RouteInfo::new("/docs/", "GET", RouteKind::Docs),
    RouteInfo::new("/docs/{*rest}", "GET", RouteKind::Docs),
];

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn no_route_is_under_api() {
        #[cfg(feature = "swagger-ui")]
        let docs = SWAGGER_ROUTES;
        #[cfg(not(feature = "swagger-ui"))]
        let docs: &[RouteInfo] = &[];
        for r in API_ROUTES.iter().chain(docs) {
            let top = r.path.split('/').nth(1);
            assert_ne!(top, Some("api"), "{} has an api prefix", r.path);
        }
    }

    /// A path registered twice panics axum, so the registry names each path once.
    #[test]
    fn each_path_once() {
        let mut paths: Vec<_> = API_ROUTES.iter().map(|route| route.path).collect();
        let count = paths.len();
        paths.sort_unstable();
        paths.dedup();
        assert_eq!(paths.len(), count);
    }

    #[test]
    fn v1_paths_are_sorted_and_v1_only() {
        let paths = v1_paths();
        assert!(paths.windows(2).all(|pair| pair[0] < pair[1]));
        assert!(paths.iter().all(|path| path.starts_with("/v1/")));
        for path in [
            "/v1/ai/chat/completions",
            "/v1/ai/decisions",
            "/v1/ai/models",
            "/v1/chat/completions",
            "/v1/completions",
            "/v1/decisions",
            "/v1/messages",
            "/v1/messages/count_tokens",
            "/v1/models",
            "/v1/responses",
        ] {
            assert!(paths.contains(&path), "{path}");
        }
        assert!(!paths.contains(&"/health"));
    }
}

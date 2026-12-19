//! Compare only policy decisions with identical winners. No network or inference.
use hanzo_router::{
    Backend, Enso, ModelCard, Policy, Registry, Request, RoutePolicy, Slo, Task, User,
};
use std::{hint::black_box, time::Instant};

#[test]
fn matched_local_routes() {
    let registry = Registry::new(
        (0..20)
            .map(|i| ModelCard {
                id: format!("local-{i:02}"),
                backend: Backend::Local { est_bytes: 1 << 30 },
                tasks: vec![Task::ALL[i % 8]],
                max_context: 8192,
                vision: true,
                cost_per_1k: 0.0,
            })
            .collect(),
    );
    let requests: Vec<_> = Task::ALL
        .iter()
        .map(|&t| Request {
            task_hint: Some(t),
            approx_tokens: 1024,
            ..Default::default()
        })
        .collect();
    let user = User::anonymous();
    let slo = Slo::default();
    let baseline = Policy::default();
    let enso = Enso::default();
    let policies: [&dyn RoutePolicy; 2] = [&baseline, &enso];
    for req in &requests {
        let first = baseline.route(req, &user, &slo, &registry);
        assert!(!first.is_refused());
        assert_eq!(first, enso.route(req, &user, &slo, &registry));
    }
    let mut samples = [Vec::new(), Vec::new()];
    for round in 0..22 {
        for index in [round % 2, 1 - round % 2] {
            let policy = policies[index];
            let start = Instant::now();
            for i in 0..8000 {
                black_box(policy.route(black_box(&requests[i % 8]), &user, &slo, &registry));
            }
            if round >= 2 {
                samples[index].push(start.elapsed().as_nanos() as u64 / 8000);
            }
        }
    }
    for (label, mut times) in ["baseline", "enso"].into_iter().zip(samples) {
        times.sort_unstable();
        println!(
            "{label} ns/route median={} p95={}",
            (times[9] + times[10]) / 2,
            times[18]
        );
    }
}
#[test]
fn prepared_equivalence_and_timing() {
    use hanzo_router::Classifier;
    struct Coding;
    impl Classifier for Coding {
        fn classify(&self, _: &Request) -> Task {
            Task::Code
        }
    }
    let user = User::anonymous();
    let policy = Enso::default();
    let slo = Slo::default();
    for size in [2, 20, 256] {
        let mut registry = Registry::new(
            (0..size)
                .map(|i| ModelCard {
                    id: format!("local-{i:03}"),
                    backend: Backend::Local { est_bytes: 1 << 30 },
                    tasks: vec![if size == 2 && i == 1 {
                        Task::General
                    } else {
                        Task::ALL[i % 8]
                    }],
                    max_context: 8192,
                    vision: true,
                    cost_per_1k: 0.0,
                })
                .collect(),
        );
        let start = Instant::now();
        let prepared = Enso::prepare(&registry);
        println!("cards={size} build_us={}", start.elapsed().as_micros());
        let hinted = Task::ALL.map(|task| Request {
            task_hint: Some(task),
            approx_tokens: 1024,
            ..Default::default()
        });
        let raw = [
            "Fix this compiler bug",
            "Why did the job stop?",
            "Prove sqrt(2) irrational",
            "Write a story",
            "Review my notes",
            "How do I solve for time?",
            "Check this stack trace",
            "Please summarize",
        ]
        .map(|text| Request {
            text: text.into(),
            approx_tokens: 1024,
            ..Default::default()
        });
        assert_eq!(
            prepared.route_with(&policy, &raw[3], &slo, &Coding),
            policy.route(&hinted[0], &user, &slo, &registry)
        );
        for (label, reqs) in [("hint", &hinted), ("text", &raw)] {
            for req in reqs {
                assert_eq!(
                    prepared.route(&policy, req, &slo),
                    policy.route(req, &user, &slo, &registry)
                );
            }
            let mut samples = [Vec::new(), Vec::new()];
            for r in 0..22 {
                for which in [r % 2, 1 - r % 2] {
                    let start = Instant::now();
                    for i in 0..4000 {
                        let req = black_box(&reqs[i % 8]);
                        black_box(if which == 0 {
                            policy.route(req, &user, &slo, &registry)
                        } else {
                            prepared.route(&policy, req, &slo)
                        });
                    }
                    if r >= 2 {
                        samples[which].push(start.elapsed().as_nanos() as u64 / 4000)
                    }
                }
            }
            for (i, v) in samples.iter_mut().enumerate() {
                v.sort_unstable();
                println!(
                    "cards={size} {label} arm={i} median={} p95={}",
                    (v[9] + v[10]) / 2,
                    v[18]
                );
            }
        }
        registry.models[0].backend = Backend::Cloud {
            provider: "provider".into(),
        };
        let allowed = Enso {
            cloud: &[("provider", "local-000")],
        };
        registry.models.truncate(1);
        let prepared = Enso::prepare(&registry);
        assert!(!prepared.route(&allowed, &hinted[0], &slo).is_refused());
        assert!(prepared
            .route_with(&policy, &raw[0], &slo, &Coding)
            .is_refused());
    }
}

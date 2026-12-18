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

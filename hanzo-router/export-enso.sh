#!/bin/sh
# Export a fresh, history-free source tree. Only regular files on this list.
set -eu
# Run from the repository root.
mkdir -p target
mkdir "target/enso-oss"
mkdir "target/enso-oss/src"
for file in LICENSE NOTICE hanzo-router/src/registry.rs hanzo-router/src/classify.rs hanzo-router/src/route.rs hanzo-router/src/enso.rs; do
    test -f "$file" && test ! -L "$file" || exit 1
done
cp LICENSE NOTICE target/enso-oss/
cp hanzo-router/src/registry.rs hanzo-router/src/classify.rs hanzo-router/src/route.rs hanzo-router/src/enso.rs target/enso-oss/src/
cat > "target/enso-oss/Cargo.toml" <<'EOF'
[workspace]
[package]
name = "enso-router"
version = "0.1.0"
edition = "2021"
license = "MIT"
[dependencies]
serde = { version = "1", features = ["derive"] }
EOF
cat > "target/enso-oss/src/lib.rs" <<'EOF'
pub mod classify;
pub mod enso;
pub mod registry;
pub mod route;
pub use classify::{Classifier, Heuristic, Request};
pub use enso::Enso;
pub use registry::{Backend, Level, Modality, ModelCard, Registry, Task};
pub use route::{Route, RoutePolicy, Slo, User, REFUSED_MODEL};
EOF

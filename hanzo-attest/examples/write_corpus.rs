use hanzo_attest::{corpus, sha256_hex};
use std::{fs, path::Path};

fn main() {
    let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("fixtures");
    if dir.exists() {
        fs::remove_dir_all(&dir).unwrap();
    }
    fs::create_dir_all(&dir).unwrap();
    let cases = corpus::cases();
    for c in &cases {
        fs::write(dir.join(format!("{}.json", c.name)), &c.bytes).unwrap();
    }
    let manifest = corpus::manifest(&cases);
    fs::write(dir.join("manifest.json"), &manifest).unwrap();
    println!("manifest {}", sha256_hex(&manifest));
}

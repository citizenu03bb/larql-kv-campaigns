set -eu
export CARGO_TARGET_DIR="$PWD/build"
cd src
cargo build --offline --locked --release -j 6 -p larql-lql --lib
cargo test --offline --locked --release -j 6 -p larql-compute --features heavy_tests -- --quiet

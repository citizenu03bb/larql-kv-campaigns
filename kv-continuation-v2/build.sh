set -eu
deps=../kv-continuation-v1/build/release/deps
set -- --edition=2021 -C opt-level=3 -L dependency=$deps
for dep in larql_compute larql_inference larql_models larql_vindex serde-b0cafbad963f55dd serde_json-41b06630c2729786 sha2 ndarray; do
  f=$(find "$deps" -name "lib$dep*.rlib" | grep -E "/lib${dep%-*}-[0-9a-f]+.rlib$")
  test -f "$f"
  set -- "$@" --extern "${dep%-*}=$f"
done
rustc "$@" --test kv.rs -o unit
./unit -q
rustc "$@" kv.rs -o kv

set -eu
deps=build/release/deps
(cd src && CARGO_TARGET_DIR="$PWD/../build" cargo build --offline --locked --release -j 6 -p larql-lql --lib --message-format=json > ../artifacts.jsonl)
python3 - <<'PY' > linked.txt
import json
from pathlib import Path
art={}
for line in Path('artifacts.jsonl').read_text().splitlines():
    d=json.loads(line)
    if d['reason']=='compiler-artifact':
        for name in d['filenames']:
            if name.endswith('.rlib'):art.setdefault(d['target']['name'],set()).add(name)
for name in 'larql_compute larql_inference larql_models larql_vindex ndarray sha2 serde serde_json'.split():
    paths=art[name]
    if len(paths)>1:
        suffix={'serde':'b0cafbad963f55dd','serde_json':'41b06630c2729786'}[name]
        paths={s for s in paths if suffix in s}
    path,=paths
    print(name+'='+path)
PY
set -- --edition=2021 -C opt-level=3 -L dependency=$deps
while read -r line; do set -- "$@" --extern "$line"; done < linked.txt
rustc "$@" --test kv.rs -o unit
./unit -q
rustc "$@" kv.rs -o kv
./kv /mnt/models/larql-vindexes/gemma-4-e4b-upstream-20260811-q4k.vindex check

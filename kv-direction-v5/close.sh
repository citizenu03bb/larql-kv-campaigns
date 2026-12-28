set -eu
export OPENBLAS_NUM_THREADS=1
py=/home/pat/Projects/pokeprice/.venv/bin/python
test -f run/post.json
if ! test -f run.sha256; then
 find run -type f -print0 | LC_ALL=C sort -z | xargs -0 sha256sum > run.sha256
fi
"$py" -B -m unittest -q
"$py" -B audit.py
if test -f contrast.py; then "$py" -B contrast.py; fi

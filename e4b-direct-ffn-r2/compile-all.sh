set -eu
test -f ../e4b-direct-ffn-r1/run/receipt.json
if ! test -d build; then cp -a --reflink=auto ../e4b-direct-ffn-r1/build .; fi
export OPENBLAS_NUM_THREADS=1
bash cargo.sh > cargo.log 2>&1 || { tail -16 cargo.log; exit 1; }
grep -E 'test result|^error' cargo.log
bash build.sh >build.log 2>&1 || { tail -12 build.log; exit 1; }
grep -E 'test result|^error' build.log

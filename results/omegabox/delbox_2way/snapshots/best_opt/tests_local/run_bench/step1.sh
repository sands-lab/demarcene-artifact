#!/bin/bash
cd /tmp/work/delbox_2way/run-101961/workspace/delbox_2way || exit 1
cargo build --release --offline > tests_local/run_bench/build.log 2>&1
echo "BUILD_RC=$?"
python3 tests_local/e2e.py > tests_local/run_bench/e2e.log 2>&1
echo "E2E_RC=$?"
tail -5 tests_local/run_bench/e2e.log
echo "perf=$(command -v perf) strace=$(command -v strace) nproc=$(nproc)"
echo DONE

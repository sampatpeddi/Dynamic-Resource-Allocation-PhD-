#!/usr/bin/env bash
# Copies the code that Terraform packages (Lambda zip + worker bundle) into ./build
set -euo pipefail
cd "$(dirname "$0")"
rm -rf build && mkdir -p build/lambda build/worker
# Lambda: only the pure scaling logic (no numpy / sklearn needed)
cp scaler_core.py scaler_lambda.py build/lambda/
# Worker bundle (EC2): executor + analyzer helpers + allocator + this worker
cp worker.py ../executor.py ../sql_analyzer.py ../allocator.py build/worker/
cp ../requirements.txt build/worker/
echo "build/ ready: $(ls build/lambda | wc -l) lambda files, $(ls build/worker | wc -l) worker files"

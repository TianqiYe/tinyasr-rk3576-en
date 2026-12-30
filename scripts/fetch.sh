#!/usr/bin/env bash
# Pinned, verified downloads only. No credentials or audio sent to the model host.
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p assets build/include
stage=$(mktemp -d ./assets/.fetch.XXXXXXXX)
trap 'rm -rf -- "$stage"' EXIT

model_rev=0b8ad96c026b90e3d47e20fa2b3d7b0c87a68239
sdk_rev=2c723177a94fac65cbc036d722907ddbc91980cf
sample_rev=c331e9ca30b539cb5104150cabd654b6d6cd011c

verified() {
    [[ -f $1 ]] && printf '%s  %s\n' "$2" "$1" | sha256sum --check --status
}

# Small GitHub files fit the Contents API. Never check unverified downloads into Git.
github_file() {
    local source=$1 target=$2 digest=$3
    if verified "$target" "$digest"; then return; fi
    echo "Fetching $target" >&2
    gh api "repos/$source" --jq .content | base64 -d > "$stage/new"
    verified "$stage/new" "$digest" || { echo "Bad SHA256: $target" >&2; exit 1; }
    mv "$stage/new" "$target"
}

model() {
    local source=$1 target=$2 compressed=$3 digest=$4
    if verified "$target" "$digest"; then return; fi
    echo "Fetching $source" >&2
    curl --proto '=https' --proto-redir '=https' -fsSL --retry 3 --connect-timeout 15 \
        "https://huggingface.co/TelegramMessenger/TinyASR/resolve/$model_rev/models/$source" \
        -o "$stage/model.gz"
    verified "$stage/model.gz" "$compressed" || { echo "Bad SHA256: $source" >&2; exit 1; }
    gzip -dc "$stage/model.gz" > "$stage/new"
    verified "$stage/new" "$digest" || { echo "Bad SHA256: $target" >&2; exit 1; }
    mv "$stage/new" "$target"
}

case "${1:-models}" in
    models)
        model en-ru-uk.tzf.gz assets/en.tzf \
            5215d4e6c90b9c119f1267862d83833ba5b6ea9c28c5df4ebefe4265e26f2f53 \
            78ab8bfdf294829dcc804ec9403283bb9ce4e69483ea59812c49ea5934b7ee69
        model silero_vad.onnx.gz assets/vad.onnx \
            4f4fd094f7d05a852d037c5c190c91fd2c0b87047f4f788da63ad7322e7fbc13 \
            f6f4407b41e05e277e7f5cfd9b9ae957b1dfe763c6076a934734c0b448e09b31
        ;;
    headers)
        base=airockchip/rknn-toolkit2/contents/rknpu2/runtime/Linux/librknn_api/include
        github_file "$base/rknn_api.h?ref=$sdk_rev" build/include/rknn_api.h \
            2d4160cd868efd7b83a72587e411c16d6972da5876e067bd73665cea778ce666
        github_file "$base/rknn_matmul_api.h?ref=$sdk_rev" build/include/rknn_matmul_api.h \
            aaadd9a7118de30a06b222996b6731db77095d00f5931a7a98c83a67f14a4d42
        ;;
    sample)
        github_file "ggml-org/whisper.cpp/contents/samples/jfk.wav?ref=$sample_rev" assets/jfk.wav \
            59dfb9a4acb36fe2a2affc14bacbee2920ff435cb13cc314a08c13f66ba7860e
        ;;
    *) echo 'Usage: scripts/fetch.sh [models|headers|sample]' >&2; exit 2 ;;
esac

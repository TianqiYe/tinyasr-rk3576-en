# TinyASR English on RK3576

Transcribe English audio files offline on a Rockchip RK3576. The native Rust driver runs [TinyASR](https://github.com/dkaraush/tinyasr) with either CPU-only inference or a **hybrid CPU + NPU** backend. Both modes use the same English model and greedy decoder. This is a file transcription tool, not a web service or microphone recorder.

**Start with CPU for a short, one-off recording.** For a batch, pass all files to one hybrid invocation so that the NPU prepares the weights just once.

## Build on the device

Tested on ARM64 Linux (Lapis RK3576) with Rockchip RKNN runtime 2.5.0, Rust 1.95, GCC 15 and FFmpeg. Both execution modes share one executable and require the RKNN runtime. You also need Bash, GNU coreutils, taskset, gzip, curl and awk. The GitHub downloads use the authenticated GitHub CLI (`gh`). No Python, Cargo packages, or model conversion toolkit are needed.

1. Confirm that the board has a working RKNN driver and `librknnrt.so`. The build looks in `/usr/lib/aarch64-linux-gnu/`. Set `RKNN_RUNTIME` to an absolute library filename to override this.
2. Review the [Rockchip SDK terms](https://github.com/airockchip/rknn-toolkit2/blob/2c723177a94fac65cbc036d722907ddbc91980cf/LICENSE). Use your matching SDK by setting `RKNN_INCLUDE` to its include directory, or, if you accept those terms, fetch the two pinned headers as below.
3. Download the English and voice-activity models and compile:

~~~bash
gh repo clone TianqiYe/tinyasr-rk3576-en
cd tinyasr-rk3576-en
./scripts/fetch.sh headers    # skip if RKNN_INCLUDE is set
./scripts/fetch.sh models
./build.sh
~~~

The fetch script checks SHA-256 hashes before installing files. The recognition pack is Telegram's shared **en-ru-uk** model (33.4 MB compressed); the driver always requests English. Nothing is fetched during transcription. Model weights, recordings, binaries, runtime libraries and SDK headers are excluded from Git.

## Transcribe

~~~bash
./transcribe --cpu note.m4a
./transcribe --hybrid first.wav second.mp3 third.flac
./transcribe interview.wav > transcript.txt  # hybrid by default
~~~

The wrapper decodes the first audio stream from each local file to mono 16 kHz PCM. Each file starts with a fresh decoder. Transcripts go to stdout in input order. Timings and NPU counters go to stderr. Check `npu_calls` and `errors`: unsupported projections stay on the CPU, and a failed NPU operation falls back to CPU. Silence may not need any NPU calls.

- `THREADS=4` controls CPU threads (1–8). `CORES=4-7` selects the four fast cores on this board; override for other CPU affinity layouts.
- `PASSES=1` controls runs per file (1–100). Additional passes repeat the transcript and reuse weights in-process. There is no persistent daemon.
- Audio stays local. The wrapper creates a private temporary directory for decoded audio and removes it on normal exit. Budget about 230 MB of temp space per hour of input across the batch. The driver reads one full decoded file into memory at a time.

## Verify on hardware

~~~bash
./scripts/fetch.sh sample     # optional 11-second JFK speech clip
./scripts/benchmark.sh
~~~

The benchmark runs four passes per backend. It checks the expected English transcript each time, requires positive NPU call counts in hybrid mode and zero in CPU mode, and rejects RKNN errors. It reports the median of passes 2–4. Sample run on one Lapis RK3576 with four threads:

| Backend | First pass | Warm median | NPU calls per pass |
| --- | ---: | ---: | ---: |
| CPU | 1.38 s | 1.37 s | 0 |
| CPU + NPU | 3.33 s | 1.07 s | 1,187 |

The first hybrid pass includes lazy NPU weight preparation. Model loading (~0.54 s) and FFmpeg decoding are separate from the pass times. These numbers describe **one clip**, not a general accuracy or speed guarantee. All eight transcripts matched on that clip.

## Implementation and sources

- [English driver](src/main.rs): runs the upstream full-context file recognizer with beam width 1. No automatic language detection.
- [Rust dispatch](src/offload.rs) and [C bindings](src/rk.c): unpack eligible quantized linear weights, prepare a cached RKNN matmul context per projection and send up to 64 rows at once. Activations and weights use FP16 on the NPU with FP32 output. CPU code handles bias, features, VAD, attention logic, decoding, and other operations. The compressed download size does not reflect resident memory use.
- [Vendored TinyASR](vendor/tinyasr) is from [c2e03f2](https://github.com/dkaraush/tinyasr/tree/c2e03f26442ab2e4b9e14c3919a85eede2f86d84) under its [Apache 2.0 license](vendor/tinyasr/LICENSE). The first commit preserves the original Rust source. Local changes in `kernels.rs`, `model.rs`, and `lib.rs` add dispatch, batching and counters.
- External assets: [Telegram TinyASR model and Silero VAD](https://huggingface.co/TelegramMessenger/TinyASR/tree/0b8ad96c026b90e3d47e20fa2b3d7b0c87a68239/models), [Rockchip SDK](https://github.com/airockchip/rknn-toolkit2/tree/2c723177a94fac65cbc036d722907ddbc91980cf), and [whisper.cpp speech sample](https://github.com/ggml-org/whisper.cpp/blob/c331e9ca30b539cb5104150cabd654b6d6cd011c/samples/jfk.wav). These are downloaded separately under their respective terms.

//! English-only TinyASR file driver. See ../transcribe for decoding and flags.
use std::env;
use std::fs;
use std::process::ExitCode;
use std::time::Instant;
use tinyasr::{Models, Transcription};

fn recognize(model: &Models, samples: &[f32]) -> Result<String, String> {
    let mut decoder = Transcription::new(model, "en", 1)?;
    let mut text = String::new();
    let mut append = |word: tinyasr::Word| {
        if !text.is_empty() && !word.join {
            text.push(' ');
        }
        text.push_str(&word.text);
    };
    for chunk in samples.chunks(80_000) {
        decoder.push(chunk);
        decoder.by_ref().flatten().for_each(&mut append);
    }
    decoder.finish();
    decoder.flatten().for_each(append);
    Ok(text)
}

fn number(s: &str, max: usize) -> Result<usize, String> {
    s.parse::<usize>()
        .ok()
        .filter(|v| (1..=max).contains(v))
        .ok_or_else(|| format!("expected a number in 1..={max}, got {s}"))
}

fn run() -> Result<(), String> {
    let args: Vec<_> = env::args().collect();
    if args.len() < 6 {
        return Err("use ./transcribe [--cpu|--hybrid] FILE [FILE ...]".to_owned());
    }
    let passes = number(&args[3], 100)?;
    let threads = number(&args[4], 8)?;
    let start = Instant::now();
    let mut model = Models::load_file(&args[1], &args[2])?;
    model.set_threads(threads);
    eprintln!("lang=en threads={threads} model_load={:.4}s", start.elapsed().as_secs_f64());

    for (index, path) in args[5..].iter().enumerate() {
        let bytes = fs::read(path).map_err(|e| format!("reading PCM: {e}"))?;
        if bytes.is_empty() || bytes.len() % 4 != 0 {
            return Err(format!("empty or incomplete PCM for file {}", index + 1));
        }
        let pcm: Vec<f32> = bytes.chunks_exact(4)
            .map(|b| f32::from_le_bytes(b.try_into().unwrap()))
            .collect();
        drop(bytes);
        let audio = pcm.len() as f64 / 16_000.;
        for pass in 1..=passes {
            let start = Instant::now();
            let text = recognize(&model, &pcm)?;
            let seconds = start.elapsed().as_secs_f64();
            let [calls, macs, plans, errors] = tinyasr::rk_stats();
            eprintln!(
                "file={} pass={pass} audio={audio:.3} sec={seconds:.4} realtime={:.2} \
                 npu_calls={calls} npu_gmac={:.3} plans={plans} errors={errors}",
                index + 1, audio / seconds, macs as f64 / 1e9
            );
            println!("{text}");
        }
    }
    Ok(())
}

fn main() -> ExitCode {
    match run() {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("tinyasr-en: {e}");
            ExitCode::FAILURE
        }
    }
}

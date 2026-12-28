//! Many threads ask for the llama.cpp backend at the same moment. All of them
//! must get it. This is its own test binary: nothing else in this process may
//! initialise the backend first, so the threads race on the first call.

use std::sync::{Arc, Barrier};

#[test]
fn many_threads_asking_at_once_all_get_the_backend() {
    const THREADS: usize = 16;
    let barrier = Arc::new(Barrier::new(THREADS));
    let handles: Vec<_> = (0..THREADS)
        .map(|_| {
            let barrier = Arc::clone(&barrier);
            std::thread::spawn(move || {
                barrier.wait();
                gguf_embed::backend().map(|_| ()).map_err(|e| e.to_string())
            })
        })
        .collect();
    let results: Vec<Result<(), String>> = handles
        .into_iter()
        .map(|h| h.join().expect("thread panicked"))
        .collect();
    let failures: Vec<&String> = results.iter().filter_map(|r| r.as_ref().err()).collect();
    assert!(
        failures.is_empty(),
        "{} of {THREADS} threads failed to get the backend: {failures:?}",
        failures.len()
    );
}

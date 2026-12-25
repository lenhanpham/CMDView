//! Minimal std-only `block_on` executor (avoids pulling an external async runtime crate).

use std::future::Future;
use std::pin::pin;
use std::task::{Context, Poll, Waker};
use std::time::Duration;

/// Poll a future to completion on the current thread without external dependencies.
pub(crate) fn block_on<F: Future>(fut: F) -> F::Output {
    let mut fut = pin!(fut);
    let waker = Waker::noop();
    let mut cx = Context::from_waker(waker);
    let mut spins = 0u32;
    loop {
        match fut.as_mut().poll(&mut cx) {
            Poll::Ready(out) => return out,
            Poll::Pending => {
                if spins < 32 {
                    std::thread::yield_now();
                    spins += 1;
                } else {
                    std::thread::sleep(Duration::from_micros(200));
                }
            }
        }
    }
}

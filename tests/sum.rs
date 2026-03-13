#![allow(unused)]

use rstsr::prelude::*;
use std::hint::black_box;

#[test]
fn test_sum() {
    let time = std::time::Instant::now();
    let a = rt::arange(64.0 * 4096.0 * 4096.0).into_shape((64, 4096, 4096));
    println!("create time: {:?}", time.elapsed());
    for _ in 0..10 {
        let time = std::time::Instant::now();
        let b = black_box(a.sum_axes(-2));
        println!("sum time: {:?}", time.elapsed());
    }
}

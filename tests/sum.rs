#![allow(unused)]

use rstsr::prelude::*;
use std::hint::black_box;
extern crate tblis_src;

#[test]
fn test_sum() {
    let time = std::time::Instant::now();
    let device = DeviceFaer::default();
    let a = rt::arange((64.0 * 4096.0 * 4096.0, &device)).into_shape((64, 4096, 4096));
    println!("create time: {:?}", time.elapsed());

    // 155 msec
    println!("=== sum all ===");
    for i in 0..10 {
        let time = std::time::Instant::now();
        let b = black_box(a.sum_all());
        println!("sum time: {:?}", time.elapsed());
        if i == 0 {
            println!("sum_result: {}", b);
        }
    }

    // 155 msec
    println!("=== sum axes -1 ===");
    for i in 0..10 {
        let time = std::time::Instant::now();
        let b = black_box(a.sum_axes(-1));
        println!("sum time: {:?}", time.elapsed());
        if i == 0 {
            println!("fp: {}", rstsr_core::prelude_dev::fingerprint(&b));
        }
    }

    // before optimize: 565 msec
    // after optimize: 160 msec
    println!("=== sum axes -2 ===");
    for i in 0..10 {
        let time = std::time::Instant::now();
        let b = black_box(a.sum_axes(-2));
        println!("sum time: {:?}", time.elapsed());
        if i == 0 {
            println!("fp: {}", rstsr_core::prelude_dev::fingerprint(&b));
        }
    }

    // before optimize: 500 msec
    // after optimize: 185 msec
    println!("=== sum axes -3 ===");
    for i in 0..10 {
        let time = std::time::Instant::now();
        let b = black_box(a.sum_axes(-3));
        println!("sum time: {:?}", time.elapsed());
        if i == 0 {
            println!("fp: {}", rstsr_core::prelude_dev::fingerprint(&b));
        }
    }
}

#[test]
fn efficiency_vecdot() {
    let time = std::time::Instant::now();
    let device = DeviceFaer::default();
    let a = rt::arange((65536.0 * 2048.0, &device)).into_shape((2048, 65536));
    let b = rt::arange((65536.0 * 2048.0, &device)).into_shape((2048, 65536));
    println!("create time: {:?}", time.elapsed());

    // rstsr 150 msec
    // numpy 135 msec
    println!("=== by element-dot then sum axes 0 ===");
    for i in 0..10 {
        let time = std::time::Instant::now();
        let c = black_box({
            let d = &a * &b;
            d.sum_axes(0)
        });
        println!("time: {:?}", time.elapsed());
        if i == 0 {
            println!("fp: {}", rstsr_core::prelude_dev::fingerprint(&c));
        }
    }

    // rstsr 130 msec
    // numpy 105 msec
    for i in 0..10 {
        let time = std::time::Instant::now();
        let c = black_box(&a * &b);
        drop(c); // this is important that drop also costs lots of time
        println!("time: {:?}", time.elapsed());
    }

    // rstsr 20 msec
    // numpy 30 msec
    println!("=== sum only ===");
    for i in 0..10 {
        let time = std::time::Instant::now();
        let c = black_box(a.sum_axes(0));
        println!("time: {:?}", time.elapsed());
        if i == 0 {
            println!("fp: {}", rstsr_core::prelude_dev::fingerprint(&c));
        }
    }

    // rstsr 500 msec
    // numpy  50 msec
    println!("=== einsum (axes 0) ===");
    for i in 0..10 {
        let time = std::time::Instant::now();
        let c = black_box(rt::tblis::einsum("ij,ij->j", (a.view(), b.view()), true, None));
        println!("time: {:?}", time.elapsed());
        if i == 0 {
            println!("fp: {}", rstsr_core::prelude_dev::fingerprint(&c));
        }
    }

    // rstsr 50 msec
    // numpy 50 msec
    println!("=== einsum (axes 1) ===");
    for i in 0..10 {
        let time = std::time::Instant::now();
        let c = black_box(rt::tblis::einsum("ij,ij->i", (a.view(), b.view()), true, None));
        println!("time: {:?}", time.elapsed());
        if i == 0 {
            println!("fp: {}", rstsr_core::prelude_dev::fingerprint(&c));
        }
    }

    // rstsr  100 msec  (before optimize)
    // rstsr   48 msec  (after optimize)
    // numpy 1330 msec
    println!("=== vecdot (axes 0) ===");
    for i in 0..10 {
        let time = std::time::Instant::now();
        let c = black_box(rt::vecdot(&a, &b, 0));
        println!("time: {:?}", time.elapsed());
        if i == 0 {
            println!("fp: {}", rstsr_core::prelude_dev::fingerprint(&c));
        }
    }

    // rstsr 38 msec
    // numpy 40 msec
    println!("=== vecdot (axes 1) ===");
    for i in 0..10 {
        let time = std::time::Instant::now();
        let c = black_box(rt::vecdot(&a, &b, 1));
        println!("time: {:?}", time.elapsed());
        if i == 0 {
            println!("fp: {}", rstsr_core::prelude_dev::fingerprint(&c));
        }
    }
}

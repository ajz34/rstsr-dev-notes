#![allow(unused)]

use core::time;

use num::FromPrimitive;
use rayon::prelude::*; // or `From<usize>` – choose based on your trait needs

fn arange_parallel_gen<T>(len: usize) -> Vec<T>
where
    T: Clone + Send + Sync + FromPrimitive,
{
    (0..len).into_par_iter().map(|i| T::from_usize(i).expect("index out of range for T")).collect()
}

fn arange_parallel_f64(len: usize) -> Vec<f64> {
    (0..len).into_par_iter().map(|i| i as f64).collect()
}

fn arange_parallel_i64(len: usize) -> Vec<i64> {
    (0..len).into_par_iter().map(|i| i as i64).collect()
}

#[test]
fn test() {
    println!("Testing arange_parallel_gen::<i64>...");
    let time = std::time::Instant::now();
    for _ in 0..10 {
        let time = std::time::Instant::now();
        let a = arange_parallel_gen::<i64>(64 * 4096 * 4096);
        println!("Time taken: {:?}", time.elapsed());
    }
    println!("Total time taken: {:?}", time.elapsed());

    println!("Testing arange_parallel_i64...");
    let time = std::time::Instant::now();
    for _ in 0..10 {
        let time = std::time::Instant::now();
        let a = arange_parallel_i64(64 * 4096 * 4096);
        println!("Time taken: {:?}", time.elapsed());
    }
    println!("Total time taken: {:?}", time.elapsed());

    println!("Testing arange_parallel_gen::<f64>...");
    let time = std::time::Instant::now();
    for _ in 0..10 {
        let time = std::time::Instant::now();
        let a = arange_parallel_gen::<f64>(64 * 4096 * 4096);
        println!("Time taken: {:?}", time.elapsed());
    }
    println!("Total time taken: {:?}", time.elapsed());

    println!("Testing arange_parallel_f64...");
    let time = std::time::Instant::now();
    for _ in 0..10 {
        let time = std::time::Instant::now();
        let a = arange_parallel_f64(64 * 4096 * 4096);
        println!("Time taken: {:?}", time.elapsed());
    }
    println!("Total time taken: {:?}", time.elapsed());
}

//
// Copyright (C) 2026 Intel Corporation
//
// Under the MIT License or the Apache License v2.0.
// See LICENSE-MIT and LICENSE-APACHE for license information.
// SPDX-License-Identifier: MIT OR Apache-2.0
//

use sycl_rs::queue::Queue;

#[test]
fn zero_length_allocation_returns_an_empty_slice() {
    let mut queue = Queue::new();
    let array = queue.alloc_shared::<u32>(0).unwrap().wait().unwrap();
    assert!(array.is_empty());
}

#[test]
fn overflowing_allocation_size_panics() {
    let mut queue = Queue::new();
    let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        let _ = queue.alloc_shared::<u64>(usize::MAX);
    }));
    assert!(result.is_err(), "overflowing allocation size did not panic");
}

#[test]
#[should_panic(expected = "source and destination array lengths differ")]
fn copy_with_mismatched_lengths_panics() {
    let mut queue = Queue::new();
    let src = queue.alloc_shared::<u32>(4).unwrap().wait().unwrap();
    let mut dst = queue.alloc_shared::<u32>(8).unwrap().wait().unwrap();
    let _ = queue.copy(&src, &mut dst);
}

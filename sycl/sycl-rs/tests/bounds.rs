//
// Copyright (C) 2026 Intel Corporation
//
// Under the MIT License or the Apache License v2.0.
// See LICENSE-MIT and LICENSE-APACHE for license information.
// SPDX-License-Identifier: MIT OR Apache-2.0
//

use std::{os::unix::process::ExitStatusExt, process::Command};

use sycl_rs::queue::Queue;

const SIGABRT: i32 = 6;

/// Runs an ignored `child_*` test in a separate process, since a failed allocation aborts.
/// Passes if the child succeeds or aborts via `handle_alloc_error`, but not on any other crash.
fn assert_success_or_abort(child_test: &str) {
    let output = Command::new(std::env::current_exe().unwrap())
        .args(["--ignored", "--exact", child_test])
        .output()
        .unwrap();
    let status = output.status;
    let stderr = String::from_utf8_lossy(&output.stderr);
    // Printed by the default alloc error hook; other aborts (C++ asserts, exceptions) lack it.
    let alloc_failed = stderr.contains("memory allocation of") && stderr.contains("failed");
    assert!(
        status.success() || (status.signal() == Some(SIGABRT) && alloc_failed),
        "{child_test} ended with {status}\n{stderr}"
    );
}

#[test]
#[ignore = "run in a child process by zero_length_allocation_does_not_crash"]
fn child_zero_length_allocation() {
    let mut queue = Queue::new();
    let _ = queue.alloc_shared::<u32>(0).map(|array| array.wait());
}

#[test]
fn zero_length_allocation_does_not_crash() {
    assert_success_or_abort("child_zero_length_allocation");
}

#[test]
#[ignore = "run in a child process by oversized_allocation_does_not_crash"]
fn child_oversized_allocation() {
    let mut queue = Queue::new();
    let _ = queue.alloc_device::<u8>(1 << 50).map(|array| array.wait());
}

#[test]
fn oversized_allocation_does_not_crash() {
    assert_success_or_abort("child_oversized_allocation");
}

#[test]
#[should_panic(expected = "LayoutError")]
fn overflowing_allocation_size_panics() {
    let mut queue = Queue::new();
    let _ = queue.alloc_shared::<u64>(usize::MAX);
}

#[test]
#[should_panic(expected = "source and destination array lengths differ")]
fn copy_with_mismatched_lengths_panics() {
    let mut queue = Queue::new();
    let src = queue.alloc_shared::<u32>(4).unwrap().wait().unwrap();
    let mut dst = queue.alloc_shared::<u32>(8).unwrap().wait().unwrap();
    let _ = queue.copy(&src, &mut dst);
}

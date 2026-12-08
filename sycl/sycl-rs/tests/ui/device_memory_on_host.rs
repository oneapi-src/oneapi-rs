//
// Copyright (C) 2026 Intel Corporation
//
// Under the MIT License or the Apache License v2.0.
// See LICENSE-MIT and LICENSE-APACHE for license information.
// SPDX-License-Identifier: MIT OR Apache-2.0
//

use sycl_rs::prelude::*;

fn main() {
    let queue = Queue::new();
    let array = unsafe { queue.alloc_uninit_device::<u32>(4) };
    let _ = &*array;
}

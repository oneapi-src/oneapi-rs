//
// Copyright (C) 2026 Intel Corporation
//
// Under the MIT License or the Apache License v2.0.
// See LICENSE-MIT and LICENSE-APACHE for license information.
// SPDX-License-Identifier: MIT OR Apache-2.0
//

use sycl_rs::prelude::*;

fn launch(queue: &mut Queue, kernel: &Kernel) {
    let _ = unsafe { queue.launch::<0, 4>(NdRange::new([1; 4], [1; 4]), kernel, ()) };
}

fn main() {}

//
// Copyright (C) 2026 Intel Corporation
//
// Under the MIT License or the Apache License v2.0.
// See LICENSE-MIT and LICENSE-APACHE for license information.
// SPDX-License-Identifier: MIT OR Apache-2.0
//

use sycl_rs::prelude::*;

static FILL_SRC: &str = r#"
#include <sycl/sycl.hpp>
namespace syclext = sycl::ext::oneapi;
namespace syclexp = sycl::ext::oneapi::experimental;

extern "C"
SYCL_EXT_ONEAPI_FUNCTION_PROPERTY((syclexp::nd_range_kernel<1>))
void fill(float value, float *ptr) {
    size_t id = syclext::this_work_item::get_nd_item<1>().get_global_linear_id();
    ptr[id] = value;
}
"#;

#[test]
fn invalid_kernel_source_returns_error() {
    let queue = Queue::new();
    let result = queue
        .get_context()
        .create_kernel_bundle_from_source("this is not valid SYCL source")
        .and_then(|mut bundle| bundle.build());
    assert!(result.is_err());
}

#[test]
fn unknown_kernel_name_returns_error() -> sycl_rs::Result<()> {
    let queue = Queue::new();
    let mut bundle = queue
        .get_context()
        .create_kernel_bundle_from_source(FILL_SRC)?
        .build()?;
    assert!(bundle.get_kernel("does_not_exist").is_err());
    assert!(bundle.get_kernel("fill").is_ok());
    Ok(())
}

#[test]
fn context_without_devices_returns_error() {
    assert!(Context::new(&[]).is_err());
}

//
// Copyright (C) 2026 Intel Corporation
//
// Under the MIT License or the Apache License v2.0.
// See LICENSE-MIT and LICENSE-APACHE for license information.
// SPDX-License-Identifier: MIT OR Apache-2.0
//

#[test]
fn public_api_rejects_invalid_usage() {
    trybuild::TestCases::new().compile_fail("tests/ui/*.rs");
}

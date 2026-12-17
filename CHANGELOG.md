# Changelog

All notable changes to this project will be documented in this file.

## Semantic versioning policy

SYCL-rs follows Semantic Versioning. Before 1.0.0, the public API is
experimental: minor releases may contain breaking API changes, while patch
releases are intended for compatible fixes.

## 0.2.0 - 2026-12-17

### Added

- `Device::can_access_peer`, `Device::enable_peer_access`, and
  `Device::disable_peer_access` for peer access between devices.
- `Queue::get_device` and a `From<(&Context, &Device)>` implementation for
  `Queue`.
- `Device::has`, the `ExtOneapiIsIntegratedGpu` aspect, and the `PciBdfAddress`
  device info query.
- `RawKernelArg`, which marks USM pointer kernel arguments apart from plain
  bytes, so kernels also launch on backends that take pointers through a
  separate entry point, such as the OpenCL CPU device.

### Changed

- `KernelArgument::as_raw_arg` and `KernelArgumentList::as_raw_arg_list` return
  `RawKernelArg` instead of a byte slice.
- `Context::new` returns a `Result` and returns an error for an empty device
  list.
- The minimum supported Rust version is 1.100.
- The tested oneAPI Toolkit version is 2026.2.1.

### Fixed

- Zero-sized allocations, copies, and memsets no longer reach the SYCL runtime.
  A zero-sized `UsmBox` is passed to a kernel as a null pointer.
- `EventFuture` no longer leaks its callback when the callback could not be
  enqueued.
- The build fails when `ONEAPI_CXX` points to a nonexistent path instead of
  falling back to another compiler.

## 0.1.0 - 2026-08-12

This is the first release of SYCL-rs, a set of (mostly) safe Rust bindings
for SYCL - an open, royalty-free, cross-platform abstraction layer that
enables code for heterogeneous and offload processors to be written using
modern ISO C++, and provides APIs and abstractions to find devices (CPUs,
GPUs, FPGAs …) on which code can be executed, and to manage data resources
and code execution on those devices.

Documentation of SYCL-rs including API description, architecture, and examples
can be found at: <https://docs.rs/sycl-rs/>

### Added

- Initial Rust API for discovering SYCL platforms and devices.
- Queues, events, contexts, USM allocations, and host/device memory operations.
- Runtime kernel bundle compilation and one-, two-, and three-dimensional
  kernel launch support.
- Derive support for typed kernel argument lists.

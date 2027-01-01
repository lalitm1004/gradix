//! Backend abstraction: the device-level traits the tensor layer dispatches to.
//!
//! See [`traits`] for the trait hierarchy and the precondition contract that
//! every backend method assumes.

pub mod traits;

pub mod cpu;

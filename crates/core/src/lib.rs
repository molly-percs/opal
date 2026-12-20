//! Opal core: the frozen contracts every other crate speaks, plus the hard safety gates.
//! Changing a public type here is a contract change for the whole workspace.

pub mod protocol;
pub mod safety;
pub mod state;

pub use protocol::*;
pub use state::*;

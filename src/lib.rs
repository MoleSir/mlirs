pub mod dialects;
pub mod ir;
pub mod pass;
pub mod rewrite;

mod error;
mod own;
pub use error::*;
pub use mlirs_macro::func_op;
pub use own::*;

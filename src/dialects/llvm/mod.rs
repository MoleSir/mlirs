mod attribute;
mod error;
mod operation;
mod types;
pub use attribute::*;
pub use error::*;
pub use operation::*;
pub use types::*;

use crate::{
    Ref,
    ir::{Context, Dialect, DialectDefine},
};

pub struct LlvmDialect;

impl LlvmDialect {
    pub fn dialect(context: &mut Context) -> Ref<Dialect> {
        context.register_dialect(Self)
    }
}

impl DialectDefine for LlvmDialect {
    fn namespace(&self) -> &'static str {
        "llvm"
    }

    fn initialize_types(&self, _dialect: Ref<Dialect>, _context: &mut Context) {}
}

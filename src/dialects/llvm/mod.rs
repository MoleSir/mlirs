use crate::{Ref, ir::{Context, Dialect, DialectDefine}};

pub mod types;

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
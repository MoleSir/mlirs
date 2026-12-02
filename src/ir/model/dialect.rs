use crate::{
    Ref,
    ir::{Context, Type},
};
use std::{any::Any, sync::Arc};

pub struct Dialect {
    pub types: Vec<Ref<Type>>,
    pub define: Arc<dyn DialectDefine>,
}

pub trait DialectDefine: Any + Send + Sync {
    fn namespace(&self) -> &'static str;
    fn initialize_types(&self, dialect: Ref<Dialect>, context: &mut Context);
    fn initialize_op_defines(&self, dialect: Ref<Dialect>, context: &mut Context);
}

impl Dialect {
    pub fn new(define: Arc<dyn DialectDefine>) -> Self {
        Self { types: Vec::new(), define }
    }

    pub fn namespace(&self) -> &'static str {
        self.define.namespace()
    }

    pub fn add_type(&mut self, ty: Ref<Type>) {
        self.types.push(ty);
    }

    pub fn define_ref<D: DialectDefine>(&self) -> Option<&D> {
        (&*self.define as &dyn Any).downcast_ref()
    }
}

#[cfg(test)]
mod tests {
    use crate::ir::{BuiltinDialect, Context};

    #[test]
    fn dialect_registration_is_idempotent() {
        let mut ctx = Context::new();
        let builtin = ctx.dialect("builtin").unwrap();
        let again = ctx.register_dialect(BuiltinDialect);
        assert!(builtin == again);
    }
}

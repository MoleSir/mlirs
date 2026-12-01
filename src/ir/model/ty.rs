use crate::{
    Own, Ref,
    ir::{Context, Dialect},
};
use std::any::Any;

pub struct Type {
    dialect: Ref<Dialect>,
    data: Box<dyn TypeData>,
}

/// Structural equality used by the interning table in `Context::register_type`.
///
/// Implementations must:
/// - return `false` for a different concrete Rust type;
/// - compare every field that participates in type identity;
/// - be symmetric and reflexive.
pub trait TypeData: Any + Send + Sync {
    fn display(&self) -> String;
    fn eq(&self, other: &dyn TypeData) -> bool;
}

impl Type {
    pub(crate) fn new<T: TypeData>(dialect: Ref<Dialect>, data: T) -> Self {
        Self { dialect, data: Box::new(data) }
    }

    pub fn dialect(&self) -> Ref<Dialect> {
        self.dialect.clone()
    }

    pub fn display(&self) -> String {
        self.data.display()
    }

    pub fn name(&self) -> String {
        format!("{}.{}", self.dialect.read().namespace(), self.display())
    }

    pub fn data_ref<T: TypeData>(&self) -> Option<&T> {
        (&*self.data as &dyn Any).downcast_ref()
    }
}

impl Context {
    pub fn register_type<T: TypeData>(&mut self, dialect: Ref<Dialect>, data: T) -> Ref<Type> {
        let types = self.types.entry(dialect.clone()).or_default();
        for ty in types.iter() {
            let ty_guard = ty.read();
            if data.eq(ty_guard.data.as_ref()) {
                return ty.downgrade();
            }
        }

        let ty = Own::new(Type::new(dialect.clone(), data));
        let ret = ty.downgrade();
        dialect.write().add_type(ret.clone());
        types.push(ty);

        ret
    }
}

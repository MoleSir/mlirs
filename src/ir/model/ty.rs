use crate::{Ref, ir::Dialect};
use std::any::Any;

pub struct Type {
    dialect: Ref<Dialect>,
    data: Box<dyn TypeData>,
}

/// Structural equality used by the interning table in `Context::intern_type`.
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

    pub fn eq(&self, other: &Type) -> bool {
        self.data.eq(other.data.as_ref())
    }
}

#[cfg(test)]
mod tests {
    use crate::ir::{Context, F32Type, IntegerType, Signedness};

    #[test]
    fn same_type_params_are_interned() {
        let mut ctx = Context::new();
        let builtin = ctx.dialect("builtin").unwrap();

        let i32a = ctx.intern_type(builtin.clone(), IntegerType::I32);
        let i32b = ctx.intern_type(builtin.clone(), IntegerType::I32);
        let i64 = ctx.intern_type(builtin.clone(), IntegerType::I64);
        let f32 = ctx.intern_type(builtin, F32Type::new());

        assert!(i32a == i32b);
        assert!(i32a != i64);
        assert!(f32 != i32a);
        assert_eq!(i32a.read().name(), "builtin.i32");
    }

    #[test]
    fn integer_signedness_is_part_of_identity() {
        let mut ctx = Context::new();
        let builtin = ctx.dialect("builtin").unwrap();

        let i32 = ctx.intern_type(builtin.clone(), IntegerType::I32);
        let si32 = ctx.intern_type(builtin.clone(), IntegerType::SI32);
        let ui32 = ctx.intern_type(builtin, IntegerType::UI32);

        assert!(i32 != si32);
        assert!(i32 != ui32);
        assert!(si32 != ui32);
        assert_eq!(i32.read().name(), "builtin.i32");
        assert_eq!(si32.read().name(), "builtin.si32");
        assert_eq!(ui32.read().name(), "builtin.ui32");
    }

    #[test]
    fn typed_payload_can_be_recovered() {
        let mut ctx = Context::new();
        let builtin = ctx.dialect("builtin").unwrap();
        let i13 = ctx.intern_type(builtin.clone(), IntegerType::new_signed(13));

        let ty = i13.read();
        assert!(ty.dialect() == builtin);
        let data = ty.data_ref::<IntegerType>().expect("payload type");
        assert_eq!(data.bits, 13);
        assert_eq!(data.signedness, Signedness::Signed);
    }
}

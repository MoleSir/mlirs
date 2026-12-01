use crate::{
    Own, Ref,
    ir::{Attribute, Block, Context, Dialect, Location, Region, Value},
};
use std::{any::Any, collections::BTreeMap, sync::Arc};

#[derive(Default)]
pub struct Operation {
    pub name: String,
    pub operands: Vec<Ref<Value>>,
    pub results: Vec<Ref<Value>>,
    pub regions: Vec<Ref<Region>>,
    pub successors: Vec<Ref<Block>>,
    pub attributes: BTreeMap<String, Ref<Attribute>>,
    pub location: Option<Ref<Location>>,
    pub parent: Option<Ref<Block>>,
}

impl Operation {
    pub fn new(name: impl Into<String>, parent: Option<Ref<Block>>) -> Self {
        Self { name: name.into(), parent, ..Default::default() }
    }
}

pub struct OpDefine {
    pub dialect: Ref<Dialect>,
    pub op: Arc<dyn Op>,
}

impl OpDefine {
    pub(crate) fn new<O: Op>(dialect: Ref<Dialect>, op: O) -> Self {
        Self { dialect, op: Arc::new(op) }
    }

    pub fn dialect(&self) -> Ref<Dialect> {
        self.dialect.clone()
    }

    pub fn name(&self) -> &'static str {
        self.op.name()
    }

    pub fn data_ref<T: Op>(&self) -> Option<&T> {
        (&*self.op as &dyn Any).downcast_ref()
    }
}

pub trait Op: Any + Send + Sync {
    fn name(&self) -> &'static str;
}

pub trait OpView: Sized {
    fn from_operation(operation: Ref<Operation>) -> Self;
    fn operation(&self) -> Ref<Operation>;
}

impl Context {
    pub fn register_operation(&mut self, name: impl Into<String>, parent: Option<Ref<Block>>) -> Ref<Operation> {
        let op = Own::new(Operation::new(name, parent));
        let ret = op.downgrade();
        self.operations.push(op);
        ret
    }

    pub fn register_opdefines<O: Op>(&mut self, dialect: Ref<Dialect>, op: O) -> Ref<OpDefine> {
        let opdefines = self.opdefines.entry(dialect.clone()).or_default();

        let def = Own::new(OpDefine::new(dialect.clone(), op));
        let ret = def.downgrade();
        opdefines.push(def);

        ret
    }

    pub fn opview<O: OpView>(&self, operation: Ref<Operation>) -> O {
        O::from_operation(operation)
    }
}

#[macro_export]
macro_rules! define_opview {
    ($op:tt) => {
        pub struct $op {
            pub operation: crate::Ref<crate::ir::Operation>,
        }

        impl crate::ir::OpView for $op {
            fn from_operation(operation: crate::Ref<crate::ir::Operation>) -> Self {
                Self { operation }
            }
            fn operation(&self) -> crate::Ref<crate::ir::Operation> {
                self.operation.clone()
            }
        }
    };
}

#[cfg(test)]
mod tests {
    use crate::ir::{BuiltinDialect, Context, F32Type, IntegerType, Signedness};

    #[test]
    fn context_new_registers_builtin() {
        let ctx = Context::new();
        assert!(ctx.dialect("builtin").is_some());
        assert!(ctx.dialect("missing").is_none());
    }

    #[test]
    fn same_type_params_are_interned() {
        let mut ctx = Context::new();
        let builtin = ctx.dialect("builtin").unwrap();

        let i32a = ctx.register_type(builtin.clone(), IntegerType::I32);
        let i32b = ctx.register_type(builtin.clone(), IntegerType::I32);
        let i64 = ctx.register_type(builtin.clone(), IntegerType::I64);
        let f32 = ctx.register_type(builtin, F32Type::new());

        assert!(i32a == i32b);
        assert!(i32a != i64);
        assert!(f32 != i32a);
        assert_eq!(i32a.read().name(), "builtin.i32");
    }

    #[test]
    fn integer_signedness_is_part_of_identity() {
        let mut ctx = Context::new();
        let builtin = ctx.dialect("builtin").unwrap();

        let i32 = ctx.register_type(builtin.clone(), IntegerType::I32);
        let si32 = ctx.register_type(builtin.clone(), IntegerType::SI32);
        let ui32 = ctx.register_type(builtin, IntegerType::UI32);

        assert!(i32 != si32);
        assert!(i32 != ui32);
        assert!(si32 != ui32);
        assert_eq!(i32.read().name(), "builtin.i32");
        assert_eq!(si32.read().name(), "builtin.si32");
        assert_eq!(ui32.read().name(), "builtin.ui32");
    }

    #[test]
    fn dialect_registration_is_idempotent() {
        let mut ctx = Context::new();
        let builtin = ctx.dialect("builtin").unwrap();
        let again = ctx.register_dialect(BuiltinDialect);
        assert!(builtin == again);
    }

    #[test]
    fn typed_payload_can_be_recovered() {
        let mut ctx = Context::new();
        let builtin = ctx.dialect("builtin").unwrap();
        let i13 = ctx.register_type(builtin.clone(), IntegerType::new_signed(13));

        let ty = i13.read();
        assert!(ty.dialect() == builtin);
        let data = ty.data_ref::<IntegerType>().expect("payload type");
        assert_eq!(data.bits, 13);
        assert_eq!(data.signedness, Signedness::Signed);
    }
}

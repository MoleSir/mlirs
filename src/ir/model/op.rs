use crate::{
    Ref,
    ir::{Attribute, Block, Dialect, Location, Region, Value},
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
    use super::*;
    use crate::Own;

    define_opview!(TestOp);

    #[test]
    fn opview_macro_wraps_operation() {
        let op = Own::new(Operation::new("test.op", None));
        let operation = op.downgrade();
        let view = TestOp { operation: operation.clone() };

        assert!(view.operation() == operation);
        assert!(TestOp::from_operation(operation.clone()).operation() == operation);
    }
}

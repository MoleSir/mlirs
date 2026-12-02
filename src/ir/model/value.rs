use crate::{
    Ref,
    ir::{Block, Operation, Type},
};

pub struct Value {
    pub owner: ValueOwner,
    pub result_number: u32,
    pub ty: Ref<Type>,
}

pub enum ValueOwner {
    OperationResult(Ref<Operation>),
    BlockArgument(Ref<Block>),
}

impl Value {
    pub fn result(op: Ref<Operation>, ty: Ref<Type>, result_number: u32) -> Self {
        Self { owner: ValueOwner::OperationResult(op), result_number, ty }
    }

    pub fn argument(block: Ref<Block>, ty: Ref<Type>, result_number: u32) -> Self {
        Self { owner: ValueOwner::BlockArgument(block), result_number, ty }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ir::{Context, F32Type};

    #[test]
    fn result_value_records_owner_and_number() {
        let mut ctx = Context::new();
        let f32_ty = F32Type::create(&mut ctx);
        let op = ctx.operation_builder("test.op").build();

        let value = Value::result(op.clone(), f32_ty.clone(), 2);

        assert_eq!(value.result_number, 2);
        assert!(value.ty == f32_ty);
        match value.owner {
            ValueOwner::OperationResult(owner) => assert!(owner == op),
            ValueOwner::BlockArgument(_) => panic!("expected operation result"),
        }
    }
}

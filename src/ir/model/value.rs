use crate::{
    Own, Ref,
    ir::{Block, Context, Operation, Type},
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

impl Context {
    pub fn register_result_value(&mut self, op: Ref<Operation>, ty: Ref<Type>, result_number: u32) -> Ref<Value> {
        let val = Own::new(Value::result(op, ty, result_number));
        let ret = val.downgrade();
        self.values.push(val);
        ret
    }

    pub fn register_arg_value(&mut self, block: Ref<Block>, ty: Ref<Type>, result_number: u32) -> Ref<Value> {
        let val = Own::new(Value::argument(block, ty, result_number));
        let ret = val.downgrade();
        self.values.push(val);
        ret
    }
}

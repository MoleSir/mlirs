use std::collections::BTreeMap;
use std::ops::{Deref, DerefMut};
use crate::{Ref, ir::{Attribute, Block, Context, Location, Operation, Type, Value}};

#[allow(unused)]
pub struct InsertionPoint<'a> {
    pub(crate) context: &'a mut Context,
    pub(crate) point: Ref<Block>,
    pub(crate) previous: Option<Ref<Block>>,
}

impl<'a> InsertionPoint<'a> {
    pub fn new(context: &'a mut Context, point: Ref<Block>) -> Self {
        let previous = context.insertion_point.replace(point.clone());
        Self { context, point, previous }
    }
}

impl Drop for InsertionPoint<'_> {
    fn drop(&mut self) {
        self.context.insertion_point = self.previous.take();
    }
}

impl Deref for InsertionPoint<'_> {
    type Target = Context;
    fn deref(&self) -> &Self::Target {
        self.context
    }
}

impl DerefMut for InsertionPoint<'_> {
    fn deref_mut(&mut self) -> &mut Self::Target {
        self.context
    }
}

#[macro_export]
macro_rules! inerstion_point {
    ($context:ident, $block:expr) => {
        let mut $context = $crate::ir::InsertionPoint::new(&mut $context, $block);
    };
}

pub struct OperationBuilder<'a> {
    context: &'a mut Context,
    name: String,
    block: Ref<Block>,
    location: Ref<Location>,
    operands: Vec<Ref<Value>>,
    result_types: Vec<Ref<Type>>,
    attributes: BTreeMap<String, Ref<Attribute>>,
}

impl<'a> OperationBuilder<'a> {
    pub fn operand(mut self, operand: Ref<Value>) -> Self {
        self.operands.push(operand);
        self
    }

    pub fn operands(mut self, operands: impl IntoIterator<Item = Ref<Value>>) -> Self {
        self.operands.extend(operands);
        self
    }

    pub fn result_type(mut self, ty: Ref<Type>) -> Self {
        self.result_types.push(ty);
        self
    }

    pub fn result_types(mut self, types: impl IntoIterator<Item = Ref<Type>>) -> Self {
        self.result_types.extend(types);
        self
    }

    pub fn attribute(mut self, name: impl Into<String>, value: Ref<Attribute>) -> Self {
        self.attributes.insert(name.into(), value);
        self
    }

    pub fn build(self) -> Ref<Operation> {
        let Self {
            context,
            name,
            block,
            location,
            operands,
            result_types,
            attributes,
        } = self;

        let operation = context.register_operation(name, None);
        {
            let mut op = operation.write();
            op.operands = operands;
            op.attributes = attributes;
            op.location = Some(location);
        }

        for (index, ty) in result_types.into_iter().enumerate() {
            let value = context.register_result_value(operation.clone(), ty, index as u32);
            operation.write().results.push(value);
        }

        context.insert_op_to_block(operation.clone(), block);

        operation
    }
}

impl Context {
    pub fn build_operation<'a>(
        &'a mut self,
        name: impl Into<String>,
        block: Ref<Block>,
        location: Ref<Location>,
    ) -> OperationBuilder<'a> {
        OperationBuilder {
            context: self,
            name: name.into(),
            block,
            location,
            operands: Vec::new(),
            result_types: Vec::new(),
            attributes: BTreeMap::new(),
        }
    }
}
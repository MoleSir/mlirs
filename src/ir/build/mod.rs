use crate::{
    IntoRef, MlirError, MlirResult, Ref,
    ir::{Attribute, Block, Context, Location, Operation, Region, RegionKind, Type, Value},
};
use std::{
    collections::BTreeMap,
    ops::{Deref, DerefMut},
};

impl Context {
    pub fn operation_builder<'a>(&'a mut self, name: impl Into<String>) -> OperationBuilder<'a> {
        let operation = self.alloc_operation(name);
        OperationBuilder {
            context: self,
            operation,
            parent: None,
            location: None,
            operands: Vec::new(),
            result_types: Vec::new(),
            successors: Vec::new(),
            attributes: BTreeMap::new(),
        }
    }

    pub fn operation_builder_with<'a>(
        &'a mut self,
        name: impl Into<String>,
        options: OperationBuilderOptions,
    ) -> OperationBuilder<'a> {
        self.operation_builder(name).insert_into(options.block).location(options.location)
    }
}

#[allow(unused)]
pub struct InsertionPoint<'a> {
    pub(crate) context: &'a mut Context,
    pub(crate) point: Ref<Block>,
    pub(crate) previous: Option<Ref<Block>>,
    pub(crate) previous_anchor: Option<Ref<Operation>>,
}

impl<'a> InsertionPoint<'a> {
    pub fn new(context: &'a mut Context, point: Ref<Block>) -> Self {
        let previous = context.insertion_point.replace(point.clone());
        let previous_anchor = context.insertion_anchor.take();
        Self { context, point, previous, previous_anchor }
    }
}

impl Drop for InsertionPoint<'_> {
    fn drop(&mut self) {
        self.context.insertion_point = self.previous.take();
        self.context.insertion_anchor = self.previous_anchor.take();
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
macro_rules! insertion_point {
    ($context:ident, $block:expr) => {
        let mut $context = $crate::ir::InsertionPoint::new(&mut $context, $block);
    };
}

pub struct OperationBuilder<'a> {
    context: &'a mut Context,
    operation: Ref<Operation>,
    parent: Option<Ref<Block>>,
    location: Option<Ref<Location>>,
    operands: Vec<Ref<Value>>,
    result_types: Vec<Ref<Type>>,
    successors: Vec<Ref<Block>>,
    attributes: BTreeMap<String, Ref<Attribute>>,
}

impl<'a> OperationBuilder<'a> {
    pub fn insert_into(mut self, block: impl IntoRef<Block>) -> Self {
        self.parent = Some(block.into_ref());
        self
    }

    pub fn location(mut self, location: impl IntoRef<Location>) -> Self {
        self.location = Some(location.into_ref());
        self
    }

    pub fn operand(mut self, operand: impl IntoRef<Value>) -> Self {
        self.operands.push(operand.into_ref());
        self
    }

    pub fn operands<I>(mut self, operands: I) -> Self
    where
        I: IntoIterator,
        I::Item: IntoRef<Value>,
    {
        self.operands.extend(operands.into_iter().map(|operand| operand.into_ref()));
        self
    }

    pub fn result_type(mut self, ty: impl IntoRef<Type>) -> Self {
        self.result_types.push(ty.into_ref());
        self
    }

    pub fn result_types<I>(mut self, types: I) -> Self
    where
        I: IntoIterator,
        I::Item: IntoRef<Type>,
    {
        self.result_types.extend(types.into_iter().map(|ty| ty.into_ref()));
        self
    }

    pub fn attribute(mut self, name: impl Into<String>, value: impl IntoRef<Attribute>) -> Self {
        self.attributes.insert(name.into(), value.into_ref());
        self
    }

    pub fn successor(mut self, block: impl IntoRef<Block>) -> Self {
        self.successors.push(block.into_ref());
        self
    }

    pub fn successors<I>(mut self, blocks: I) -> Self
    where
        I: IntoIterator,
        I::Item: IntoRef<Block>,
    {
        self.successors.extend(blocks.into_iter().map(|block| block.into_ref()));
        self
    }

    pub fn operation(&self) -> Ref<Operation> {
        self.operation.clone()
    }

    pub fn add_region(&mut self, kind: RegionKind) -> Ref<Region> {
        let region = self.context.alloc_region(self.operation.clone(), kind);
        self.operation.write().regions.push(region.clone());
        region
    }

    pub fn add_block(&mut self, region: Ref<Region>) -> Ref<Block> {
        let block = self.context.alloc_block(region.clone());
        region.write().blocks.push(block.clone());
        block
    }

    pub fn add_block_argument(&mut self, block: Ref<Block>, ty: Ref<Type>) -> Ref<Value> {
        let index = block.read().arguments.len() as u32;
        let value = self.context.alloc_arg_value(block.clone(), ty, index);
        block.write().arguments.push(value.clone());
        value
    }

    pub fn build(self) -> Ref<Operation> {
        let Self { context, operation, parent, location, operands, result_types, successors, attributes } = self;

        for operand in operands.iter() {
            operand.write().add_used_operation(operation.clone())
        }

        let location = match location {
            Some(location) => location,
            None => context.unknown_loc(),
        };

        {
            let mut op = operation.write();
            op.operands = operands;
            op.successors = successors;
            op.attributes = attributes;
            op.location = Some(location);
        }

        for (index, ty) in result_types.into_iter().enumerate() {
            let value = context.alloc_result_value(operation.clone(), ty, index as u32);
            operation.write().results.push(value);
        }

        if let Some(parent) = parent {
            context.link_operation(operation.clone(), parent);
        }

        operation
    }
}

pub struct OperationBuilderOptions {
    pub block: Ref<Block>,
    pub location: Ref<Location>,
}

pub trait IntoOperationBuilderOptions {
    fn into(self, context: &mut Context) -> MlirResult<OperationBuilderOptions>;
}

impl IntoOperationBuilderOptions for () {
    fn into(self, context: &mut Context) -> MlirResult<OperationBuilderOptions> {
        let block = context.insertion_point().ok_or_else(|| MlirError::NoInsertionPoint)?;
        Ok(OperationBuilderOptions { block, location: context.unknown_loc() })
    }
}

impl IntoOperationBuilderOptions for Ref<Block> {
    fn into(self, context: &mut Context) -> MlirResult<OperationBuilderOptions> {
        Ok(OperationBuilderOptions { block: self, location: context.unknown_loc() })
    }
}

impl IntoOperationBuilderOptions for Ref<Location> {
    fn into(self, context: &mut Context) -> MlirResult<OperationBuilderOptions> {
        let block = context.insertion_point().ok_or_else(|| MlirError::NoInsertionPoint)?;
        Ok(OperationBuilderOptions { block, location: self })
    }
}

impl IntoOperationBuilderOptions for (Ref<Block>, Ref<Location>) {
    fn into(self, _context: &mut Context) -> MlirResult<OperationBuilderOptions> {
        Ok(OperationBuilderOptions { block: self.0, location: self.1 })
    }
}

impl IntoOperationBuilderOptions for (Ref<Location>, Ref<Block>) {
    fn into(self, _context: &mut Context) -> MlirResult<OperationBuilderOptions> {
        Ok(OperationBuilderOptions { block: self.1, location: self.0 })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::MlirError;

    #[test]
    fn context_new_registers_builtin() {
        let ctx = Context::new();
        assert!(ctx.dialect("builtin").is_some());
        assert!(ctx.dialect("missing").is_none());
    }

    #[test]
    fn gets_regions_and_blocks_and_reports_missing() {
        let mut context = Context::new();
        let module = crate::ir::Module::create(&mut context);

        let region = module.operation.read().get_region(0).expect("region");
        assert!(region.read().get_block(0).expect("block") == module.body);

        match module.operation.read().get_region(1) {
            Err(MlirError::RegionNotFound(index)) => assert_eq!(index, 1),
            _ => panic!("expected RegionNotFound"),
        }

        match region.read().get_block(1) {
            Err(MlirError::BlockNotFound(index)) => assert_eq!(index, 1),
            _ => panic!("expected BlockNotFound"),
        }
    }
}

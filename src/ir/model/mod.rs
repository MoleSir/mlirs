mod attr;
mod dialect;
mod location;
mod op;
mod ty;
mod value;

use crate::{MlirError, MlirResult};
use crate::{Own, Ref, ir::BuiltinDialect};
use std::collections::{BTreeMap, HashMap};
use std::ops::{Deref, DerefMut};
use std::sync::Arc;

pub use attr::*;
pub use dialect::*;
pub use location::*;
pub use op::*;
pub use ty::*;
pub use value::*;

pub struct Context {
    pub dialects: HashMap<String, Own<Dialect>>,
    pub types: HashMap<Ref<Dialect>, Vec<Own<Type>>>,

    pub attributes: Vec<Own<Attribute>>,
    pub locations: Vec<Own<Location>>,
    pub operations: Vec<Own<Operation>>,
    pub regions: Vec<Own<Region>>,
    pub blocks: Vec<Own<Block>>,
    pub values: Vec<Own<Value>>,

    pub insertion_point: Option<Ref<Block>>,
}

pub struct Region {
    pub blocks: Vec<Ref<Block>>,
    pub owner: Ref<Operation>,
    pub kind: RegionKind,
}

pub struct Block {
    pub arguments: Vec<Ref<Value>>,
    pub operations: Vec<Ref<Operation>>,
    pub parent: Ref<Region>,
}

pub enum RegionKind {
    SSAConfig,
    Graph,
}

impl Region {
    pub fn new(owner: Ref<Operation>, kind: RegionKind) -> Self {
        Self { blocks: vec![], owner, kind }
    }

    pub fn get_block(&self, index: usize) -> MlirResult<Ref<Block>> {
        self.blocks.get(index).cloned().ok_or(MlirError::BlockNotFound(index))
    }
}

impl Block {
    pub fn new(parent: Ref<Region>) -> Self {
        Self { arguments: vec![], operations: vec![], parent }
    }
}

impl Default for Context {
    fn default() -> Self {
        Self::new()
    }
}

impl Context {
    pub fn new() -> Self {
        let mut context = Self {
            dialects: HashMap::new(),
            types: HashMap::new(),
            attributes: Vec::new(),
            locations: Vec::new(),
            operations: Vec::new(),
            regions: Vec::new(),
            blocks: Vec::new(),
            values: Vec::new(),
            insertion_point: None,
        };
        context.register_dialect(BuiltinDialect);
        context
    }

    pub fn builtin(&self) -> Ref<Dialect> {
        self.dialect("builtin").expect("builtin dialect is always registered")
    }

    pub fn set_insertion_point(&mut self, block: Ref<Block>) {
        self.insertion_point = Some(block);
    }

    pub fn insertion_point(&self) -> Option<Ref<Block>> {
        self.insertion_point.clone()
    }

    pub fn clear_insertion_point(&mut self) {
        self.insertion_point = None;
    }

    pub fn intern_type<T: TypeData>(&mut self, dialect: Ref<Dialect>, data: T) -> Ref<Type> {
        let types = self.types.entry(dialect.clone()).or_default();
        for ty in types.iter() {
            let ty_guard = ty.read();
            if let Some(existing) = ty_guard.data_ref::<T>() {
                if data.eq(existing) {
                    return ty.downgrade();
                }
            }
        }

        let ty = Own::new(Type::new(dialect.clone(), data));
        let ret = ty.downgrade();
        dialect.write().add_type(ret.clone());
        types.push(ty);

        ret
    }

    pub fn intern_attr<T: AttrData>(&mut self, dialect: Ref<Dialect>, data: T) -> Ref<Attribute> {
        for attr in &self.attributes {
            let attr_guard = attr.read();
            if attr_guard.dialect() == dialect {
                if let Some(existing) = attr_guard.data_ref::<T>() {
                    if data.eq(existing) {
                        return attr.downgrade();
                    }
                }
            }
        }

        let attr = Own::new(Attribute::new(dialect, data));
        let ret = attr.downgrade();
        self.attributes.push(attr);
        ret
    }

    pub fn intern_location<T: LocationData>(&mut self, data: T) -> Ref<Location> {
        for loc in &self.locations {
            let loc_guard = loc.read();
            if let Some(existing) = loc_guard.data_ref::<T>() {
                if data.eq(existing) {
                    return loc.downgrade();
                }
            }
        }

        let loc = Own::new(Location::new(data));
        let ret = loc.downgrade();
        self.locations.push(loc);
        ret
    }

    pub fn register_dialect<D: DialectDefine>(&mut self, define: D) -> Ref<Dialect> {
        let namespace = define.namespace();
        if let Some(existing) = self.dialects.get(namespace) {
            return existing.downgrade();
        }

        let define: Arc<dyn DialectDefine> = Arc::new(define);
        let dialect = Own::new(Dialect::new(Arc::clone(&define)));
        let ret = dialect.downgrade();
        self.dialects.insert(namespace.to_string(), dialect);

        define.initialize_types(ret.clone(), self);
        ret
    }

    pub fn dialect(&self, name: &str) -> Option<Ref<Dialect>> {
        self.dialects.get(name).map(|d| d.downgrade())
    }

    pub(crate) fn alloc_operation(&mut self, name: impl Into<String>) -> Ref<Operation> {
        let op = Own::new(Operation::new(name, None));
        let ret = op.downgrade();
        self.operations.push(op);
        ret
    }

    pub(crate) fn alloc_region(&mut self, owner: Ref<Operation>, kind: RegionKind) -> Ref<Region> {
        let region = Own::new(Region::new(owner, kind));
        let ret = region.downgrade();
        self.regions.push(region);
        ret
    }

    pub(crate) fn alloc_block(&mut self, parent: Ref<Region>) -> Ref<Block> {
        let block = Own::new(Block::new(parent));
        let ret = block.downgrade();
        self.blocks.push(block);
        ret
    }

    pub(crate) fn link_operation(&self, operation: Ref<Operation>, block: Ref<Block>) {
        block.write().operations.push(operation.clone());
        operation.write().parent = Some(block);
    }

    pub(crate) fn alloc_result_value(&mut self, op: Ref<Operation>, ty: Ref<Type>, result_number: u32) -> Ref<Value> {
        let value = Own::new(Value::result(op, ty, result_number));
        let ret = value.downgrade();
        self.values.push(value);
        ret
    }

    pub(crate) fn alloc_arg_value(&mut self, block: Ref<Block>, ty: Ref<Type>, argument_number: u32) -> Ref<Value> {
        let value = Own::new(Value::argument(block, ty, argument_number));
        let ret = value.downgrade();
        self.values.push(value);
        ret
    }

    pub fn operation_builder<'a>(&'a mut self, name: impl Into<String>) -> OperationBuilder<'a> {
        let operation = self.alloc_operation(name);
        OperationBuilder {
            context: self,
            operation,
            parent: None,
            location: None,
            operands: Vec::new(),
            result_types: Vec::new(),
            attributes: BTreeMap::new(),
        }
    }
}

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
    attributes: BTreeMap<String, Ref<Attribute>>,
}

impl<'a> OperationBuilder<'a> {
    pub fn insert_into(mut self, block: Ref<Block>) -> Self {
        self.parent = Some(block);
        self
    }

    pub fn location(mut self, location: Ref<Location>) -> Self {
        self.location = Some(location);
        self
    }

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
        let Self { context, operation, parent, location, operands, result_types, attributes } = self;

        let location = match location {
            Some(location) => location,
            None => context.unknown_loc(),
        };

        {
            let mut op = operation.write();
            op.operands = operands;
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

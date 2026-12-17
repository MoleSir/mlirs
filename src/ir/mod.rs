mod affine;
mod attribute;
mod build;
mod dialect;
#[allow(dead_code)]
pub(crate) mod io;
#[allow(dead_code)]
pub(crate) mod lower;
mod operation;
mod typee;

use crate::{MlirError, MlirResult, Own, Ref};
use std::any::Any;
use std::collections::HashMap;
use std::sync::Arc;

pub use affine::*;
pub use attribute::*;
pub use build::*;
pub use dialect::*;
pub use operation::*;
pub use typee::*;

// ====================================================================================== //
//               Context
// ====================================================================================== //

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
    pub insertion_anchor: Option<Ref<Operation>>,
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
            insertion_anchor: None,
        };
        context.register_dialect(BuiltinDialect);
        context
    }

    pub fn builtin(&self) -> Ref<Dialect> {
        self.dialect("builtin").expect("builtin dialect is always registered")
    }

    pub fn set_insertion_point(&mut self, block: Ref<Block>) {
        self.insertion_point = Some(block);
        self.insertion_anchor = None;
    }

    pub fn insertion_point(&self) -> Option<Ref<Block>> {
        self.insertion_point.clone()
    }

    pub fn clear_insertion_point(&mut self) {
        self.insertion_point = None;
        self.insertion_anchor = None;
    }

    pub fn set_insertion_before(&mut self, operation: Ref<Operation>) {
        match operation.read().parent.clone() {
            Some(parent) => {
                self.insertion_point = Some(parent);
                self.insertion_anchor = Some(operation);
            }
            None => self.clear_insertion_point(),
        }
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
        let anchor_index = self.insertion_anchor.as_ref().and_then(|anchor| {
            let parent = anchor.read().parent.clone();
            parent
                .filter(|parent| parent == &block)
                .and_then(|_| block.read().operations.iter().position(|candidate| candidate == anchor))
        });

        match anchor_index {
            Some(index) => block.write().operations.insert(index, operation.clone()),
            None => block.write().operations.push(operation.clone()),
        }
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
}

// ====================================================================================== //
//               Region & Block
// ====================================================================================== //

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

// ====================================================================================== //
//               Location
// ====================================================================================== //

pub struct Location {
    data: Box<dyn LocationData>,
}

pub trait LocationData: Any + Send + Sync {
    fn display(&self) -> String;
    fn eq(&self, other: &dyn LocationData) -> bool;
}

impl Location {
    pub(crate) fn new<T: LocationData>(data: T) -> Self {
        Self { data: Box::new(data) }
    }

    pub fn display(&self) -> String {
        self.data.display()
    }

    pub fn data_ref<T: LocationData>(&self) -> Option<&T> {
        (&*self.data as &dyn Any).downcast_ref()
    }
}

// ====================================================================================== //
//               Value
// ====================================================================================== //

pub struct Value {
    pub owner: ValueOwner,
    pub result_number: u32,
    pub ty: Ref<Type>,
    pub used_operations: Vec<Ref<Operation>>,
}

#[derive(Clone)]
pub enum ValueOwner {
    OperationResult(Ref<Operation>),
    BlockArgument(Ref<Block>),
}

impl Value {
    pub fn result(op: Ref<Operation>, ty: Ref<Type>, result_number: u32) -> Self {
        Self { owner: ValueOwner::OperationResult(op), result_number, ty, used_operations: vec![] }
    }

    pub fn argument(block: Ref<Block>, ty: Ref<Type>, result_number: u32) -> Self {
        Self { owner: ValueOwner::BlockArgument(block), result_number, ty, used_operations: vec![] }
    }

    pub fn used_operations_mut(&mut self) -> &mut [Ref<Operation>] {
        &mut self.used_operations
    }

    pub fn add_used_operation(&mut self, operation: Ref<Operation>) {
        if !self.used_operations.contains(&operation) {
            self.used_operations.push(operation);
        }
    }

    pub fn remove_used_operation(&mut self, operation: &Ref<Operation>) {
        self.used_operations.retain(|user| user != operation);
    }

    pub fn ty(&self) -> Ref<Type> {
        self.ty.clone()
    }

    pub fn is_type<T: TypeData>(&self) -> bool {
        self.ty.read().is_type::<T>()
    }
}

// ====================================================================================== //
//               Test
// ====================================================================================== //

#[cfg(test)]
mod tests {
    use crate::ir::{Context, F32Type, Value, ValueOwner};

    #[test]
    fn locations_are_interned_and_printed() {
        let mut ctx = Context::new();

        let u1 = ctx.unknown_loc();
        let u2 = ctx.unknown_loc();
        assert!(u1 == u2);
        assert_eq!(u1.read().display(), "loc(unknown)");

        let f1 = ctx.file_line_col_loc("a.mlir", 1, 2);
        let f2 = ctx.file_line_col_loc("a.mlir", 1, 2);
        let f3 = ctx.file_line_col_loc("a.mlir", 2, 2);
        assert!(f1 == f2);
        assert!(f1 != f3);
        assert_eq!(f1.read().display(), "loc(\"a.mlir\":1:2)");
    }

    #[test]
    fn result_value_records_owner_and_number() {
        let mut ctx = Context::new();
        let f32_ty = F32Type::get(&mut ctx);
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

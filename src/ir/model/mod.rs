mod attr;
mod dialect;
mod location;
mod op;
mod ty;
mod value;
use crate::{Own, Ref, ir::BuiltinDialect};
pub use attr::*;
pub use dialect::*;
pub use location::*;
pub use op::*;
use std::collections::HashMap;
pub use ty::*;
pub use value::*;

pub struct Context {
    pub dialects: HashMap<String, Own<Dialect>>,
    pub types: HashMap<Ref<Dialect>, Vec<Own<Type>>>,
    pub opdefines: HashMap<Ref<Dialect>, Vec<Own<OpDefine>>>,

    pub attributes: Vec<Own<Attribute>>,
    pub locations: Vec<Own<Location>>,
    pub operations: Vec<Own<Operation>>,
    pub regions: Vec<Own<Region>>,
    pub blocks: Vec<Own<Block>>,
    pub values: Vec<Own<Value>>,

    // 当前插入点：手动构建 IR 时，后续 op 默认插到这个 block
    pub insertion_point: Option<Ref<Block>>,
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
            opdefines: HashMap::new(),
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

    // 设置当前插入点；之后的 arith/其它手动构造接口会插到这个 block
    pub fn set_insertion_point(&mut self, block: Ref<Block>) {
        self.insertion_point = Some(block);
    }

    pub fn insertion_point(&self) -> Option<Ref<Block>> {
        self.insertion_point.clone()
    }

    pub fn clear_insertion_point(&mut self) {
        self.insertion_point = None;
    }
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

impl Context {
    pub fn register_region(&mut self, owner: Ref<Operation>, kind: RegionKind) -> Ref<Region> {
        let region = Own::new(Region::new(owner, kind));
        let ret = region.downgrade();
        self.regions.push(region);
        ret
    }

    pub fn register_block(&mut self, parent: Ref<Region>) -> Ref<Block> {
        let block = Own::new(Block::new(parent));
        let ret = block.downgrade();
        self.blocks.push(block);
        ret
    }

    pub fn insert_op_to_block(&self, operation: Ref<Operation>, block: Ref<Block>) {
        block.write().operations.push(operation.clone());
        operation.write().parent = Some(block);
    }
}

impl Region {
    pub fn new(owner: Ref<Operation>, kind: RegionKind) -> Self {
        Self { blocks: vec![], owner, kind }
    }
}

impl Block {
    pub fn new(parent: Ref<Region>) -> Self {
        Self { arguments: vec![], operations: vec![], parent }
    }
}

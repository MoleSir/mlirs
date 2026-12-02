use crate::{
    MlirResult, Ref,
    ir::{Attribute, Block, Context, IntoOperationBuilderOptions, Location, OperationBuilderOptions, Region, Value},
};
use std::collections::BTreeMap;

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

pub trait Op: Sized {
    type Args: Sized;

    fn from_operation(operation: Ref<Operation>) -> MlirResult<Self>;

    fn create(context: &mut Context, args: Self::Args, options: impl IntoOperationBuilderOptions) -> MlirResult<Self> {
        let options = options.into(context)?;
        Self::create_impl(context, args, options)
    }

    fn create_impl(context: &mut Context, args: Self::Args, options: OperationBuilderOptions) -> MlirResult<Self>;
}

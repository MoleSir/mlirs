use crate::{
    MlirError, MlirResult, Ref,
    ir::{
        ArrayAttr, Attribute, Block, BoolAttr, Context, DictionaryAttr, FlatSymbolRefAttr, FloatAttr, IntegerAttr,
        IntoOperationBuilderOptions, Location, OperationBuilderOptions, Region, RegionKind, StringAttr, Type, TypeAttr,
        UnitAttr, Value, io, lower,
    },
};
use std::{collections::BTreeMap, path::Path};

//==========================================================================//
// Operation
//==========================================================================//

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

    pub fn get_attr(&self, name: &str) -> MlirResult<Ref<Attribute>> {
        self.attributes.get(name).ok_or_else(|| MlirError::AttrNotFound(name.to_string())).cloned()
    }

    pub fn get_region(&self, index: usize) -> MlirResult<Ref<Region>> {
        self.regions.get(index).cloned().ok_or(MlirError::RegionNotFound(index))
    }

    pub fn get_attr_str(&self, name: &str) -> MlirResult<String> {
        let attr = self.get_attr(name)?;
        let attr = attr.read();
        attr.data_ref::<StringAttr>()
            .map(|attr| attr.value.clone())
            .ok_or_else(|| MlirError::AttrTypeMismatch(name.to_string(), "string"))
    }

    pub fn get_attr_type(&self, name: &str) -> MlirResult<Ref<Type>> {
        let attr = self.get_attr(name)?;
        let attr = attr.read();
        attr.data_ref::<TypeAttr>()
            .map(|attr| attr.ty.clone())
            .ok_or_else(|| MlirError::AttrTypeMismatch(name.to_string(), "type"))
    }

    pub fn get_attr_int(&self, name: &str) -> MlirResult<i64> {
        let attr = self.get_attr(name)?;
        let attr = attr.read();
        attr.data_ref::<IntegerAttr>()
            .map(|attr| attr.value)
            .ok_or_else(|| MlirError::AttrTypeMismatch(name.to_string(), "integer"))
    }

    pub fn get_attr_float(&self, name: &str) -> MlirResult<f64> {
        let attr = self.get_attr(name)?;
        let attr = attr.read();
        attr.data_ref::<FloatAttr>()
            .map(|attr| attr.value)
            .ok_or_else(|| MlirError::AttrTypeMismatch(name.to_string(), "float"))
    }

    pub fn get_attr_bool(&self, name: &str) -> MlirResult<bool> {
        let attr = self.get_attr(name)?;
        let attr = attr.read();
        attr.data_ref::<BoolAttr>()
            .map(|attr| attr.value)
            .ok_or_else(|| MlirError::AttrTypeMismatch(name.to_string(), "bool"))
    }

    pub fn get_attr_unit(&self, name: &str) -> MlirResult<()> {
        let attr = self.get_attr(name)?;
        let attr = attr.read();
        if attr.data_ref::<UnitAttr>().is_some() {
            Ok(())
        } else {
            Err(MlirError::AttrTypeMismatch(name.to_string(), "unit"))
        }
    }

    pub fn get_attr_symbol_ref(&self, name: &str) -> MlirResult<String> {
        let attr = self.get_attr(name)?;
        let attr = attr.read();
        attr.data_ref::<FlatSymbolRefAttr>()
            .map(|attr| attr.value.clone())
            .ok_or_else(|| MlirError::AttrTypeMismatch(name.to_string(), "flat symbol reference"))
    }

    pub fn get_attr_array(&self, name: &str) -> MlirResult<Vec<Ref<Attribute>>> {
        let attr = self.get_attr(name)?;
        let attr = attr.read();
        attr.data_ref::<ArrayAttr>()
            .map(|attr| attr.values.clone())
            .ok_or_else(|| MlirError::AttrTypeMismatch(name.to_string(), "array"))
    }

    pub fn get_attr_dict(&self, name: &str) -> MlirResult<BTreeMap<String, Ref<Attribute>>> {
        let attr = self.get_attr(name)?;
        let attr = attr.read();
        attr.data_ref::<DictionaryAttr>()
            .map(|attr| attr.values.clone())
            .ok_or_else(|| MlirError::AttrTypeMismatch(name.to_string(), "dictionary"))
    }
}

//==========================================================================//
// Op Api
//==========================================================================//

pub trait Op: Sized {
    type Args: Sized;

    fn from_operation(operation: Ref<Operation>) -> MlirResult<Self>;

    fn create(context: &mut Context, args: Self::Args, options: impl IntoOperationBuilderOptions) -> MlirResult<Self> {
        let options = options.into(context)?;
        Self::create_impl(context, args, options)
    }

    fn create_impl(context: &mut Context, args: Self::Args, options: OperationBuilderOptions) -> MlirResult<Self>;
}

//==========================================================================//
// Module Op
//==========================================================================//

#[derive(Clone)]
pub struct Module {
    pub operation: Ref<Operation>,
    pub body: Ref<Block>,
}

impl Op for Module {
    type Args = ();

    fn from_operation(operation: Ref<Operation>) -> MlirResult<Self> {
        let body = operation.read().get_region(0)?.read().get_block(0)?.clone();
        Ok(Self { operation, body })
    }

    fn create_impl(context: &mut Context, _args: Self::Args, _options: OperationBuilderOptions) -> MlirResult<Self> {
        let mut builder = context.operation_builder("builtin.module");
        let region = builder.add_region(RegionKind::Graph);
        let body = builder.add_block(region);
        let operation = builder.build();
        Ok(Self { operation, body })
    }
}

impl Module {
    pub fn create(context: &mut Context) -> Self {
        let mut builder = context.operation_builder("builtin.module");
        let region = builder.add_region(RegionKind::Graph);
        let body = builder.add_block(region);
        let operation = builder.build();
        Self { operation, body }
    }

    /// 从 generic MLIR 文本解析，并 lower 成 IR
    pub fn parse(context: &mut Context, source: &str) -> MlirResult<Self> {
        let ast = io::read::parse_module(source)?;
        let mut operations = lower::lower_module(&ast, context)?;

        // 顶层必须恰好是一个 builtin.module
        if operations.len() != 1 {
            return Err(MlirError::InvalidModule(format!(
                "expected exactly one top-level operation, found {}",
                operations.len()
            )));
        }

        Self::from_operation(operations.remove(0))
    }

    pub fn from_file(context: &mut Context, path: impl AsRef<Path>) -> MlirResult<Self> {
        let source = std::fs::read_to_string(path)?;
        Self::parse(context, &source)
    }

    pub fn from_operation(operation: Ref<Operation>) -> MlirResult<Self> {
        let name = operation.read().name.clone();
        if name != "builtin.module" {
            return Err(MlirError::InvalidModule(format!("expected `builtin.module`, found `{name}`")));
        }

        // module 必须有一个 region 和一个 body block
        let region = {
            let op = operation.read();
            op.regions
                .first()
                .cloned()
                .ok_or_else(|| MlirError::InvalidModule("module has no region".to_string()))?
        };
        let body = {
            let region = region.read();
            region
                .blocks
                .first()
                .cloned()
                .ok_or_else(|| MlirError::InvalidModule("module has no body block".to_string()))?
        };

        Ok(Self { operation, body })
    }

    pub fn dump(&self) -> String {
        io::write::write_module(self)
    }

    pub fn operation(&self) -> Ref<Operation> {
        self.operation.clone()
    }

    pub fn body(&self) -> Option<Ref<Region>> {
        self.operation.read().regions.first().cloned()
    }
}

impl std::fmt::Display for Module {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter.write_str(&self.dump())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ir::{Context, F32Type, IntegerType};

    fn test_operation() -> (Operation, Context) {
        let mut context = Context::new();
        let builtin = context.builtin();
        let i32_ty = context.intern_type(builtin, IntegerType::I32);
        let f32_ty = F32Type::get(&mut context);

        let unit = context.attr_unit();
        let false_attr = context.attr_bool(false);

        let mut dict = BTreeMap::new();
        dict.insert("flag".to_string(), false_attr);

        let mut attributes = BTreeMap::new();
        attributes.insert("s".to_string(), context.attr_string("hi"));
        attributes.insert("t".to_string(), context.attr_type(i32_ty.clone()));
        attributes.insert("i".to_string(), context.attr_integer(42, i32_ty));
        attributes.insert("f".to_string(), context.attr_float(1.5, f32_ty));
        attributes.insert("b".to_string(), context.attr_bool(true));
        attributes.insert("u".to_string(), unit.clone());
        attributes.insert("sym".to_string(), context.attr_flat_symbol_ref("callee"));
        attributes.insert("a".to_string(), context.attr_array(vec![unit]));
        attributes.insert("d".to_string(), context.attr_dictionary(dict));

        (Operation { name: "test.op".to_string(), attributes, ..Default::default() }, context)
    }

    #[test]
    fn reads_typed_attributes() {
        let (operation, _context) = test_operation();

        assert_eq!(operation.get_attr_str("s").expect("string"), "hi");
        assert_eq!(operation.get_attr_type("t").expect("type").read().display(), "i32");
        assert_eq!(operation.get_attr_int("i").expect("int"), 42);
        assert_eq!(operation.get_attr_float("f").expect("float"), 1.5);
        assert!(operation.get_attr_bool("b").expect("bool"));
        assert!(operation.get_attr_unit("u").is_ok());
        assert_eq!(operation.get_attr_symbol_ref("sym").expect("symbol"), "callee");
        assert_eq!(operation.get_attr_array("a").expect("array").len(), 1);
        assert_eq!(operation.get_attr_dict("d").expect("dict").len(), 1);
    }

    #[test]
    fn reports_missing_and_mismatched_attributes() {
        let (operation, _context) = test_operation();

        match operation.get_attr("missing") {
            Err(MlirError::AttrNotFound(name)) => assert_eq!(name, "missing"),
            _ => panic!("expected AttrNotFound"),
        }

        match operation.get_attr_str("i") {
            Err(MlirError::AttrTypeMismatch(name, expected)) => {
                assert_eq!(name, "i");
                assert_eq!(expected, "string");
            }
            _ => panic!("expected AttrTypeMismatch"),
        }
    }
}

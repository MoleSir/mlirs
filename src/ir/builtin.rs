use std::any::Any;
use std::collections::BTreeMap;
use std::path::Path;

use crate::{
    MlirError, MlirResult, Ref,
    ir::{
        AttrData, Attribute, Block, Context, Dialect, DialectDefine, Location, LocationData, Operation, Region,
        RegionKind, Type, TypeData, io, lower,
    },
};

pub struct BuiltinDialect;

impl DialectDefine for BuiltinDialect {
    fn namespace(&self) -> &'static str {
        "builtin"
    }

    fn initialize_types(&self, dialect: Ref<Dialect>, context: &mut Context) {
        context.intern_type(dialect.clone(), F32Type);
        context.intern_type(dialect.clone(), IntegerType::I1);
        context.intern_type(dialect.clone(), IntegerType::I8);
        context.intern_type(dialect.clone(), IntegerType::I16);
        context.intern_type(dialect.clone(), IntegerType::I32);
        context.intern_type(dialect.clone(), IntegerType::I64);
    }
}

//==========================================================================//
// Builtin Types
//==========================================================================//

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct F32Type;

impl F32Type {
    pub fn new() -> Self {
        Self
    }

    pub fn create(context: &mut Context) -> Ref<Type> {
        let builtin = context.builtin();
        context.intern_type(builtin, F32Type)
    }
}

impl TypeData for F32Type {
    fn display(&self) -> String {
        "f32".to_string()
    }

    fn eq(&self, other: &dyn TypeData) -> bool {
        (other as &dyn Any).downcast_ref::<Self>().is_some()
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Signedness {
    Signless,
    Signed,
    Unsigned,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct IntegerType {
    pub bits: u32,
    pub signedness: Signedness,
}

impl IntegerType {
    pub const I1: Self = Self::new_signless(1);
    pub const I8: Self = Self::new_signless(8);
    pub const I16: Self = Self::new_signless(16);
    pub const I32: Self = Self::new_signless(32);
    pub const I64: Self = Self::new_signless(64);

    pub const SI1: Self = Self::new_signed(1);
    pub const SI8: Self = Self::new_signed(8);
    pub const SI16: Self = Self::new_signed(16);
    pub const SI32: Self = Self::new_signed(32);
    pub const SI64: Self = Self::new_signed(64);

    pub const UI1: Self = Self::new_unsigned(1);
    pub const UI8: Self = Self::new_unsigned(8);
    pub const UI16: Self = Self::new_unsigned(16);
    pub const UI32: Self = Self::new_unsigned(32);
    pub const UI64: Self = Self::new_unsigned(64);

    pub fn create(context: &mut Context, data: IntegerType) -> Ref<Type> {
        let builtin = context.builtin();
        context.intern_type(builtin, data)
    }

    pub const fn new_signless(bits: u32) -> Self {
        Self { bits, signedness: Signedness::Signless }
    }

    pub const fn new_signed(bits: u32) -> Self {
        Self { bits, signedness: Signedness::Signed }
    }

    pub const fn new_unsigned(bits: u32) -> Self {
        Self { bits, signedness: Signedness::Unsigned }
    }
}

impl TypeData for IntegerType {
    fn display(&self) -> String {
        match self.signedness {
            Signedness::Signless => format!("i{}", self.bits),
            Signedness::Signed => format!("si{}", self.bits),
            Signedness::Unsigned => format!("ui{}", self.bits),
        }
    }

    fn eq(&self, other: &dyn TypeData) -> bool {
        (other as &dyn Any)
            .downcast_ref::<Self>()
            .is_some_and(|o| self.bits == o.bits && self.signedness == o.signedness)
    }
}

pub struct FunctionType {
    pub inputs: Vec<Ref<Type>>,
    pub outputs: Vec<Ref<Type>>,
}

impl FunctionType {
    pub(crate) fn new(inputs: impl Into<Vec<Ref<Type>>>, outputs: impl Into<Vec<Ref<Type>>>) -> Self {
        Self { inputs: inputs.into(), outputs: outputs.into() }
    }

    pub fn create(
        context: &mut Context,
        inputs: impl Into<Vec<Ref<Type>>>,
        outputs: impl Into<Vec<Ref<Type>>>,
    ) -> Ref<Type> {
        let builtin = context.builtin();
        context.intern_type(builtin, FunctionType::new(inputs, outputs))
    }
}

impl TypeData for FunctionType {
    fn display(&self) -> String {
        format!("({}) -> ({})", format_types(&self.inputs), format_types(&self.outputs))
    }

    fn eq(&self, other: &dyn TypeData) -> bool {
        match (other as &dyn Any).downcast_ref::<Self>() {
            Some(other) => eq_types(&self.inputs, &other.inputs) && eq_types(&self.outputs, &other.outputs),
            None => false,
        }
    }
}

fn eq_types(type_lst1: &[Ref<Type>], type_lst2: &[Ref<Type>]) -> bool {
    if type_lst1.len() != type_lst2.len() {
        return false;
    }
    for (ty1, ty2) in type_lst1.iter().zip(type_lst2.iter()) {
        if !ty1.read().eq(&ty2.read()) {
            return false;
        }
    }
    true
}

fn format_types(types: &[Ref<Type>]) -> String {
    let mut res = String::new();
    for (i, ty) in types.iter().enumerate() {
        if i != 0 {
            res.push_str(", ");
        }
        res.push_str(&ty.read().display());
    }
    res
}

//==========================================================================//
// Builtin Op
//==========================================================================//

#[derive(Clone)]
pub struct Module {
    pub operation: Ref<Operation>,
    pub body: Ref<Block>,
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

impl Context {
    // Context 上的便利入口，用户不需要接触 io/lower
    pub fn parse_module(&mut self, source: &str) -> MlirResult<Module> {
        Module::parse(self, source)
    }

    pub fn load_module(&mut self, path: impl AsRef<Path>) -> MlirResult<Module> {
        Module::from_file(self, path)
    }
}

//==========================================================================//
// Builtin attributes
//==========================================================================//

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct UnitAttr;

impl AttrData for UnitAttr {
    fn display(&self) -> String {
        "unit".to_string()
    }

    fn eq(&self, other: &dyn AttrData) -> bool {
        (other as &dyn Any).downcast_ref::<Self>().is_some()
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BoolAttr {
    pub value: bool,
}

impl BoolAttr {
    pub const fn new(value: bool) -> Self {
        Self { value }
    }
}

impl AttrData for BoolAttr {
    fn display(&self) -> String {
        self.value.to_string()
    }

    fn eq(&self, other: &dyn AttrData) -> bool {
        (other as &dyn Any).downcast_ref::<Self>().is_some_and(|o| self.value == o.value)
    }
}

#[derive(Clone, PartialEq, Eq)]
pub struct IntegerAttr {
    pub value: i64,
    pub ty: Ref<Type>,
}

impl IntegerAttr {
    pub fn new(value: i64, ty: Ref<Type>) -> Self {
        Self { value, ty }
    }
}

impl AttrData for IntegerAttr {
    fn display(&self) -> String {
        format!("{} : {}", self.value, self.ty.read().display())
    }

    fn eq(&self, other: &dyn AttrData) -> bool {
        (other as &dyn Any).downcast_ref::<Self>().is_some_and(|o| self.value == o.value && self.ty == o.ty)
    }

    fn ty(&self) -> Option<Ref<Type>> {
        Some(self.ty.clone())
    }
}

#[derive(Clone)]
pub struct FloatAttr {
    pub value: f64,
    pub ty: Ref<Type>,
}

impl FloatAttr {
    pub fn new(value: f64, ty: Ref<Type>) -> Self {
        Self { value, ty }
    }
}

impl AttrData for FloatAttr {
    fn display(&self) -> String {
        format!("{} : {}", self.value, self.ty.read().display())
    }

    fn eq(&self, other: &dyn AttrData) -> bool {
        (other as &dyn Any)
            .downcast_ref::<Self>()
            .is_some_and(|o| self.value.to_bits() == o.value.to_bits() && self.ty == o.ty)
    }

    fn ty(&self) -> Option<Ref<Type>> {
        Some(self.ty.clone())
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct StringAttr {
    pub value: String,
}

impl AttrData for StringAttr {
    fn display(&self) -> String {
        format!("{:?}", self.value)
    }

    fn eq(&self, other: &dyn AttrData) -> bool {
        (other as &dyn Any).downcast_ref::<Self>().is_some_and(|o| self.value == o.value)
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct FlatSymbolRefAttr {
    pub value: String,
}

impl AttrData for FlatSymbolRefAttr {
    fn display(&self) -> String {
        format!("@{}", self.value)
    }

    fn eq(&self, other: &dyn AttrData) -> bool {
        (other as &dyn Any).downcast_ref::<Self>().is_some_and(|o| self.value == o.value)
    }
}

#[derive(Clone, PartialEq, Eq)]
pub struct TypeAttr {
    pub ty: Ref<Type>,
}

impl AttrData for TypeAttr {
    fn display(&self) -> String {
        self.ty.read().display()
    }

    fn eq(&self, other: &dyn AttrData) -> bool {
        (other as &dyn Any).downcast_ref::<Self>().is_some_and(|o| self.ty == o.ty)
    }
}

#[derive(Clone, PartialEq, Eq)]
pub struct ArrayAttr {
    pub values: Vec<Ref<Attribute>>,
}

impl AttrData for ArrayAttr {
    fn display(&self) -> String {
        let values: Vec<String> = self.values.iter().map(|a| a.read().display()).collect();
        format!("[{}]", values.join(", "))
    }

    fn eq(&self, other: &dyn AttrData) -> bool {
        (other as &dyn Any).downcast_ref::<Self>().is_some_and(|o| self.values == o.values)
    }
}

#[derive(Clone, PartialEq, Eq)]
pub struct DictionaryAttr {
    pub values: BTreeMap<String, Ref<Attribute>>,
}

impl AttrData for DictionaryAttr {
    fn display(&self) -> String {
        let values: Vec<String> =
            self.values.iter().map(|(name, value)| format!("{} = {}", name, value.read().display())).collect();
        format!("{{{}}}", values.join(", "))
    }

    fn eq(&self, other: &dyn AttrData) -> bool {
        (other as &dyn Any).downcast_ref::<Self>().is_some_and(|o| self.values == o.values)
    }
}

//==========================================================================//
// Builtin locations
//==========================================================================//

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct UnknownLoc;

impl LocationData for UnknownLoc {
    fn display(&self) -> String {
        "loc(unknown)".to_string()
    }

    fn eq(&self, other: &dyn LocationData) -> bool {
        (other as &dyn Any).downcast_ref::<Self>().is_some()
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct FileLineColLoc {
    pub file: String,
    pub line: u32,
    pub col: u32,
}

impl FileLineColLoc {
    pub fn new(file: impl Into<String>, line: u32, col: u32) -> Self {
        Self { file: file.into(), line, col }
    }
}

impl LocationData for FileLineColLoc {
    fn display(&self) -> String {
        format!("loc({:?}:{}:{})", self.file, self.line, self.col)
    }

    fn eq(&self, other: &dyn LocationData) -> bool {
        (other as &dyn Any)
            .downcast_ref::<Self>()
            .is_some_and(|o| self.file == o.file && self.line == o.line && self.col == o.col)
    }
}

//==========================================================================//
// Context constructors for builtin attributes and locations
//==========================================================================//

impl Context {
    pub fn attr_unit(&mut self) -> Ref<Attribute> {
        let builtin = self.builtin();
        self.intern_attr(builtin, UnitAttr)
    }

    pub fn attr_bool(&mut self, value: bool) -> Ref<Attribute> {
        let builtin = self.builtin();
        self.intern_attr(builtin, BoolAttr::new(value))
    }

    pub fn attr_integer(&mut self, value: i64, ty: Ref<Type>) -> Ref<Attribute> {
        let builtin = self.builtin();
        self.intern_attr(builtin, IntegerAttr::new(value, ty))
    }

    pub fn attr_float(&mut self, value: f64, ty: Ref<Type>) -> Ref<Attribute> {
        let builtin = self.builtin();
        self.intern_attr(builtin, FloatAttr::new(value, ty))
    }

    pub fn attr_string(&mut self, value: impl Into<String>) -> Ref<Attribute> {
        let builtin = self.builtin();
        self.intern_attr(builtin, StringAttr { value: value.into() })
    }

    pub fn attr_flat_symbol_ref(&mut self, value: impl Into<String>) -> Ref<Attribute> {
        let builtin = self.builtin();
        self.intern_attr(builtin, FlatSymbolRefAttr { value: value.into() })
    }

    pub fn attr_type(&mut self, ty: Ref<Type>) -> Ref<Attribute> {
        let builtin = self.builtin();
        self.intern_attr(builtin, TypeAttr { ty })
    }

    pub fn attr_array(&mut self, values: Vec<Ref<Attribute>>) -> Ref<Attribute> {
        let builtin = self.builtin();
        self.intern_attr(builtin, ArrayAttr { values })
    }

    pub fn attr_dictionary(&mut self, values: BTreeMap<String, Ref<Attribute>>) -> Ref<Attribute> {
        let builtin = self.builtin();
        self.intern_attr(builtin, DictionaryAttr { values })
    }

    pub fn unknown_loc(&mut self) -> Ref<Location> {
        self.intern_location(UnknownLoc)
    }

    pub fn file_line_col_loc(&mut self, file: impl Into<String>, line: u32, col: u32) -> Ref<Location> {
        self.intern_location(FileLineColLoc::new(file, line, col))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::MlirError;
    use crate::ir::RegionKind;

    const MODULE: &str = r#""builtin.module"() ({
      ^bb0:
        "test.op"() : () -> ()
    }) : () -> ()"#;

    #[test]
    fn parses_module_from_source() {
        let mut context = Context::new();
        let module = Module::parse(&mut context, MODULE).expect("parse module");

        assert_eq!(module.operation().read().name, "builtin.module");
        assert!(module.body().is_some());
    }

    #[test]
    fn parses_module_via_context_helper() {
        let mut context = Context::new();
        let module = context.parse_module(MODULE).expect("parse module");

        assert_eq!(module.operation().read().name, "builtin.module");
    }

    #[test]
    fn rejects_non_module_top_level_op() {
        let mut context = Context::new();

        match Module::parse(&mut context, r#""test.op"() : () -> ()"#) {
            Ok(_) => panic!("expected InvalidModule"),
            Err(MlirError::InvalidModule(_)) => {}
            Err(other) => panic!("unexpected error: {other}"),
        }
    }

    #[test]
    fn rejects_multiple_top_level_ops() {
        let mut context = Context::new();
        let source = r#""builtin.module"() : () -> ()
"test.op"() : () -> ()"#;

        match Module::parse(&mut context, source) {
            Ok(_) => panic!("expected InvalidModule"),
            Err(MlirError::InvalidModule(_)) => {}
            Err(other) => panic!("unexpected error: {other}"),
        }
    }

    #[test]
    fn parses_module_from_file() {
        let path = std::env::temp_dir().join(format!("mlirs_module_{}.mlir", std::process::id()));
        std::fs::write(&path, MODULE).expect("write temp module");

        let mut context = Context::new();
        let module = context.load_module(&path).expect("parse module file");
        assert_eq!(module.operation().read().name, "builtin.module");

        let _ = std::fs::remove_file(&path);
    }

    #[test]
    fn builtin_registers_scalar_types() {
        let context = Context::new();
        let builtin = context.builtin();

        let names: Vec<String> = builtin.read().types.iter().map(|ty| ty.read().name()).collect();

        assert_eq!(names.len(), 6);
        for expected in ["builtin.i1", "builtin.i8", "builtin.i16", "builtin.i32", "builtin.i64", "builtin.f32"] {
            assert!(names.iter().any(|name| name == expected), "missing {expected}: {names:?}");
        }
    }

    #[test]
    fn module_body_is_graph_region() {
        let mut context = Context::new();
        let module = context.parse_module(MODULE).expect("parse module");

        let body = module.body().expect("module body");
        assert!(matches!(&body.read().kind, RegionKind::Graph));
    }

    #[test]
    fn from_operation_checks_module_name() {
        let mut context = Context::new();

        let module = Module::create(&mut context);
        assert!(Module::from_operation(module.operation()).is_ok());

        // 只有名字、没有 region/block 的 op 也不能算 module
        let bare = context.operation_builder("builtin.module").build();
        match Module::from_operation(bare) {
            Ok(_) => panic!("expected InvalidModule"),
            Err(MlirError::InvalidModule(_)) => {}
            Err(other) => panic!("unexpected error: {other}"),
        }

        let other_op = context.operation_builder("test.op").build();
        match Module::from_operation(other_op) {
            Ok(_) => panic!("expected InvalidModule"),
            Err(MlirError::InvalidModule(_)) => {}
            Err(other) => panic!("unexpected error: {other}"),
        }
    }

    #[test]
    fn builtin_attributes_and_location_lower_through_module() {
        let source = r#""builtin.module"() ({
          ^bb0:
            "test.op"() {u = unit, b = true, i = 7 : i32, f = 1.5 : f32, s = "hi", t = i32, a = [unit, 1 : i32], d = {x = false}} : () -> () loc(unknown)
        }) : () -> ()"#;

        let mut context = Context::new();
        let module = context.parse_module(source).expect("parse module");
        let body = module.body().expect("module body");
        let block = body.read().blocks[0].clone();
        let op = block.read().operations[0].clone();
        let op = op.read();

        assert_eq!(op.attributes["u"].read().display(), "unit");
        assert_eq!(op.attributes["b"].read().display(), "true");
        assert_eq!(op.attributes["i"].read().display(), "7 : i32");
        assert_eq!(op.attributes["f"].read().display(), "1.5 : f32");
        assert_eq!(op.attributes["s"].read().display(), "\"hi\"");
        assert_eq!(op.attributes["t"].read().display(), "i32");
        assert_eq!(op.attributes["a"].read().display(), "[unit, 1 : i32]");
        assert_eq!(op.attributes["d"].read().display(), "{x = false}");
        assert_eq!(op.location.as_ref().unwrap().read().display(), "loc(unknown)");
    }
}

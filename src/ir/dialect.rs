use crate::{
    MlirResult, Ref,
    ir::{Context, F32Type, IndexType, IntegerType, Location, LocationData, Module, Type},
};
use std::{any::Any, path::Path, sync::Arc};

//==========================================================================//
// API
//==========================================================================//

pub struct Dialect {
    pub types: Vec<Ref<Type>>,
    pub define: Arc<dyn DialectDefine>,
}

pub trait DialectDefine: Any + Send + Sync {
    fn namespace(&self) -> &'static str;
    fn initialize_types(&self, dialect: Ref<Dialect>, context: &mut Context);
}

impl Dialect {
    pub fn new(define: Arc<dyn DialectDefine>) -> Self {
        Self { types: Vec::new(), define }
    }

    pub fn namespace(&self) -> &'static str {
        self.define.namespace()
    }

    pub fn add_type(&mut self, ty: Ref<Type>) {
        self.types.push(ty);
    }

    pub fn define_ref<D: DialectDefine>(&self) -> Option<&D> {
        (&*self.define as &dyn Any).downcast_ref()
    }
}

pub struct BuiltinDialect;

impl DialectDefine for BuiltinDialect {
    fn namespace(&self) -> &'static str {
        "builtin"
    }

    fn initialize_types(&self, dialect: Ref<Dialect>, context: &mut Context) {
        context.intern_type(dialect.clone(), F32Type);
        context.intern_type(dialect.clone(), IndexType);
        context.intern_type(dialect.clone(), IntegerType::I1);
        context.intern_type(dialect.clone(), IntegerType::I8);
        context.intern_type(dialect.clone(), IntegerType::I16);
        context.intern_type(dialect.clone(), IntegerType::I32);
        context.intern_type(dialect.clone(), IntegerType::I64);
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
// Context constructors for builtin locations
//==========================================================================//

impl Context {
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

        assert_eq!(names.len(), 7);
        for expected in [
            "builtin.i1",
            "builtin.i8",
            "builtin.i16",
            "builtin.i32",
            "builtin.i64",
            "builtin.f32",
            "builtin.index",
        ] {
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

    #[test]
    fn dialect_registration_is_idempotent() {
        let mut ctx = Context::new();
        let builtin = ctx.dialect("builtin").unwrap();
        let again = ctx.register_dialect(BuiltinDialect);
        assert!(builtin == again);
    }
}

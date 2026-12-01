use crate::{
    Own, Ref,
    ir::{Context, Dialect, Type},
};
use std::any::Any;

pub struct Attribute {
    dialect: Ref<Dialect>,
    data: Box<dyn AttrData>,
}

/// Structural equality used by the interning table in `Context::register_attr`.
///
/// Implementations must:
/// - return `false` for a different concrete Rust type;
/// - compare every field that participates in attribute identity;
/// - be symmetric and reflexive.
pub trait AttrData: Any + Send + Sync {
    fn display(&self) -> String;
    fn eq(&self, other: &dyn AttrData) -> bool;
    fn ty(&self) -> Option<Ref<Type>> {
        None
    }
}

impl Attribute {
    pub(crate) fn new<T: AttrData>(dialect: Ref<Dialect>, data: T) -> Self {
        Self { dialect, data: Box::new(data) }
    }

    pub fn dialect(&self) -> Ref<Dialect> {
        self.dialect.clone()
    }

    pub fn display(&self) -> String {
        self.data.display()
    }

    pub fn ty(&self) -> Option<Ref<Type>> {
        self.data.ty()
    }

    pub fn data_ref<T: AttrData>(&self) -> Option<&T> {
        (&*self.data as &dyn Any).downcast_ref()
    }
}

impl Context {
    pub fn register_attr<T: AttrData>(&mut self, dialect: Ref<Dialect>, data: T) -> Ref<Attribute> {
        for attr in &self.attributes {
            let attr_guard = attr.read();
            if attr_guard.dialect == dialect && data.eq(attr_guard.data.as_ref()) {
                return attr.downgrade();
            }
        }

        let attr = Own::new(Attribute::new(dialect, data));
        let ret = attr.downgrade();
        self.attributes.push(attr);
        ret
    }
}

#[cfg(test)]
mod tests {
    use crate::ir::{Context, F32Type, IntegerAttr, IntegerType};
    use std::collections::BTreeMap;

    #[test]
    fn unit_attr_is_interned() {
        let mut ctx = Context::new();
        let a = ctx.unit_attr();
        let b = ctx.unit_attr();
        assert!(a == b);
        assert_eq!(a.read().display(), "unit");
    }

    #[test]
    fn bool_attrs_are_distinct() {
        let mut ctx = Context::new();
        let t = ctx.bool_attr(true);
        let f = ctx.bool_attr(false);
        assert!(t != f);
        assert_eq!(t.read().display(), "true");
        assert_eq!(f.read().display(), "false");
    }

    #[test]
    fn integer_attr_includes_value_and_type() {
        let mut ctx = Context::new();
        let builtin = ctx.builtin();
        let i32_ty = ctx.register_type(builtin.clone(), IntegerType::I32);
        let si32_ty = ctx.register_type(builtin, IntegerType::SI32);

        let a = ctx.integer_attr(42, i32_ty.clone());
        let b = ctx.integer_attr(42, i32_ty.clone());
        let c = ctx.integer_attr(43, i32_ty);
        let d = ctx.integer_attr(42, si32_ty);

        assert!(a == b);
        assert!(a != c);
        assert!(a != d);
        assert_eq!(a.read().display(), "42 : i32");
        assert_eq!(d.read().display(), "42 : si32");

        let attr = a.read();
        let data = attr.data_ref::<IntegerAttr>().expect("integer attr");
        assert_eq!(data.value, 42);
    }

    #[test]
    fn float_attr_uses_bits_for_identity() {
        let mut ctx = Context::new();
        let builtin = ctx.builtin();
        let f32_ty = ctx.register_type(builtin, F32Type::new());

        let a = ctx.float_attr(1.5, f32_ty.clone());
        let b = ctx.float_attr(1.5, f32_ty.clone());
        let c = ctx.float_attr(2.5, f32_ty);

        assert!(a == b);
        assert!(a != c);
        assert_eq!(a.read().display(), "1.5 : f32");
    }

    #[test]
    fn composite_attrs_print() {
        let mut ctx = Context::new();
        let builtin = ctx.builtin();
        let i32_ty = ctx.register_type(builtin, IntegerType::I32);

        let s = ctx.string_attr("hi");
        let ty = ctx.type_attr(i32_ty);
        assert_eq!(s.read().display(), "\"hi\"");
        assert_eq!(ty.read().display(), "i32");

        let unit = ctx.unit_attr();
        let flag = ctx.bool_attr(true);
        let arr = ctx.array_attr(vec![unit.clone(), flag.clone()]);
        assert_eq!(arr.read().display(), "[unit, true]");

        let mut map = BTreeMap::new();
        map.insert("flag".to_string(), flag);
        map.insert("unit".to_string(), unit);
        let dict = ctx.dictionary_attr(map);
        assert_eq!(dict.read().display(), "{flag = true, unit = unit}");
    }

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
}

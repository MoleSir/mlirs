use crate::{
    Ref,
    ir::{Dialect, Type},
};
use std::any::Any;

pub struct Attribute {
    dialect: Ref<Dialect>,
    data: Box<dyn AttrData>,
}

/// Structural equality used by the interning table in `Context::intern_attr`.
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

#[cfg(test)]
mod tests {
    use crate::ir::{Context, F32Type, IntegerAttr, IntegerType};
    use std::collections::BTreeMap;

    #[test]
    fn unit_attr_is_interned() {
        let mut ctx = Context::new();
        let a = ctx.attr_unit();
        let b = ctx.attr_unit();
        assert!(a == b);
        assert_eq!(a.read().display(), "unit");
    }

    #[test]
    fn bool_attrs_are_distinct() {
        let mut ctx = Context::new();
        let t = ctx.attr_bool(true);
        let f = ctx.attr_bool(false);
        assert!(t != f);
        assert_eq!(t.read().display(), "true");
        assert_eq!(f.read().display(), "false");
    }

    #[test]
    fn integer_attr_includes_value_and_type() {
        let mut ctx = Context::new();
        let builtin = ctx.builtin();
        let i32_ty = ctx.intern_type(builtin.clone(), IntegerType::I32);
        let si32_ty = ctx.intern_type(builtin, IntegerType::SI32);

        let a = ctx.attr_integer(42, i32_ty.clone());
        let b = ctx.attr_integer(42, i32_ty.clone());
        let c = ctx.attr_integer(43, i32_ty);
        let d = ctx.attr_integer(42, si32_ty);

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
        let f32_ty = ctx.intern_type(builtin, F32Type::new());

        let a = ctx.attr_float(1.5, f32_ty.clone());
        let b = ctx.attr_float(1.5, f32_ty.clone());
        let c = ctx.attr_float(2.5, f32_ty);

        assert!(a == b);
        assert!(a != c);
        assert_eq!(a.read().display(), "1.5 : f32");
    }

    #[test]
    fn composite_attrs_print() {
        let mut ctx = Context::new();
        let builtin = ctx.builtin();
        let i32_ty = ctx.intern_type(builtin, IntegerType::I32);

        let s = ctx.attr_string("hi");
        let ty = ctx.attr_type(i32_ty);
        assert_eq!(s.read().display(), "\"hi\"");
        assert_eq!(ty.read().display(), "i32");

        let unit = ctx.attr_unit();
        let flag = ctx.attr_bool(true);
        let arr = ctx.attr_array(vec![unit.clone(), flag.clone()]);
        assert_eq!(arr.read().display(), "[unit, true]");

        let mut map = BTreeMap::new();
        map.insert("flag".to_string(), flag);
        map.insert("unit".to_string(), unit);
        let dict = ctx.attr_dictionary(map);
        assert_eq!(dict.read().display(), "{flag = true, unit = unit}");
    }
}

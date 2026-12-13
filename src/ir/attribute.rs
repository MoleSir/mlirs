use crate::{
    IntoRef, Ref,
    ir::{Context, Dialect, Type},
};
use std::any::Any;
use std::collections::BTreeMap;

// ====================================================================================== //
//               API
// ====================================================================================== //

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

// ====================================================================================== //
//               UnitAttr
// ====================================================================================== //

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

impl UnitAttr {
    pub fn new() -> Self {
        Self
    }

    pub fn get(context: &mut Context) -> Ref<Attribute> {
        let builtin = context.builtin();
        context.intern_attr(builtin, Self::new())
    }
}

// ====================================================================================== //
//               BoolAttr
// ====================================================================================== //

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BoolAttr {
    pub value: bool,
}

impl BoolAttr {
    pub const fn new(value: bool) -> Self {
        Self { value }
    }

    pub fn get(context: &mut Context, value: bool) -> Ref<Attribute> {
        let builtin = context.builtin();
        context.intern_attr(builtin, Self::new(value))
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

// ====================================================================================== //
//               IntegerAttr
// ====================================================================================== //

#[derive(Clone, PartialEq, Eq)]
pub struct IntegerAttr {
    pub value: i64,
    pub ty: Ref<Type>,
}

impl IntegerAttr {
    pub fn new(value: i64, ty: Ref<Type>) -> Self {
        Self { value, ty }
    }

    pub fn get(context: &mut Context, value: i64, ty: impl IntoRef<Type>) -> Ref<Attribute> {
        let builtin = context.builtin();
        context.intern_attr(builtin, Self::new(value, ty.into_ref()))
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

// ====================================================================================== //
//               FloatAttr
// ====================================================================================== //

#[derive(Clone)]
pub struct FloatAttr {
    pub value: f64,
    pub ty: Ref<Type>,
}

impl FloatAttr {
    pub fn new(value: f64, ty: Ref<Type>) -> Self {
        Self { value, ty }
    }

    pub fn get(context: &mut Context, value: f64, ty: impl IntoRef<Type>) -> Ref<Attribute> {
        let builtin = context.builtin();
        context.intern_attr(builtin, Self::new(value, ty.into_ref()))
    }
}

fn format_float_literal(value: f64) -> String {
    let mut text = format!("{value:?}");
    if !value.is_finite() {
        return text;
    }
    if let Some(index) = text.find(['e', 'E']) {
        if !text[..index].contains('.') {
            text.insert_str(index, ".0");
        }
    } else if !text.contains('.') {
        text.push_str(".0");
    }
    text
}

impl AttrData for FloatAttr {
    fn display(&self) -> String {
        format!("{} : {}", format_float_literal(self.value), self.ty.read().display())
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

// ====================================================================================== //
//               StringAttr
// ====================================================================================== //

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct StringAttr {
    pub value: String,
}

impl StringAttr {
    pub fn new(value: impl Into<String>) -> Self {
        Self { value: value.into() }
    }

    pub fn get(context: &mut Context, value: impl Into<String>) -> Ref<Attribute> {
        let builtin = context.builtin();
        context.intern_attr(builtin, Self::new(value))
    }
}

impl AttrData for StringAttr {
    fn display(&self) -> String {
        format!("{:?}", self.value)
    }

    fn eq(&self, other: &dyn AttrData) -> bool {
        (other as &dyn Any).downcast_ref::<Self>().is_some_and(|o| self.value == o.value)
    }
}

// ====================================================================================== //
//               FlatSymbolRefAttr
// ====================================================================================== //

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct FlatSymbolRefAttr {
    pub value: String,
}

impl FlatSymbolRefAttr {
    pub fn new(value: impl Into<String>) -> Self {
        Self { value: value.into() }
    }

    pub fn get(context: &mut Context, value: impl Into<String>) -> Ref<Attribute> {
        let builtin = context.builtin();
        context.intern_attr(builtin, Self::new(value))
    }
}

impl AttrData for FlatSymbolRefAttr {
    fn display(&self) -> String {
        format!("@{}", self.value)
    }

    fn eq(&self, other: &dyn AttrData) -> bool {
        (other as &dyn Any).downcast_ref::<Self>().is_some_and(|o| self.value == o.value)
    }
}

// ====================================================================================== //
//               TypeAttr
// ====================================================================================== //

#[derive(Clone, PartialEq, Eq)]
pub struct TypeAttr {
    pub ty: Ref<Type>,
}

impl TypeAttr {
    pub fn new(ty: Ref<Type>) -> Self {
        Self { ty }
    }

    pub fn get(context: &mut Context, ty: impl IntoRef<Type>) -> Ref<Attribute> {
        let builtin = context.builtin();
        context.intern_attr(builtin, Self::new(ty.into_ref()))
    }
}

impl AttrData for TypeAttr {
    fn display(&self) -> String {
        self.ty.read().display()
    }

    fn eq(&self, other: &dyn AttrData) -> bool {
        (other as &dyn Any).downcast_ref::<Self>().is_some_and(|o| self.ty == o.ty)
    }
}

// ====================================================================================== //
//               ArrayAttr
// ====================================================================================== //

#[derive(Clone, PartialEq, Eq)]
pub struct ArrayAttr {
    pub values: Vec<Ref<Attribute>>,
}

impl ArrayAttr {
    pub fn new(values: Vec<Ref<Attribute>>) -> Self {
        Self { values }
    }

    pub fn get(context: &mut Context, values: Vec<Ref<Attribute>>) -> Ref<Attribute> {
        let builtin = context.builtin();
        context.intern_attr(builtin, Self::new(values))
    }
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

// ====================================================================================== //
//               DenseI32ArrayAttr
// ====================================================================================== //

/// Dense i32 array attribute, printed in MLIR's `array<i32: ...>` syntax.
///
/// `linalg.generic` uses this for its mandatory `operandSegmentSizes`
/// attribute; a plain `ArrayAttr` is not accepted by the MLIR parser there.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DenseI32ArrayAttr {
    pub values: Vec<i32>,
}

impl DenseI32ArrayAttr {
    pub fn new(values: Vec<i32>) -> Self {
        Self { values }
    }

    pub fn get(context: &mut Context, values: Vec<i32>) -> Ref<Attribute> {
        let builtin = context.builtin();
        context.intern_attr(builtin, Self::new(values))
    }
}

impl AttrData for DenseI32ArrayAttr {
    fn display(&self) -> String {
        let values: Vec<String> = self.values.iter().map(i32::to_string).collect();
        format!("array<i32: {}>", values.join(", "))
    }

    fn eq(&self, other: &dyn AttrData) -> bool {
        (other as &dyn Any).downcast_ref::<Self>().is_some_and(|o| self.values == o.values)
    }
}

// ====================================================================================== //
//               DictionaryAttr
// ====================================================================================== //

#[derive(Clone, PartialEq, Eq)]
pub struct DictionaryAttr {
    pub values: BTreeMap<String, Ref<Attribute>>,
}

impl DictionaryAttr {
    pub fn new(values: BTreeMap<String, Ref<Attribute>>) -> Self {
        Self { values }
    }

    pub fn get(context: &mut Context, values: BTreeMap<String, Ref<Attribute>>) -> Ref<Attribute> {
        let builtin = context.builtin();
        context.intern_attr(builtin, Self::new(values))
    }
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

// ====================================================================================== //
//               Attr api
// ====================================================================================== //

impl Context {
    pub fn attr_unit(&mut self) -> Ref<Attribute> {
        UnitAttr::get(self)
    }

    pub fn attr_bool(&mut self, value: bool) -> Ref<Attribute> {
        BoolAttr::get(self, value)
    }

    pub fn attr_integer(&mut self, value: i64, ty: impl IntoRef<Type>) -> Ref<Attribute> {
        IntegerAttr::get(self, value, ty)
    }

    pub fn attr_float(&mut self, value: f64, ty: impl IntoRef<Type>) -> Ref<Attribute> {
        FloatAttr::get(self, value, ty)
    }

    pub fn attr_string(&mut self, value: impl Into<String>) -> Ref<Attribute> {
        StringAttr::get(self, value)
    }

    pub fn attr_flat_symbol_ref(&mut self, value: impl Into<String>) -> Ref<Attribute> {
        FlatSymbolRefAttr::get(self, value)
    }

    pub fn attr_type(&mut self, ty: impl IntoRef<Type>) -> Ref<Attribute> {
        TypeAttr::get(self, ty)
    }

    pub fn attr_array(&mut self, values: Vec<Ref<Attribute>>) -> Ref<Attribute> {
        ArrayAttr::get(self, values)
    }

    pub fn attr_dense_i32_array(&mut self, values: Vec<i32>) -> Ref<Attribute> {
        DenseI32ArrayAttr::get(self, values)
    }

    pub fn attr_dictionary(&mut self, values: BTreeMap<String, Ref<Attribute>>) -> Ref<Attribute> {
        DictionaryAttr::get(self, values)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ir::{F32Type, IntegerType};

    #[test]
    fn attr_new_and_get() {
        let mut context = Context::new();
        let f32_ty = F32Type::get(&mut context);
        let i32_ty = IntegerType::get_i32(&mut context);

        let unit = UnitAttr::get(&mut context);
        assert!(unit == UnitAttr::get(&mut context));
        assert_eq!(unit.read().display(), "unit");

        let flag = BoolAttr::get(&mut context, true);
        assert!(flag == BoolAttr::get(&mut context, true));
        assert!(flag != BoolAttr::get(&mut context, false));
        assert_eq!(flag.read().display(), "true");

        let integer = IntegerAttr::get(&mut context, 42, i32_ty.clone());
        assert_eq!(integer.read().display(), "42 : i32");

        let float = FloatAttr::get(&mut context, 1.5, f32_ty);
        assert_eq!(float.read().display(), "1.5 : f32");

        let string = StringAttr::get(&mut context, "hi");
        assert_eq!(string.read().display(), "\"hi\"");

        let symbol = FlatSymbolRefAttr::get(&mut context, "f");
        assert_eq!(symbol.read().display(), "@f");

        let ty = TypeAttr::get(&mut context, i32_ty);
        assert_eq!(ty.read().display(), "i32");

        let array = ArrayAttr::get(&mut context, vec![unit, flag]);
        assert_eq!(array.read().display(), "[unit, true]");

        let mut map = BTreeMap::new();
        map.insert("i".to_string(), integer);
        let dict = DictionaryAttr::get(&mut context, map);
        assert_eq!(dict.read().display(), "{i = 42 : i32}");
    }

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

    #[test]
    fn float_attrs_print_valid_mlir_literals() {
        let mut ctx = Context::new();
        let builtin = ctx.builtin();
        let f32_ty = ctx.intern_type(builtin, F32Type::new());

        assert_eq!(ctx.attr_float(1.0, f32_ty.clone()).read().display(), "1.0 : f32");
        assert_eq!(ctx.attr_float(1.5, f32_ty.clone()).read().display(), "1.5 : f32");
        assert_eq!(ctx.attr_float(1e-5, f32_ty.clone()).read().display(), "1.0e-5 : f32");
        assert_eq!(ctx.attr_float(-2.0, f32_ty).read().display(), "-2.0 : f32");
    }

    #[test]
    fn dense_i32_array_uses_array_syntax() {
        let mut ctx = Context::new();
        let a = ctx.attr_dense_i32_array(vec![2, 1]);
        let b = ctx.attr_dense_i32_array(vec![2, 1]);
        let c = ctx.attr_dense_i32_array(vec![1, 2]);

        assert!(a == b);
        assert!(a != c);
        assert_eq!(a.read().display(), "array<i32: 2, 1>");
    }
}

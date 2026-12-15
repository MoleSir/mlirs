use crate::{
    IntoRef, Ref,
    ir::{Context, Dialect},
};
use paste::paste;
use std::any::Any;

// ====================================================================================== //
//               Api
// ====================================================================================== //

pub struct Type {
    dialect: Ref<Dialect>,
    data: Box<dyn TypeData>,
}

/// Structural equality used by the interning table in `Context::intern_type`.
///
/// Implementations must:
/// - return `false` for a different concrete Rust type;
/// - compare every field that participates in type identity;
/// - be symmetric and reflexive.
pub trait TypeData: Any + Send + Sync {
    fn display(&self) -> String;
    fn eq(&self, other: &dyn TypeData) -> bool;
}

impl Type {
    pub(crate) fn new<T: TypeData>(dialect: Ref<Dialect>, data: T) -> Self {
        Self { dialect, data: Box::new(data) }
    }

    pub fn dialect(&self) -> Ref<Dialect> {
        self.dialect.clone()
    }

    pub fn display(&self) -> String {
        self.data.display()
    }

    pub fn name(&self) -> String {
        format!("{}.{}", self.dialect.read().namespace(), self.display())
    }

    pub fn data_ref<T: TypeData>(&self) -> Option<&T> {
        (&*self.data as &dyn Any).downcast_ref()
    }

    pub fn is_type<T: TypeData>(&self) -> bool {
        self.data_ref::<T>().is_some()
    }

    pub fn eq(&self, other: &Type) -> bool {
        self.data.eq(other.data.as_ref())
    }
}

// ====================================================================================== //
//               Base Type
// ====================================================================================== //

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct F32Type;

impl F32Type {
    pub fn new() -> Self {
        Self
    }

    pub fn get(context: &mut Context) -> Ref<Type> {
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

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct F64Type;

impl F64Type {
    pub fn new() -> Self {
        Self
    }

    pub fn get(context: &mut Context) -> Ref<Type> {
        let builtin = context.builtin();
        context.intern_type(builtin, F64Type)
    }
}

impl TypeData for F64Type {
    fn display(&self) -> String {
        "f64".to_string()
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

macro_rules! define_integer_type {
    ($func:ident, $data:ident, $sig:expr, $bits:expr) => {
        paste! {
            pub const $data: Self = Self::new($sig, $bits);
            pub fn [<get_ $func>](context: &mut Context) -> Ref<Type> {
                Self::get_data(context, Self::$data)
            }
        }
    };
}

impl IntegerType {
    define_integer_type!(i1, I1, Signedness::Signless, 1);
    define_integer_type!(i8, I8, Signedness::Signless, 8);
    define_integer_type!(i16, I16, Signedness::Signless, 16);
    define_integer_type!(i32, I32, Signedness::Signless, 32);
    define_integer_type!(i64, I64, Signedness::Signless, 64);

    define_integer_type!(si1, SI1, Signedness::Signed, 1);
    define_integer_type!(si8, SI8, Signedness::Signed, 8);
    define_integer_type!(si16, SI16, Signedness::Signed, 16);
    define_integer_type!(si32, SI32, Signedness::Signed, 32);
    define_integer_type!(si64, SI64, Signedness::Signed, 64);

    define_integer_type!(ui1, UI1, Signedness::Unsigned, 1);
    define_integer_type!(ui8, UI8, Signedness::Unsigned, 8);
    define_integer_type!(ui16, UI16, Signedness::Unsigned, 16);
    define_integer_type!(ui32, UI32, Signedness::Unsigned, 32);
    define_integer_type!(ui64, UI64, Signedness::Unsigned, 64);
}

impl IntegerType {
    pub fn get(context: &mut Context, signedness: Signedness, bits: u32) -> Ref<Type> {
        let data = Self::new(signedness, bits);
        let builtin = context.builtin();
        context.intern_type(builtin, data)
    }

    pub fn get_signless(context: &mut Context, bits: u32) -> Ref<Type> {
        Self::get(context, Signedness::Signless, bits)
    }

    pub fn get_signed(context: &mut Context, bits: u32) -> Ref<Type> {
        Self::get(context, Signedness::Signed, bits)
    }

    pub fn get_unsigned(context: &mut Context, bits: u32) -> Ref<Type> {
        Self::get(context, Signedness::Unsigned, bits)
    }

    pub fn get_data(context: &mut Context, data: Self) -> Ref<Type> {
        let builtin = context.builtin();
        context.intern_type(builtin, data)
    }
}

impl IntegerType {
    pub const fn new(signedness: Signedness, bits: u32) -> Self {
        Self { bits, signedness }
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

// ====================================================================================== //
//               IndexType
// ====================================================================================== //

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct IndexType;

impl IndexType {
    pub fn new() -> Self {
        Self
    }

    pub fn get(context: &mut Context) -> Ref<Type> {
        let builtin = context.builtin();
        context.intern_type(builtin, Self::new())
    }
}

impl TypeData for IndexType {
    fn display(&self) -> String {
        "index".to_string()
    }

    fn eq(&self, other: &dyn TypeData) -> bool {
        (other as &dyn Any).downcast_ref::<Self>().is_some()
    }
}

// ====================================================================================== //
//               FunctionType
// ====================================================================================== //

pub struct FunctionType {
    pub inputs: Vec<Ref<Type>>,
    pub outputs: Vec<Ref<Type>>,
}

impl FunctionType {
    pub fn new(inputs: impl Into<Vec<Ref<Type>>>, outputs: impl Into<Vec<Ref<Type>>>) -> Self {
        Self { inputs: inputs.into(), outputs: outputs.into() }
    }

    pub fn get<I, O>(context: &mut Context, inputs: I, outputs: O) -> Ref<Type>
    where
        I: IntoIterator,
        I::Item: IntoRef<Type>,
        O: IntoIterator,
        O::Item: IntoRef<Type>,
    {
        let inputs: Vec<Ref<Type>> = inputs.into_iter().map(|ty| ty.into_ref()).collect();
        let outputs: Vec<Ref<Type>> = outputs.into_iter().map(|ty| ty.into_ref()).collect();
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

// ====================================================================================== //
//               Shape
// ====================================================================================== //

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Dim {
    Dynamic,
    Value(usize),
}

impl Dim {
    pub fn is_dynamic(&self) -> bool {
        matches!(self, Self::Dynamic)
    }

    pub fn value(&self) -> Option<usize> {
        match self {
            Self::Dynamic => None,
            Self::Value(value) => Some(*value),
        }
    }
}

impl std::fmt::Display for Dim {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Dynamic => formatter.write_str("?"),
            Self::Value(value) => write!(formatter, "{value}"),
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Shape(pub Vec<Dim>);

impl From<()> for Shape {
    fn from(_: ()) -> Self {
        Self(vec![])
    }
}

impl<const N: usize> From<[usize; N]> for Shape {
    fn from(value: [usize; N]) -> Self {
        Self(value.into_iter().map(Dim::Value).collect())
    }
}

impl From<Vec<usize>> for Shape {
    fn from(value: Vec<usize>) -> Self {
        Self(value.into_iter().map(Dim::Value).collect())
    }
}

impl From<Vec<Dim>> for Shape {
    fn from(value: Vec<Dim>) -> Self {
        Self(value)
    }
}

macro_rules! impl_shape_from_tuple {
    ($($T:ident $v:ident),+) => {
        impl<$($T),+> From<($($T,)+)> for Shape
        where
            $($T: Into<Dim>,)+
        {
            fn from(value: ($($T,)+)) -> Self {
                let ($($v,)+) = value;
                Self(vec![$($v.into(),)+])
            }
        }
    };
}

impl From<usize> for Dim {
    fn from(value: usize) -> Self {
        Self::Value(value)
    }
}

impl From<()> for Dim {
    fn from(_: ()) -> Self {
        Self::Dynamic
    }
}

impl_shape_from_tuple!(A a);
impl_shape_from_tuple!(A a, B b);
impl_shape_from_tuple!(A a, B b, C c);
impl_shape_from_tuple!(A a, B b, C c, D d);
impl_shape_from_tuple!(A a, B b, C c, D d, E e);
impl_shape_from_tuple!(A a, B b, C c, D d, E e, F f);
impl_shape_from_tuple!(A a, B b, C c, D d, E e, F f, G g);
impl_shape_from_tuple!(A a, B b, C c, D d, E e, F f, G g, H h);
impl_shape_from_tuple!(A a, B b, C c, D d, E e, F f, G g, H h, I i);
impl_shape_from_tuple!(A a, B b, C c, D d, E e, F f, G g, H h, I i, J j);
impl_shape_from_tuple!(A a, B b, C c, D d, E e, F f, G g, H h, I i, J j, K k);
impl_shape_from_tuple!(A a, B b, C c, D d, E e, F f, G g, H h, I i, J j, K k, L l);

// ====================================================================================== //
//               TensorType
// ====================================================================================== //

#[derive(Clone)]
pub struct TensorType {
    pub element: Ref<Type>,
    pub shape: Shape,
}

impl TensorType {
    pub fn new(element: Ref<Type>, shape: impl Into<Shape>) -> Self {
        Self { element, shape: shape.into() }
    }

    pub fn get(context: &mut Context, element: impl IntoRef<Type>, shape: impl Into<Shape>) -> Ref<Type> {
        let builtin = context.builtin();
        context.intern_type(builtin, Self::new(element.into_ref(), shape))
    }

    pub fn rank(&self) -> usize {
        self.shape.0.len()
    }
}

impl TypeData for TensorType {
    fn display(&self) -> String {
        format_shaped_type("tensor", &self.element, &self.shape.0)
    }

    fn eq(&self, other: &dyn TypeData) -> bool {
        (other as &dyn Any)
            .downcast_ref::<Self>()
            .is_some_and(|other| self.element == other.element && self.shape == other.shape)
    }
}

// ====================================================================================== //
//               MemRef
// ====================================================================================== //

#[derive(Clone)]
pub struct MemRefType {
    pub element: Ref<Type>,
    pub shape: Shape,
}

impl MemRefType {
    pub fn new(element: Ref<Type>, shape: impl Into<Shape>) -> Self {
        Self { element, shape: shape.into() }
    }

    pub fn get(context: &mut Context, element: impl IntoRef<Type>, shape: impl Into<Shape>) -> Ref<Type> {
        let builtin = context.builtin();
        context.intern_type(builtin, Self::new(element.into_ref(), shape))
    }

    pub fn rank(&self) -> usize {
        self.shape.0.len()
    }
}

impl TypeData for MemRefType {
    fn display(&self) -> String {
        format_shaped_type("memref", &self.element, &self.shape.0)
    }

    fn eq(&self, other: &dyn TypeData) -> bool {
        (other as &dyn Any)
            .downcast_ref::<Self>()
            .is_some_and(|other| self.element == other.element && self.shape == other.shape)
    }
}

fn format_shaped_type(name: &str, element: &Ref<Type>, shape: &[Dim]) -> String {
    let mut inner = String::new();
    for dim in shape {
        inner.push_str(&dim.to_string());
        inner.push('x');
    }
    inner.push_str(&element.read().display());
    format!("{name}<{inner}>")
}

// ====================================================================================== //
//               Type api
// ====================================================================================== //

macro_rules! impl_context_integer_types {
    ($($name:ident => $getter:ident),+ $(,)?) => {
        impl Context {
            $(
                pub fn $name(&mut self) -> Ref<Type> {
                    IntegerType::$getter(self)
                }
            )+
        }
    };
}

impl_context_integer_types!(
    type_i1 => get_i1,
    type_i8 => get_i8,
    type_i16 => get_i16,
    type_i32 => get_i32,
    type_i64 => get_i64,
    type_si1 => get_si1,
    type_si8 => get_si8,
    type_si16 => get_si16,
    type_si32 => get_si32,
    type_si64 => get_si64,
    type_ui1 => get_ui1,
    type_ui8 => get_ui8,
    type_ui16 => get_ui16,
    type_ui32 => get_ui32,
    type_ui64 => get_ui64,
);

impl Context {
    pub fn type_f32(&mut self) -> Ref<Type> {
        F32Type::get(self)
    }

    pub fn type_f64(&mut self) -> Ref<Type> {
        F64Type::get(self)
    }

    pub fn type_index(&mut self) -> Ref<Type> {
        IndexType::get(self)
    }

    pub fn type_integer(&mut self, signedness: Signedness, bits: u32) -> Ref<Type> {
        IntegerType::get(self, signedness, bits)
    }

    pub fn type_function<I, O>(&mut self, inputs: I, outputs: O) -> Ref<Type>
    where
        I: IntoIterator,
        I::Item: IntoRef<Type>,
        O: IntoIterator,
        O::Item: IntoRef<Type>,
    {
        FunctionType::get(self, inputs, outputs)
    }

    pub fn type_tensor(&mut self, element: impl IntoRef<Type>, shape: impl Into<Shape>) -> Ref<Type> {
        TensorType::get(self, element, shape)
    }

    pub fn type_memref(&mut self, element: impl IntoRef<Type>, shape: impl Into<Shape>) -> Ref<Type> {
        MemRefType::get(self, element, shape)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ir::Context;

    #[test]
    fn shaped_types_display_and_intern() {
        let mut context = Context::new();
        let f32_ty = F32Type::get(&mut context);

        let tensor_a = TensorType::get(&mut context, f32_ty.clone(), (2, ()));
        let tensor_b = TensorType::get(&mut context, f32_ty.clone(), (2, ()));
        let tensor_c = TensorType::get(&mut context, f32_ty.clone(), (2, 3));

        assert!(tensor_a == tensor_b);
        assert!(tensor_a != tensor_c);
        assert_eq!(tensor_a.read().display(), "tensor<2x?xf32>");

        let memref = MemRefType::get(&mut context, f32_ty, ((), 4));
        assert_eq!(memref.read().display(), "memref<?x4xf32>");
    }

    #[test]
    fn rank_zero_and_index_types() {
        let mut context = Context::new();
        let f32_ty = F32Type::get(&mut context);

        let tensor = TensorType::get(&mut context, f32_ty.clone(), ());
        assert_eq!(tensor.read().display(), "tensor<f32>");

        let memref = MemRefType::get(&mut context, f32_ty, ());
        assert_eq!(memref.read().display(), "memref<f32>");

        assert_eq!(IndexType::get(&mut context).read().display(), "index");
    }

    #[test]
    fn context_type_helpers() {
        let mut context = Context::new();

        assert_eq!(context.type_f32().read().display(), "f32");
        assert_eq!(context.type_f64().read().display(), "f64");
        assert_eq!(context.type_index().read().display(), "index");
        assert_eq!(context.type_i32().read().display(), "i32");
        assert_eq!(context.type_integer(Signedness::Signed, 8).read().display(), "si8");

        let i32_ty = context.type_i32();
        let tensor = context.type_tensor(i32_ty.clone(), (2, 3));
        assert_eq!(tensor.read().display(), "tensor<2x3xi32>");

        let memref = context.type_memref(i32_ty.clone(), ((), 4));
        assert_eq!(memref.read().display(), "memref<?x4xi32>");

        let function = context.type_function([i32_ty], [tensor]);
        assert_eq!(function.read().display(), "(i32) -> (tensor<2x3xi32>)");
    }

    #[test]
    fn same_type_params_are_interned() {
        let mut ctx = Context::new();
        let builtin = ctx.dialect("builtin").unwrap();

        let i32a = ctx.intern_type(builtin.clone(), IntegerType::I32);
        let i32b = ctx.intern_type(builtin.clone(), IntegerType::I32);
        let i64 = ctx.intern_type(builtin.clone(), IntegerType::I64);
        let f32 = ctx.intern_type(builtin, F32Type::new());

        assert!(i32a == i32b);
        assert!(i32a != i64);
        assert!(f32 != i32a);
        assert_eq!(i32a.read().name(), "builtin.i32");
    }

    #[test]
    fn integer_signedness_is_part_of_identity() {
        let mut ctx = Context::new();
        let builtin = ctx.dialect("builtin").unwrap();

        let i32 = ctx.intern_type(builtin.clone(), IntegerType::I32);
        let si32 = ctx.intern_type(builtin.clone(), IntegerType::SI32);
        let ui32 = ctx.intern_type(builtin, IntegerType::UI32);

        assert!(i32 != si32);
        assert!(i32 != ui32);
        assert!(si32 != ui32);
        assert_eq!(i32.read().name(), "builtin.i32");
        assert_eq!(si32.read().name(), "builtin.si32");
        assert_eq!(ui32.read().name(), "builtin.ui32");
    }

    #[test]
    fn typed_payload_can_be_recovered() {
        let mut ctx = Context::new();
        let builtin = ctx.dialect("builtin").unwrap();
        let i13 = ctx.intern_type(builtin.clone(), IntegerType::new_signed(13));

        let ty = i13.read();
        assert!(ty.dialect() == builtin);
        let data = ty.data_ref::<IntegerType>().expect("payload type");
        assert_eq!(data.bits, 13);
        assert_eq!(data.signedness, Signedness::Signed);
    }
}

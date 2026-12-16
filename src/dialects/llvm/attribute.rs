use crate::{
    Ref,
    dialects::llvm::LlvmDialect,
    ir::{AttrData, Attribute, Context},
};
use std::{any::Any, ops::BitOr};

// ====================================================================================== //
//               Overflow Flags
// ====================================================================================== //

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct OverflowFlags(u8);

impl OverflowFlags {
    pub const NONE: Self = Self(0);
    pub const NUW: Self = Self(1 << 0);
    pub const NSW: Self = Self(1 << 1);

    pub const fn is_none(self) -> bool {
        self.0 == 0
    }

    pub const fn contains(self, other: Self) -> bool {
        self.0 & other.0 == other.0
    }

    pub const fn union(self, other: Self) -> Self {
        Self(self.0 | other.0)
    }

    pub fn get(context: &mut Context, flags: Self) -> Ref<Attribute> {
        let dialect = LlvmDialect::dialect(context);
        context.intern_attr(dialect, flags)
    }
}

impl BitOr for OverflowFlags {
    type Output = Self;

    fn bitor(self, rhs: Self) -> Self {
        self.union(rhs)
    }
}

impl AttrData for OverflowFlags {
    fn display(&self) -> String {
        if self.is_none() {
            return "#llvm.overflow<none>".to_string();
        }

        let mut flags = Vec::new();
        if self.contains(Self::NUW) {
            flags.push("nuw");
        }
        if self.contains(Self::NSW) {
            flags.push("nsw");
        }
        format!("#llvm.overflow<{}>", flags.join(", "))
    }

    fn eq(&self, other: &dyn AttrData) -> bool {
        (other as &dyn Any).downcast_ref::<Self>().is_some_and(|other| self == other)
    }
}

// ====================================================================================== //
//               FastMath Flags
// ====================================================================================== //

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct FastMathFlags(u8);

impl FastMathFlags {
    pub const NONE: Self = Self(0);
    pub const NNAN: Self = Self(1 << 0);
    pub const NINF: Self = Self(1 << 1);
    pub const NSZ: Self = Self(1 << 2);
    pub const ARCP: Self = Self(1 << 3);
    pub const CONTRACT: Self = Self(1 << 4);
    pub const AFN: Self = Self(1 << 5);
    pub const REASSOC: Self = Self(1 << 6);
    pub const FAST: Self = Self(0x7f);

    pub const fn is_none(self) -> bool {
        self.0 == 0
    }

    pub const fn is_fast(self) -> bool {
        self.0 == Self::FAST.0
    }

    pub const fn contains(self, other: Self) -> bool {
        self.0 & other.0 == other.0
    }

    pub const fn union(self, other: Self) -> Self {
        Self(self.0 | other.0)
    }

    pub fn get(context: &mut Context, flags: Self) -> Ref<Attribute> {
        let dialect = LlvmDialect::dialect(context);
        context.intern_attr(dialect, flags)
    }
}

impl BitOr for FastMathFlags {
    type Output = Self;

    fn bitor(self, rhs: Self) -> Self {
        self.union(rhs)
    }
}

impl AttrData for FastMathFlags {
    fn display(&self) -> String {
        if self.is_none() {
            return "#llvm.fastmath<none>".to_string();
        }
        if self.is_fast() {
            return "#llvm.fastmath<fast>".to_string();
        }

        let flags = [
            (Self::NNAN, "nnan"),
            (Self::NINF, "ninf"),
            (Self::NSZ, "nsz"),
            (Self::ARCP, "arcp"),
            (Self::CONTRACT, "contract"),
            (Self::AFN, "afn"),
            (Self::REASSOC, "reassoc"),
        ];
        let names: Vec<&str> = flags.iter().filter(|(flag, _)| self.contains(*flag)).map(|(_, name)| *name).collect();
        format!("#llvm.fastmath<{}>", names.join(", "))
    }

    fn eq(&self, other: &dyn AttrData) -> bool {
        (other as &dyn Any).downcast_ref::<Self>().is_some_and(|other| self == other)
    }
}

// ====================================================================================== //
//               ICmp Predicate
// ====================================================================================== //

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ICmpPredicate {
    Eq,
    Ne,
    Slt,
    Sle,
    Sgt,
    Sge,
    Ult,
    Ule,
    Ugt,
    Uge,
}

impl ICmpPredicate {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Eq => "eq",
            Self::Ne => "ne",
            Self::Slt => "slt",
            Self::Sle => "sle",
            Self::Sgt => "sgt",
            Self::Sge => "sge",
            Self::Ult => "ult",
            Self::Ule => "ule",
            Self::Ugt => "ugt",
            Self::Uge => "uge",
        }
    }

    pub fn from_str(value: &str) -> Option<Self> {
        Some(match value {
            "eq" => Self::Eq,
            "ne" => Self::Ne,
            "slt" => Self::Slt,
            "sle" => Self::Sle,
            "sgt" => Self::Sgt,
            "sge" => Self::Sge,
            "ult" => Self::Ult,
            "ule" => Self::Ule,
            "ugt" => Self::Ugt,
            "uge" => Self::Uge,
            _ => return None,
        })
    }
}

// ====================================================================================== //
//               FCmp Predicate
// ====================================================================================== //

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FCmpPredicate {
    False,
    Oeq,
    Ogt,
    Oge,
    Olt,
    Ole,
    One,
    Ord,
    Ueq,
    Ugt,
    Uge,
    Ult,
    Ule,
    Une,
    Uno,
    True,
}

impl FCmpPredicate {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::False => "false",
            Self::Oeq => "oeq",
            Self::Ogt => "ogt",
            Self::Oge => "oge",
            Self::Olt => "olt",
            Self::Ole => "ole",
            Self::One => "one",
            Self::Ord => "ord",
            Self::Ueq => "ueq",
            Self::Ugt => "ugt",
            Self::Uge => "uge",
            Self::Ult => "ult",
            Self::Ule => "ule",
            Self::Une => "une",
            Self::Uno => "uno",
            Self::True => "true",
        }
    }

    pub fn from_str(value: &str) -> Option<Self> {
        Some(match value {
            "false" => Self::False,
            "oeq" => Self::Oeq,
            "ogt" => Self::Ogt,
            "oge" => Self::Oge,
            "olt" => Self::Olt,
            "ole" => Self::Ole,
            "one" => Self::One,
            "ord" => Self::Ord,
            "ueq" => Self::Ueq,
            "ugt" => Self::Ugt,
            "uge" => Self::Uge,
            "ult" => Self::Ult,
            "ule" => Self::Ule,
            "une" => Self::Une,
            "uno" => Self::Uno,
            "true" => Self::True,
            _ => return None,
        })
    }
}

// ====================================================================================== //
//               Atomic Ordering
// ====================================================================================== //

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AtomicOrdering {
    Unordered,
    Monotonic,
    Acquire,
    Release,
    AcqRel,
    SeqCst,
}

impl AtomicOrdering {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Unordered => "unordered",
            Self::Monotonic => "monotonic",
            Self::Acquire => "acquire",
            Self::Release => "release",
            Self::AcqRel => "acq_rel",
            Self::SeqCst => "seq_cst",
        }
    }

    pub fn from_str(value: &str) -> Option<Self> {
        Some(match value {
            "unordered" => Self::Unordered,
            "monotonic" => Self::Monotonic,
            "acquire" => Self::Acquire,
            "release" => Self::Release,
            "acq_rel" => Self::AcqRel,
            "seq_cst" => Self::SeqCst,
            _ => return None,
        })
    }

    pub fn get(context: &mut Context, ordering: Self) -> Ref<Attribute> {
        let dialect = LlvmDialect::dialect(context);
        context.intern_attr(dialect, ordering)
    }
}

impl AttrData for AtomicOrdering {
    fn display(&self) -> String {
        format!("#llvm.ordering<{}>", self.as_str())
    }

    fn eq(&self, other: &dyn AttrData) -> bool {
        (other as &dyn Any).downcast_ref::<Self>().is_some_and(|other| self == other)
    }
}

// ====================================================================================== //
//               Atomic Bin Op
// ====================================================================================== //

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AtomicBinOp {
    Xchg,
    Add,
    Sub,
    And,
    Nand,
    Or,
    Xor,
    Max,
    Min,
    Umax,
    Umin,
}

impl AtomicBinOp {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Xchg => "xchg",
            Self::Add => "add",
            Self::Sub => "sub",
            Self::And => "and",
            Self::Nand => "nand",
            Self::Or => "or",
            Self::Xor => "xor",
            Self::Max => "max",
            Self::Min => "min",
            Self::Umax => "umax",
            Self::Umin => "umin",
        }
    }

    pub fn from_str(value: &str) -> Option<Self> {
        Some(match value {
            "xchg" => Self::Xchg,
            "add" => Self::Add,
            "sub" => Self::Sub,
            "and" => Self::And,
            "nand" => Self::Nand,
            "or" => Self::Or,
            "xor" => Self::Xor,
            "max" => Self::Max,
            "min" => Self::Min,
            "umax" => Self::Umax,
            "umin" => Self::Umin,
            _ => return None,
        })
    }

    pub fn get(context: &mut Context, binop: Self) -> Ref<Attribute> {
        let dialect = LlvmDialect::dialect(context);
        context.intern_attr(dialect, binop)
    }
}

impl AttrData for AtomicBinOp {
    fn display(&self) -> String {
        format!("#llvm.atomic_binop<{}>", self.as_str())
    }

    fn eq(&self, other: &dyn AttrData) -> bool {
        (other as &dyn Any).downcast_ref::<Self>().is_some_and(|other| self == other)
    }
}

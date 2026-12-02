use std::any::Any;

pub struct Location {
    data: Box<dyn LocationData>,
}

/// Structural equality used by the interning table in `Context::intern_location`.
///
/// Implementations must:
/// - return `false` for a different concrete Rust type;
/// - compare every field that participates in location identity;
/// - be symmetric and reflexive.
pub trait LocationData: Any + Send + Sync {
    fn display(&self) -> String;
    fn eq(&self, other: &dyn LocationData) -> bool;
}

impl Location {
    pub(crate) fn new<T: LocationData>(data: T) -> Self {
        Self { data: Box::new(data) }
    }

    pub fn display(&self) -> String {
        self.data.display()
    }

    pub fn data_ref<T: LocationData>(&self) -> Option<&T> {
        (&*self.data as &dyn Any).downcast_ref()
    }
}

#[cfg(test)]
mod tests {
    use crate::ir::Context;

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

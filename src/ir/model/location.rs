use crate::{Own, Ref, ir::Context};
use std::any::Any;

pub struct Location {
    data: Box<dyn LocationData>,
}

/// Structural equality used by the interning table in `Context::register_location`.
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

impl Context {
    pub fn register_location<T: LocationData>(&mut self, data: T) -> Ref<Location> {
        for loc in &self.locations {
            let loc_guard = loc.read();
            if data.eq(loc_guard.data.as_ref()) {
                return loc.downgrade();
            }
        }

        let loc = Own::new(Location::new(data));
        let ret = loc.downgrade();
        self.locations.push(loc);
        ret
    }
}

use parking_lot::{ArcRwLockReadGuard, ArcRwLockWriteGuard, RawRwLock, RwLock};
use std::{
    hash::{Hash, Hasher},
    sync::{Arc, Weak},
};

pub type ReadGuard<T> = ArcRwLockReadGuard<RawRwLock, T>;
pub type WriteGuard<T> = ArcRwLockWriteGuard<RawRwLock, T>;

#[derive(Debug)]
pub struct Own<T>(Arc<RwLock<T>>);

#[derive(Debug)]
pub struct Ref<T>(Weak<RwLock<T>>);

impl<T> Own<T> {
    pub fn new(val: T) -> Self {
        Self(Arc::new(RwLock::new(val)))
    }

    pub fn downgrade(&self) -> Ref<T> {
        Ref(Arc::downgrade(&self.0))
    }

    pub fn read(&self) -> ReadGuard<T> {
        self.0.read_arc()
    }

    pub fn write(&self) -> WriteGuard<T> {
        self.0.write_arc()
    }
}

impl<T> Ref<T> {
    pub fn try_read(&self) -> Option<ReadGuard<T>> {
        self.0.upgrade().map(|arc| arc.read_arc())
    }

    pub fn try_write(&self) -> Option<WriteGuard<T>> {
        self.0.upgrade().map(|arc| arc.write_arc())
    }

    pub fn read(&self) -> ReadGuard<T> {
        self.try_read().expect("Referenced object has been dropped")
    }

    pub fn write(&self) -> WriteGuard<T> {
        self.try_write().expect("Referenced object has been dropped")
    }
}

pub trait IntoRef<T> {
    fn into_ref(self) -> Ref<T>;
}

impl<T> IntoRef<T> for Ref<T> {
    fn into_ref(self) -> Ref<T> {
        self
    }
}

impl<T> IntoRef<T> for &Ref<T> {
    fn into_ref(self) -> Ref<T> {
        self.clone()
    }
}

impl<T> From<&Ref<T>> for Ref<T> {
    fn from(value: &Ref<T>) -> Self {
        value.clone()
    }
}

impl<T: Sized> PartialEq for Ref<T> {
    fn eq(&self, other: &Self) -> bool {
        std::ptr::eq(self.0.as_ptr(), other.0.as_ptr())
    }
}

impl<T: Sized> Eq for Ref<T> {}

impl<T: Sized> Hash for Ref<T> {
    fn hash<H: Hasher>(&self, state: &mut H) {
        self.0.as_ptr().hash(state);
    }
}

impl<T> Clone for Own<T> {
    fn clone(&self) -> Self {
        Self(Arc::clone(&self.0))
    }
}

impl<T> Clone for Ref<T> {
    fn clone(&self) -> Self {
        Self(Weak::clone(&self.0))
    }
}

#[cfg(test)]
mod tests {
    use super::{Own, Ref};

    struct Node {
        name: String,
        target: Option<Ref<Node>>,
    }

    struct Context {
        nodes: Vec<Own<Node>>,
    }

    impl Context {
        fn create_node(&mut self, name: &str) -> Ref<Node> {
            let own = Own::new(Node { name: name.to_string(), target: None });
            let weak_ref = own.downgrade();
            self.nodes.push(own);
            weak_ref
        }
    }

    #[test]
    fn test_own_ref_1() {
        let mut ctx = Context { nodes: Vec::new() };

        let a = ctx.create_node("Node A");
        let b = ctx.create_node("Node B");

        a.write().target = Some(b.clone());
        println!("{}", a.read().name);
        println!("{}", a.read().target.as_ref().unwrap().read().name);
    }
}

use crate::{
    Own, Ref,
    ir::{Context, Type},
};
use std::{any::Any, sync::Arc};

pub struct Dialect {
    pub types: Vec<Ref<Type>>,
    pub define: Arc<dyn DialectDefine>,
}

pub trait DialectDefine: Any + Send + Sync {
    fn namespace(&self) -> &'static str;
    fn register_types(&self, dialect: Ref<Dialect>, context: &mut Context);
    fn register_opdefines(&self, dialect: Ref<Dialect>, context: &mut Context);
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

impl Context {
    pub fn register_dialect<D: DialectDefine>(&mut self, define: D) -> Ref<Dialect> {
        let namespace = define.namespace();
        if let Some(existing) = self.dialects.get(namespace) {
            // namespace 唯一；重复注册视为幂等，返回已有实例。
            return existing.downgrade();
        }

        let define: Arc<dyn DialectDefine> = Arc::new(define);
        let dialect = Own::new(Dialect::new(Arc::clone(&define)));
        let ret = dialect.downgrade();
        self.dialects.insert(namespace.to_string(), dialect);

        // 这里没有持有 Dialect 的 guard，define 仍是本地句柄。
        define.register_types(ret.clone(), self);
        define.register_opdefines(ret.clone(), self);
        ret
    }

    pub fn dialect(&self, name: &str) -> Option<Ref<Dialect>> {
        self.dialects.get(name).map(|d| d.downgrade())
    }
}

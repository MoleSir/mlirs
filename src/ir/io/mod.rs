pub mod read;
#[cfg(test)]
mod tests;
pub mod write;

#[derive(Debug, Default, PartialEq, Eq)]
pub struct Module<'a> {
    pub operations: Vec<Operation<'a>>,
}

#[derive(Debug, Default, PartialEq, Eq)]
pub struct Operation<'a> {
    /// `%0 =`, `%0:2 =`, `%0, %1 =`, or empty.
    pub results: Vec<ResultBinding<'a>>,
    /// Quoted operation name, without the quotes: `builtin.module`.
    pub name: &'a str,
    pub operands: Vec<&'a str>,
    pub successors: Vec<&'a str>,
    /// Raw `<{...}>` block from the generic form, if present.
    pub properties: Option<&'a str>,
    pub regions: Vec<Region<'a>>,
    pub attributes: Vec<NamedAttribute<'a>>,
    pub input_types: Vec<&'a str>,
    pub result_types: Vec<&'a str>,
    /// Raw `loc(...)` token, if present.
    pub location: Option<&'a str>,
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct ResultBinding<'a> {
    /// `%name`, without a `#result` suffix.
    pub name: &'a str,
    /// `%name` is 1; `%name:N` is N.
    pub count: u32,
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct NamedAttribute<'a> {
    pub name: &'a str,
    /// Raw attribute syntax, e.g. `true`, `42 : i32`, `[unit, true]`.
    pub value: &'a str,
}

#[derive(Debug, Default, PartialEq, Eq)]
pub struct Region<'a> {
    pub blocks: Vec<Block<'a>>,
}

#[derive(Debug, Default, PartialEq, Eq)]
pub struct Block<'a> {
    /// `^bb0`, if the block has an explicit label.
    pub label: Option<&'a str>,
    pub arguments: Vec<BlockArgument<'a>>,
    pub operations: Vec<Operation<'a>>,
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct BlockArgument<'a> {
    pub name: &'a str,
    /// Raw type syntax.
    pub ty: &'a str,
}

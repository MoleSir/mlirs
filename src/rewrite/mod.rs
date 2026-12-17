pub mod lowering;
pub mod replace;

pub use lowering::*;
pub use replace::*;

// ============================================================================ //
//             PatternResult
// ============================================================================ //

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PatternResult {
    NoMatch,
    Changed,
}

impl PatternResult {
    pub fn is_changed(self) -> bool {
        matches!(self, Self::Changed)
    }
}

// ============================================================================ //
//             PatternBenefit
// ============================================================================ //

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct PatternBenefit {
    representation: u16,
}

impl PatternBenefit {
    pub fn new(benefit: u16) -> Self {
        Self { representation: benefit }
    }

    pub fn impossible_to_match() -> Self {
        Self::new(u16::MAX)
    }

    pub fn benefit(&self) -> u16 {
        self.representation
    }

    pub fn is_impossible_to_match(&self) -> bool {
        self.representation == u16::MAX
    }
}

impl Default for PatternBenefit {
    fn default() -> Self {
        Self::new(1)
    }
}

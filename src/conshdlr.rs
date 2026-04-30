use crate::{Model, Retcode, Row, Solution, Solving, Variable, ffi, scip_call};
use scip_sys::SCIP_ROW;
use std::fmt::Debug;

/// A trait for implementing custom constraint handlers.
///
/// # Example
/// An example of using a custom constraint handler to enforce subtour elimination constraints in a TSP can be found
/// [here](https://github.com/scipopt/russcip/blob/main/examples/README.md).
pub trait Conshdlr {
    /// Check if the (primal) solution satisfies the constraint.
    ///
    /// # Arguments
    /// * `model` - The current model in solving state.
    /// * `conshdlr` - The internal SCIP constraint handler.
    /// * `solution` - The solution to be checked.
    fn check(&mut self, model: Model<Solving>, conshdlr: SCIPConshdlr, solution: &Solution)
    -> bool;

    /// Enforce the constraint for the current sub-problem's (LP) solution.
    ///
    /// # Arguments
    /// * `model` - The current model in solving state.
    /// * `conshdlr` - The internal SCIP constraint handler.
    ///
    /// # Returns
    /// * `ConshdlrResult` - The result of enforcing the constraint.
    fn enforce(&mut self, model: Model<Solving>, conshdlr: SCIPConshdlr) -> ConshdlrResult;

    /// Enforce the constraint for a *pseudo solution* (LP not re-solved at this node).
    ///
    /// SCIP calls this callback (`CONSENFOPS`) when the LP relaxation is not solved at the
    /// current B&B node and SCIP evaluates the variable-bounds assignment directly.  Without
    /// this callback, SCIP assumes the constraint is trivially satisfied for all pseudo
    /// solutions, which can allow infeasible integer points to enter the primal pool.
    ///
    /// The default implementation delegates to [`enforce`](Self::enforce), which is correct
    /// for constraint handlers whose enforcement logic is identical for LP and pseudo solutions
    /// (e.g. cut-generating handlers).  Override this method only if the two cases differ.
    ///
    /// # Arguments
    /// * `model` - The current model in solving state.
    /// * `conshdlr` - The internal SCIP constraint handler.
    ///
    /// # Returns
    /// * `ConshdlrResult` - The result of enforcing the constraint.
    fn enforce_ps(&mut self, model: Model<Solving>, conshdlr: SCIPConshdlr) -> ConshdlrResult {
        self.enforce(model, conshdlr)
    }

    /// Separate cutting planes for the current LP solution (CONSSEPALP).
    ///
    /// Called during SCIP's separation phase, which is bounded by
    /// `separating/maxroundsroot` at the root and `separating/maxrounds` elsewhere.
    /// The default does nothing (returns `Feasible`); override to add LP cuts.
    fn sepa_lp(&mut self, _model: Model<Solving>, _conshdlr: SCIPConshdlr) -> ConshdlrResult {
        ConshdlrResult::DidNotFind
    }

    /// Variable lock directions for this constraint.
    ///
    /// SCIP's CONSLOCK callback is called (via a dummy constraint object created in
    /// `include_conshdlr`) and passes `(nlockspos, nlocksneg)` — the multiplicity with
    /// which it is applying or removing locks.  For each variable to lock, return a tuple
    /// `(var, pos_mult, neg_mult)` where:
    ///
    /// * `pos_mult = 1` means "increasing this variable could violate the constraint"
    ///   (prevents SCIP from rounding the variable up via dual reductions).
    /// * `neg_mult = 1` means "decreasing this variable could violate the constraint"
    ///   (prevents SCIP from rounding the variable down via dual reductions).
    ///
    /// The shim calls `SCIPaddVarLocksType(scip, var, locktype,
    ///   neg_mult * nlockspos + pos_mult * nlocksneg,  // nlocksdown
    ///   pos_mult * nlockspos + neg_mult * nlocksneg)` for each entry.
    ///
    /// Default: no locks — SCIP may freely fix variables.  Only correct if the constraint
    /// imposes no additional restrictions beyond the explicit LP rows.
    fn var_lock_dirs(&self) -> Vec<(&Variable, i32, i32)> {
        vec![]
    }
}

/// The result of enforcing or separating in a constraint handler.
pub enum ConshdlrResult {
    /// States that the problem is feasible (valid for CONSENFOLP/CONSENFOPS).
    Feasible,
    /// No cuts or domain reductions were found (valid for CONSSEPALP).
    DidNotFind,
    /// States that the problem is infeasible.
    CutOff,
    /// Added another constraint that resolves the infeasibility.
    ConsAdded,
    /// Reduced the domain of a variable.
    ReducedDom,
    /// Added a cutting plane that separates the lp solution.
    Separated,
    /// Request to resolve the LP.
    SolveLP,
    /// Created a branching.
    Branched,
}

impl From<ConshdlrResult> for ffi::SCIP_Result {
    fn from(result: ConshdlrResult) -> Self {
        match result {
            ConshdlrResult::Feasible => ffi::SCIP_Result_SCIP_FEASIBLE,
            ConshdlrResult::DidNotFind => ffi::SCIP_Result_SCIP_DIDNOTFIND,
            ConshdlrResult::CutOff => ffi::SCIP_Result_SCIP_CUTOFF,
            ConshdlrResult::ConsAdded => ffi::SCIP_Result_SCIP_CONSADDED,
            ConshdlrResult::ReducedDom => ffi::SCIP_Result_SCIP_REDUCEDDOM,
            ConshdlrResult::Separated => ffi::SCIP_Result_SCIP_SEPARATED,
            ConshdlrResult::SolveLP => ffi::SCIP_Result_SCIP_SOLVELP,
            ConshdlrResult::Branched => ffi::SCIP_Result_SCIP_BRANCHED,
        }
    }
}

/// Wrapper for the internal SCIP constraint handler.
#[derive(Debug)]
pub struct SCIPConshdlr {
    pub(crate) raw: *mut ffi::SCIP_CONSHDLR,
}

impl SCIPConshdlr {
    /// Returns a raw pointer to the underlying `ffi::SCIP_CONSHDLR` struct.
    pub fn inner(&self) -> *mut ffi::SCIP_CONSHDLR {
        self.raw
    }

    /// Returns the name of the constraint handler.
    pub fn name(&self) -> String {
        let name = unsafe { ffi::SCIPconshdlrGetName(self.raw) };
        let name = unsafe { std::ffi::CStr::from_ptr(name) };
        name.to_str().unwrap().to_string()
    }

    /// Returns the description of the constraint handler.
    pub fn desc(&self) -> String {
        let desc = unsafe { ffi::SCIPconshdlrGetDesc(self.raw) };
        let desc = unsafe { std::ffi::CStr::from_ptr(desc) };
        desc.to_str().unwrap().to_string()
    }

    /// Creates an empty row for the constraint handler.
    pub fn create_empty_row(
        &self,
        model: &Model<Solving>,
        name: &str,
        lhs: f64,
        rhs: f64,
        local: bool,
        modifiable: bool,
        removable: bool,
    ) -> Result<Row, Retcode> {
        let name = std::ffi::CString::new(name).unwrap();
        let local = if local { 1 } else { 0 };
        let modifiable = if modifiable { 1 } else { 0 };
        let removable = if removable { 1 } else { 0 };

        let mut row: *mut SCIP_ROW = std::ptr::null_mut();
        scip_call! { ffi::SCIPcreateEmptyRowConshdlr(model.scip.raw, &mut row, self.raw, name.as_ptr(), lhs, rhs, local, modifiable, removable) }

        Ok(Row {
            raw: row,
            scip: model.scip.clone(),
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Status;

    #[test]
    fn all_inf_conshdlr() {
        struct AllInfeasibleConshdlr;

        impl Conshdlr for AllInfeasibleConshdlr {
            fn check(
                &mut self,
                _model: Model<Solving>,
                _conshdlr: SCIPConshdlr,
                _solution: &Solution,
            ) -> bool {
                false
            }

            fn enforce(
                &mut self,
                _model: Model<Solving>,
                _conshdlr: SCIPConshdlr,
            ) -> ConshdlrResult {
                ConshdlrResult::CutOff
            }
        }

        let mut model = Model::default();

        model.include_conshdlr(
            "AllInfeasibleConshdlr",
            "All infeasible constraint handler",
            -1,
            -1,
            -1,
            0,
            Box::new(AllInfeasibleConshdlr {}),
        );

        let solved = model.solve();

        assert_eq!(solved.status(), Status::Infeasible);
    }
}

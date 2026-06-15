import Lean
import Mathlib.Tactic

open Lean Elab Tactic Meta

def rlPython : String := "/home/creiglas/.miniconda3/envs/lean/bin/python"

-- Natural-deduction (propositional) domain.
def ndScript  : String := "/home/creiglas/lean/rl_prover/nd_serve.py"
def ndBcCkpt  : String := "/home/creiglas/lean/rl_prover/checkpoints/nd/bc.pt"
def ndPpoCkpt : String := "/home/creiglas/lean/rl_prover/checkpoints/nd/ppo.pt"

-- Peano-arithmetic domain.
def paScript  : String := "/home/creiglas/lean/rl_prover/pa_serve.py"
def paBcCkpt  : String := "/home/creiglas/lean/rl_prover/checkpoints/pa/bc.pt"
def paPpoCkpt : String := "/home/creiglas/lean/rl_prover/checkpoints/pa/ppo.pt"

/-- Serialize the current sequent, run a saved policy via `script` (greedy or
policy-guided search), and replay the returned Lean tactic block. Domain-generic:
both serve scripts read `{"hyps", "goal"}` and print a tactic block. `reqName`
keeps each domain's scratch request file from clobbering the other's. -/
def rlProveImpl (script ckpt mode reqName : String) : TacticM Unit := withMainContext do
  let goalStr := toString (← ppExpr (← getMainTarget))
  let mut hyps : Array Json := #[]
  for ldecl in (← getLCtx) do
    if ldecl.isImplementationDetail || ldecl.userName.hasMacroScopes then continue
    if ← isProp ldecl.type then          -- a proof hypothesis h : P (excludes (A : Prop) vars)
      let tyStr := toString (← ppExpr ldecl.type)
      hyps := hyps.push (Json.arr #[Json.str ldecl.userName.toString, Json.str tyStr])
  let req := Json.mkObj [("hyps", Json.arr hyps), ("goal", Json.str goalStr)]

  let tmp : System.FilePath := (← IO.currentDir) / reqName
  IO.FS.writeFile tmp req.compress
  let res ← IO.Process.output
    { cmd := rlPython,
      args := #[script, "--checkpoint", ckpt, "--mode", mode, "--input", tmp.toString] }
  if res.exitCode != 0 then
    throwError "rl_prove: server failed (exit {res.exitCode}):\n{res.stderr}"
  let block := res.stdout.trimAscii.copy
  if block.isEmpty then
    throwError "rl_prove: no proof returned"
  logInfo m!"{block}"

  for line in block.splitOn "\n" do
    let line := line.trimAscii.copy
    if line.isEmpty || line.startsWith "--" then continue
    match Parser.runParserCategory (← getEnv) `tactic line with
    | .ok stx   => evalTactic stx
    | .error e  => throwError "rl_prove: cannot parse returned tactic '{line}': {e}"

-- Natural-deduction (propositional) provers.
syntax (name := ndBcProver)        "nd_bc_prover" : tactic
syntax (name := ndBcSearchProver)  "nd_bc_search_prover" : tactic
syntax (name := ndPpoProver)       "nd_ppo_prover" : tactic
syntax (name := ndPpoSearchProver) "nd_ppo_search_prover" : tactic

elab_rules : tactic
  | `(tactic| nd_bc_prover)         => rlProveImpl ndScript ndBcCkpt "greedy" "nd_request.json"
  | `(tactic| nd_bc_search_prover)  => rlProveImpl ndScript ndBcCkpt "search" "nd_request.json"
  | `(tactic| nd_ppo_prover)        => rlProveImpl ndScript ndPpoCkpt "greedy" "nd_request.json"
  | `(tactic| nd_ppo_search_prover) => rlProveImpl ndScript ndPpoCkpt "search" "nd_request.json"

-- Peano-arithmetic provers.
syntax (name := paBcProver)        "pa_bc_prover" : tactic
syntax (name := paBcSearchProver)  "pa_bc_search_prover" : tactic
syntax (name := paPpoProver)       "pa_ppo_prover" : tactic
syntax (name := paPpoSearchProver) "pa_ppo_search_prover" : tactic

elab_rules : tactic
  | `(tactic| pa_bc_prover)         => rlProveImpl paScript paBcCkpt "greedy" "pa_request.json"
  | `(tactic| pa_bc_search_prover)  => rlProveImpl paScript paBcCkpt "search" "pa_request.json"
  | `(tactic| pa_ppo_prover)        => rlProveImpl paScript paPpoCkpt "greedy" "pa_request.json"
  | `(tactic| pa_ppo_search_prover) => rlProveImpl paScript paPpoCkpt "search" "pa_request.json"










/-! ## Demo -/



/-! ## Natural deduction domain -/

-- easy difficulty: n_atoms=2, form_depth=2
example (A B : Prop) : A ∧ B → B ∧ A := by
  intro h
  nd_bc_prover

-- medium difficulty: n_atoms=4, form_depth=4
example (A B C D : Prop) :
    (((A ∧ B) ↔ ¬C) ∧ (D → ¬B)) → (((C ∧ A) → (A ∨ D)) → ((A → A) ∨ (B ∨ D))) := by
  intro h
  nd_ppo_search_prover

-- hard difficulty: n_atoms=5, form_depth=5
example (A B C D E : Prop) :
    ¬((¬C ∨ (A → A)) ∨ ((A → B) ∨ (C ∨ E))) →
      ((¬(A → E) ∨ (¬C → (D ∨ D))) ∧ ¬¬(B ∧ E)) := by
  intro h
  nd_ppo_search_prover

/-! ## Peano arithmetic domain -/



-- easy: a single-variable identity closed by one rewrite
example : ∀ n : Nat, n + 0 = n := by
  pa_bc_prover

-- medium: a single induction whose hypothesis carries a constant
example : ∀ n m : Nat, 2 * (n + m) = 2 * n + 2 * m := by
  pa_bc_search_prover

example : ∀ n : Nat, 2 * n = n + n := by
  pa_ppo_search_prover

-- max: full commutativity of addition, nested induction
example : ∀ n m : Nat, n + m = m + n := by
  pa_ppo_search_prover

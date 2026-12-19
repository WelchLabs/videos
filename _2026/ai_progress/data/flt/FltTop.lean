import Mathlib
open Lean Elab Command Meta

/-!
The top of the proof of Fermat's Last Theorem as proof terms, for the animation (P85Comparator):

    cd <a Lean project with Mathlib> && lake env lean FltTop.lean > flt_top.json

The three theorems are copied from github.com/anthropics/fermats-last-theorem (verification/comparator/Solution.lean,
P2M/Sol/S_fermat_last_theorem.lean, P2M/Sol/S_FLT_fermatLastTheorem.lean). Everything below them is stood in for by ONE
axiom, the theorem the last of them cites. For each: every node of its proof term, in pre-order (position, kind, label,
number of children), as in EuclidPrimes/ElabTree.lean.
-/

axiom FreyPackage.fermatLastTheoremFor_of_five_le (p : ℕ) (pp : p.Prime) (hp5 : 5 ≤ p) : FermatLastTheoremFor p

theorem FLT.fermatLastTheorem : FermatLastTheorem := by
  apply FermatLastTheorem.of_odd_primes
  intro p pp p_odd
  by_cases hp5 : 5 ≤ p
  · exact FreyPackage.fermatLastTheoremFor_of_five_le p pp hp5
  · have hp2 := pp.two_le
    interval_cases p
    · exact absurd p_odd (by decide)
    · exact fermatLastTheoremThree
    · exact absurd pp (by decide)

theorem fermat_last_theorem (n : ℕ) (hn : 3 ≤ n) (a b c : ℕ) (ha : 0 < a) (hb : 0 < b) (hc : 0 < c) : a ^ n + b ^ n ≠ c ^ n :=
  FLT.fermatLastTheorem n hn a b c ha.ne' hb.ne' hc.ne'

theorem FLT_for_comparator (n : ℕ) (hn : 3 ≤ n) (a b c : ℕ) (ha : 0 < a) (hb : 0 < b) (hc : 0 < c) :
    a ^ n + b ^ n ≠ c ^ n :=
  fermat_last_theorem n hn a b c ha hb hc

partial def nodes (e : Expr) (pos : SubExpr.Pos) (vars : List Name) (acc : Array Json) : Array Json :=
  let node (kind label : String) (children : Nat) :=
    acc.push (json% {pos: $(pos.toString), kind: $kind, label: $label, children: $children})
  match e with
  | .app f a => nodes a pos.pushAppArg vars (nodes f pos.pushAppFn vars (node "app" "" 2))
  | .lam n t b _ => nodes b pos.pushBindingBody (n :: vars) (nodes t pos.pushBindingDomain vars (node "lam" (toString n) 2))
  | .forallE n t b _ =>
    nodes b pos.pushBindingBody (n :: vars) (nodes t pos.pushBindingDomain vars (node "forall" (toString n) 2))
  | .letE n t v b nondep =>
    nodes b pos.pushLetBody (n :: vars) <| nodes v pos.pushLetValue vars <| nodes t pos.pushLetVarType vars <|
      node (if nondep then "have" else "let") (toString n) 3
  | .mdata _ b => nodes b pos vars acc
  | .proj _ i b => nodes b pos.pushProj vars (node "proj" (toString i) 1)
  | .const n _ => node "const" (toString n) 0
  | .bvar i => node "var" (toString (vars.getD i `_)) 0
  | .lit (.natVal n) => node "lit" (toString n) 0
  | .lit (.strVal s) => node "lit" s 0
  | .sort _ => node "sort" "Sort" 0
  | _ => node "other" "" 0

run_cmd liftTermElabM do
  let mut out : Array Json := #[]
  for name in [``FLT_for_comparator, ``fermat_last_theorem, ``FLT.fermatLastTheorem] do
    let .thmInfo t ← getConstInfo name | throwError "not a theorem"
    out := out.push (json% {name: $(toString name), nodes: $(nodes t.value .root [] #[])})
  IO.println (Json.arr out).compress

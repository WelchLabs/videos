import Theorems.Thm_FreyPackage_of_counterexample
import Theorems.Thm_FreyPackage_no_frey_package

set_option autoImplicit false

theorem FreyPackage.fermatLastTheoremFor_of_five_le (p : ℕ) (pp : p.Prime) (hp5 : 5 ≤ p) : FermatLastTheoremFor p := by
  rw [fermatLastTheoremFor_iff_int]
  intro a b c ha hb hc heq
  obtain ⟨P⟩ := FreyPackage.of_counterexample a b c ha hb hc p pp hp5 heq
  exact P.no_frey_package

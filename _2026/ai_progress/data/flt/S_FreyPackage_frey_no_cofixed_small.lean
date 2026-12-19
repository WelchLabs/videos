import Theorems.Thm_fermatLastTheoremFive
import Theorems.Thm_fermatLastTheoremSeven
import Theorems.Thm_fermatLastTheoremThirteen
import Definitions.Def_FLTPrelim_FreyPackage
import Definitions.Def_FLTPrelim_GaloisRep
import Definitions.Def_FLTPrelim_CofixedLine

open WeierstrassCurve WeierstrassCurve.Affine WeierstrassCurve.Affine.Point

namespace FreyPackage

private theorem _root_.FreyPackage.p_ne_of_fermatLastTheoremFor_K (P : FreyPackage) {n : ℕ}
    (hn : FermatLastTheoremFor n) : P.p ≠ n := by
  intro h
  have hint := (fermatLastTheoremFor_iff_int.mp hn) P.a P.b P.c P.ha0 P.hb0 P.hc0
  rw [← h] at hint
  exact hint P.hFLT

end FreyPackage
theorem FreyPackage.frey_no_cofixed_small (P : FreyPackage) (hp : P.p = 5 ∨ P.p = 7 ∨ P.p = 13) : ¬ HasGaloisStableCofixedLine (K := AlgebraicClosure ℚ) ℚ P.freyCurve P.p := by
  rcases hp with h | h | h
  · exact absurd h (P.p_ne_of_fermatLastTheoremFor_K fermatLastTheoremFive)
  · exact absurd h (P.p_ne_of_fermatLastTheoremFor_K fermatLastTheoremSeven)
  · exact absurd h (P.p_ne_of_fermatLastTheoremFor_K fermatLastTheoremThirteen)

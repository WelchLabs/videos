import Theorems.Thm_FreyPackage_Mazur_Frey_of_a_mod_eight
import Theorems.Thm_FreyPackage_frey_reducible_hasCofixedLine
import Theorems.Thm_FreyPackage_frey_no_cofixed_small
import Theorems.Thm_FreyPackage_frey_no_cofixed_eleven
import Theorems.Thm_FreyPackage_frey_no_cofixed_large

open WeierstrassCurve WeierstrassCurve.Affine WeierstrassCurve.Affine.Point

private theorem mazurM3asmB_exponent_trichotomy (p : ℕ) (hpr : p.Prime) (h5 : 5 ≤ p) :
    (p = 5 ∨ p = 7 ∨ p = 13) ∨ p = 11 ∨ 17 ≤ p := by
  by_cases h17 : 17 ≤ p
  · exact Or.inr (Or.inr h17)
  · interval_cases p <;> first
      | (exfalso; revert hpr; decide)
      | (left; decide)
      | (right; left; rfl)

private theorem mazurM3asmB_of_no_cofixed (P : FreyPackage) :
    GaloisRepIsIrreducible (K := AlgebraicClosure ℚ) ℚ P.freyCurve P.p := by
  by_contra hred
  have hN : HasGaloisStableCofixedLine (K := AlgebraicClosure ℚ) ℚ P.freyCurve P.p :=
    FreyPackage.frey_reducible_hasCofixedLine P hred
  rcases mazurM3asmB_exponent_trichotomy P.p P.pp P.hp5 with hsmall | h11 | h17
  · exact FreyPackage.frey_no_cofixed_small P hsmall hN
  · exact FreyPackage.frey_no_cofixed_eleven P h11 hN
  · exact FreyPackage.frey_no_cofixed_large P h17 hN

theorem FreyPackage.Mazur_Frey (P : FreyPackage) :
    GaloisRepIsIrreducible (K := AlgebraicClosure ℚ) ℚ P.freyCurve P.p := by
  rcases em ((P.a : ZMod 8) = 3) with h8 | _
  · exact FreyPackage.Mazur_Frey_of_a_mod_eight P h8
  · exact mazurM3asmB_of_no_cofixed P

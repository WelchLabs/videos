import Theorems.Thm_FreyPackage_modularRepOfConductorLevel
import Theorems.Thm_FreyPackage_level_lowering_to_two_of_conductorLevel

set_option autoImplicit false

open WeierstrassCurve WeierstrassCurve.Affine WeierstrassCurve.Affine.Point
open CuspForm ModularFormClass UpperHalfPlane

set_option linter.unusedVariables false in
theorem FreyPackage.level_lowering_to_two (P : FreyPackage) (hmod : P.freyCurve.IsModular)
    (hirr : GaloisRepIsIrreducible (K := AlgebraicClosure ℚ) ℚ P.freyCurve P.p) :
    ∃ f : CuspForm (CongruenceSubgroup.Gamma0 2) 2, f ≠ 0 := by
  obtain ⟨N, hcond, hmodN⟩ := P.modularRepOfConductorLevel
  exact P.level_lowering_to_two_of_conductorLevel hirr hcond hmodN

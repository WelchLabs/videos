import Theorems.Thm_FreyPackage_Mazur_Frey
import Theorems.Thm_FreyPackage_frey_isModular
import Theorems.Thm_FreyPackage_level_lowering_to_two
import Theorems.Thm_ModularForm_S2_Gamma0_2_eq_zero

set_option autoImplicit false

namespace FreyPackage

theorem Wiles_Frey (P : FreyPackage) :
    ¬ GaloisRepIsIrreducible (K := AlgebraicClosure ℚ) ℚ P.freyCurve P.p := fun hirr =>
  let ⟨f, hf⟩ := level_lowering_to_two P (frey_isModular P) hirr
  hf (ModularForm.S2_Gamma0_2_eq_zero f)

end FreyPackage

theorem FreyPackage.no_frey_package (P : FreyPackage) : False :=
  FreyPackage.Wiles_Frey P (FreyPackage.Mazur_Frey P)

import Definitions.Def_FLTPrelim_FreyPackage
import Definitions.Def_FLTPrelim_GaloisRep
import Definitions.Def_FLTPrelim_Ramification
import Definitions.Def_FLTPrelim_CofixedLine
import Theorems.Thm_FreyPackage_frey_no_cofixed_of_a_mod_eight
import Theorems.Thm_FreyPackage_frey_reducible_hasCofixedLine

open WeierstrassCurve WeierstrassCurve.Affine WeierstrassCurve.Affine.Point

theorem FreyPackage.Mazur_Frey_of_a_mod_eight (P : FreyPackage)
    (h8 : (P.a : ZMod 8) = 3) :
    GaloisRepIsIrreducible (K := AlgebraicClosure ℚ) ℚ P.freyCurve P.p := by
  by_contra hred
  exact FreyPackage.frey_no_cofixed_of_a_mod_eight P h8
    (FreyPackage.frey_reducible_hasCofixedLine P hred)

import Theorems.Thm_WeierstrassCurve_card_torsion_of_isAlgClosed
import Theorems.Thm_FreyPackage_freyCurve_discriminant
import Theorems.Thm_FreyPackage_frey_stable_submodule_fixed_or_cofixed
import Theorems.Thm_FreyPackage_frey_torsion_fixed_eq_zero
import Definitions.Def_FLTPrelim_FreyPackage
import Definitions.Def_FLTPrelim_GaloisRep
import Definitions.Def_FLTPrelim_Modularity
import Definitions.Def_FLTPrelim_ModularRep
import Definitions.Def_FLTPrelim_Ramification
import Definitions.Def_FLTPrelim_CofixedLine

open WeierstrassCurve WeierstrassCurve.Affine WeierstrassCurve.Affine.Point
open CuspForm ModularFormClass UpperHalfPlane

theorem FreyPackage.frey_reducible_hasCofixedLine (P : FreyPackage)
    (hred : ¬ GaloisRepIsIrreducible (K := AlgebraicClosure ℚ) ℚ P.freyCurve P.p) :
    HasGaloisStableCofixedLine (K := AlgebraicClosure ℚ) ℚ P.freyCurve P.p := by
  classical

  haveI hE : P.freyCurve.IsElliptic := by
    rw [WeierstrassCurve.isElliptic_iff, P.freyCurve_discriminant, isUnit_iff_ne_zero]
    have h : ((P.a : ℚ) * P.b * P.c) ≠ 0 := by exact_mod_cast P.habc0
    exact div_ne_zero (pow_ne_zero _ h) (by norm_num)

  have hp : ((P.p : ℕ) : AlgebraicClosure ℚ) ≠ 0 := by exact_mod_cast P.hp0
  have hcard := WeierstrassCurve.card_torsion_of_isAlgClosed
    (K := AlgebraicClosure ℚ) P.freyCurve hp
  have hnt : Nontrivial
      (Submodule.torsionBy ℤ (P.freyCurve⁄(AlgebraicClosure ℚ)).Point P.p) := by
    have h1 : 1 < Nat.card
        (Submodule.torsionBy ℤ (P.freyCurve⁄(AlgebraicClosure ℚ)).Point P.p) := by
      rw [hcard]
      have := P.hp5
      nlinarith
    haveI : Finite (Submodule.torsionBy ℤ (P.freyCurve⁄(AlgebraicClosure ℚ)).Point P.p) :=
      Nat.finite_of_card_ne_zero (by omega)
    exact Finite.one_lt_card_iff_nontrivial.mp h1

  unfold GaloisRepIsIrreducible at hred
  push Not at hred
  obtain ⟨N, hN, hbot, htop⟩ := hred hnt
  refine ⟨N, hN, hbot, htop, ?_⟩

  rcases P.frey_stable_submodule_fixed_or_cofixed N hN hbot htop with hfix | hcofix
  · exfalso
    obtain ⟨x, hxN, hx0⟩ := (Submodule.ne_bot_iff N).mp hbot
    exact hx0 (P.frey_torsion_fixed_eq_zero x (fun σ => hfix σ x hxN))
  · exact hcofix

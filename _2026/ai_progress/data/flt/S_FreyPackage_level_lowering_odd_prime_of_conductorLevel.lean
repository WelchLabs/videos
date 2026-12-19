import Mathlib
import Definitions.Def_FLTPrelim_FreyPackage
import Definitions.Def_FLTPrelim_GaloisRep
import Definitions.Def_FLTPrelim_Modularity
import Definitions.Def_FLTPrelim_ModularRep
import Definitions.Def_FLTPrelim_Ramification
import Definitions.Def_FreyPackage_IsConductorLevel
import Theorems.Thm_WeierstrassCurve_isResiduallyModularOfLevel_div_of_isUnramifiedAt_sqf
import Theorems.Thm_FreyPackage_eigenformResidualAttachmentAtFamily
import Theorems.Thm_FreyPackage_freyCurveInt_map
import Theorems.Thm_FreyPackage_freyCurveInt_discr_ne_zero
import Theorems.Thm_FreyPackage_frey_isSemistableModel
import Theorems.Thm_WeierstrassCurve_card_torsion_of_isAlgClosed
import Theorems.Thm_WeierstrassCurve_galoisRepModuleEnd_factorsThroughFiniteLevel
import Theorems.Thm_WeierstrassCurve_IsIntegralModelOf_modRepIsIrreducible_iff
import Theorems.Thm_WeierstrassCurve_residualGaloisRepOf_isUnramifiedAt_iff
import Theorems.Thm_FreyPackage_canonicalModelCongruence_of_eigenformResidualAttachment_of_congruence_outside

open WeierstrassCurve WeierstrassCurve.Affine WeierstrassCurve.Affine.Point
open CuspForm ModularFormClass UpperHalfPlane

set_option autoImplicit false

theorem FreyPackage.level_lowering_odd_prime_of_conductorLevel (P : FreyPackage) {N q : ℕ} (hcond : P.IsConductorLevel N) (hq : q.Prime) (hq2 : q ≠ 2) (hqp : q ≠ P.p) (hqN : q ∣ N) (hirr : GaloisRepIsIrreducible (K := AlgebraicClosure ℚ) ℚ P.freyCurve P.p) (hmod : P.ModularRepOfLevel N) (hunr : P.GaloisRepUnramifiedAt q) : ∃ M : ℕ, M ∣ N ∧ ¬ q ∣ M ∧ P.ModularRepOfLevel M := by
  classical

  have hq2N : ¬ q ^ 2 ∣ N := hcond.sq_not_dvd hq

  haveI : Fact P.p.Prime := ⟨P.pp⟩
  have hp2 : P.p ≠ 2 := by have := P.hp5; omega
  have hmap : P.freyCurveInt.map (Int.castRingHom ℚ) = P.freyCurve := P.freyCurveInt_map
  have hInt : P.freyCurveInt.IsIntegralModelOf P.freyCurve := ⟨1, by rw [one_smul, hmap]⟩
  have hΔ : P.freyCurveInt.Δ ≠ 0 := P.freyCurveInt_discr_ne_zero
  haveI hE : (P.freyCurveInt.map (Int.castRingHom ℚ)).IsElliptic :=
    ⟨by rw [WeierstrassCurve.map_Δ]; exact isUnit_iff_ne_zero.mpr ((map_ne_zero_iff _ (Int.castRingHom ℚ).injective_int).mpr hΔ)⟩

  have hcard : Nat.card (Submodule.torsionBy ℤ
      ((P.freyCurveInt.map (Int.castRingHom ℚ))⁄(AlgebraicClosure ℚ)).Point P.p) = P.p ^ 2 :=
    WeierstrassCurve.card_torsion_of_isAlgClosed (K := AlgebraicClosure ℚ)
      (P.freyCurveInt.map (Int.castRingHom ℚ)) (by exact_mod_cast P.pp.ne_zero)
  have hker : GaloisFactorsThroughFiniteLevel
      (WeierstrassCurve.Affine.Point.galoisRepModuleEnd (K := AlgebraicClosure ℚ) ℚ
        (P.freyCurveInt.map (Int.castRingHom ℚ)) P.p) :=
    WeierstrassCurve.galoisRepModuleEnd_factorsThroughFiniteLevel _ P.p

  have hunr' : ((P.freyCurveInt.map (Int.castRingHom ℚ)).residualGaloisRepOf P.p hcard hker).IsUnramifiedAt q := by
    rw [WeierstrassCurve.residualGaloisRepOf_isUnramifiedAt_iff]
    rw [hmap]
    exact hunr

  have hirr' : P.freyCurveInt.ModRepIsIrreducible P.p := (hInt.modRepIsIrreducible_iff P.p).mpr hirr

  have hres : P.freyCurveInt.IsResiduallyModularOfLevel P.p N := by
    obtain ⟨f, W, 𝔪, hf, hW, h𝔪, hp𝔪, hcong⟩ := hmod
    exact ⟨f, 𝔪, hf, h𝔪, hp𝔪,
      P.canonicalModelCongruence_of_eigenformResidualAttachment_of_congruence_outside
        P.eigenformResidualAttachmentAtFamily hf hW h𝔪 hp𝔪 ∅ (fun ℓ hℓ _ => hcong ℓ hℓ)⟩

  have hres' : P.freyCurveInt.IsResiduallyModularOfLevel P.p (N / q) :=
    WeierstrassCurve.isResiduallyModularOfLevel_div_of_isUnramifiedAt_sqf P.p hp2 P.freyCurveInt hΔ
      P.frey_isSemistableModel hcard hker hirr' N q hq hqp hqN hq2N hcond.squarefree hunr' hres

  obtain ⟨f', 𝔪', hf', h𝔪', hp𝔪', hcong'⟩ := hres'
  refine ⟨N / q, Nat.div_dvd_of_dvd hqN, ?_,
    f', P.freyCurveInt, 𝔪', hf', hInt, h𝔪', hp𝔪', hcong'⟩
  intro h
  apply hq2N
  have := Nat.mul_dvd_mul_left q h
  rwa [Nat.mul_div_cancel' hqN, ← pow_two] at this

import Mathlib
import Definitions.Def_FLTPrelim_FreyPackage
import Definitions.Def_FLTPrelim_GaloisRep
import Definitions.Def_FLTPrelim_Modularity
import Definitions.Def_FLTPrelim_ModularRep
import Definitions.Def_FLTPrelim_Ramification
import Definitions.Def_CuspForm_IntegralLattice
import Definitions.Def_FormalHecke_Eigensystem
import Definitions.Def_ModularForm_EisensteinChiNegThree
import Theorems.Thm_FLT_No2BridgeWiring_weightOneNewformExists_levelAtThree_not_cube_dvd
import Theorems.Thm_FLT_AbstractIntegralStructure_exists_weight_two_eigenform_congruent_of_isLatticeRealized

open WeierstrassCurve CuspForm EisensteinWeightOne FormalHecke
open CongruenceSubgroup ModularFormClass
open scoped WeierstrassCurve.Affine

set_option autoImplicit false

theorem WeierstrassCurve.isResiduallyModular_three_and_noInertiaFixedTorsion_and_not_cube_dvd_of_isSemistableModel
    (W : WeierstrassCurve ℤ) (hΔ : W.Δ ≠ 0) (hW : W.IsSemistableModel)
    (h3 : W.ModRepIsIrreducible 3) :
    ∃ M : ℕ, 0 < M ∧ W.IsResiduallyModularOfLevel 3 M ∧
      (∀ q : ℕ, q.Prime → q ≠ 3 → ¬ q ^ 3 ∣ M) ∧
      (3 ^ 2 ∣ M →
        ∀ A : ValuationSubring (AlgebraicClosure ℚ), A.LiesOverPrime 3 →
          ∀ x : Submodule.torsionBy ℤ
              ((W.map (Int.castRingHom ℚ))⁄(AlgebraicClosure ℚ)).Point (3 : ℕ),
            (∀ σ ∈ A.inertiaSubgroupIn ℚ, σ • x = x) → x = 0) := by
  obtain ⟨N, hNZ, a, hbasis, heig, hreal, hcube, htr, hns⟩ :=
    FLT.No2BridgeWiring.weightOneNewformExists_levelAtThree_not_cube_dvd W hΔ hW h3
  haveI : NeZero N := hNZ
  refine ⟨N, Nat.pos_of_ne_zero hNZ.out, ?_, hcube, hns⟩
  obtain ⟨f, hf, 𝔪', h𝔪max, h𝔪3, hcong⟩ :=
    FLT.AbstractIntegralStructure.exists_weight_two_eigenform_congruent_of_isLatticeRealized
      hbasis heig hreal
  refine ⟨f, 𝔪', hf, h𝔪max, h𝔪3, ?_⟩
  intro ℓ hℓ hgood hℓN hℓ3
  obtain ⟨c, hc, hc𝔪⟩ := hcong ℓ hℓ hℓN
  refine ⟨c, hc, ?_⟩

  have hdiff : ((a ℓ : ℤ) : integralClosure ℤ ℂ)
      - ((W.apOfModel ℓ : ℤ) : integralClosure ℤ ℂ) ∈ 𝔪' := by
    obtain ⟨k, hk⟩ := htr ℓ hℓ hgood hℓN hℓ3
    have hcast : ((a ℓ : ℤ) : integralClosure ℤ ℂ)
        - ((W.apOfModel ℓ : ℤ) : integralClosure ℤ ℂ)
        = ((3 : ℕ) : integralClosure ℤ ℂ) * ((k : ℤ) : integralClosure ℤ ℂ) := by
      rw [← Int.cast_sub, hk]
      push_cast
      ring
    rw [hcast]
    exact Ideal.mul_mem_right _ _ h𝔪3
  have hsplit : c - ((W.apOfModel ℓ : ℤ) : integralClosure ℤ ℂ)
      = (c - ((a ℓ : ℤ) : integralClosure ℤ ℂ))
        + (((a ℓ : ℤ) : integralClosure ℤ ℂ)
          - ((W.apOfModel ℓ : ℤ) : integralClosure ℤ ℂ)) := by
    ring
  rw [hsplit]
  exact 𝔪'.add_mem hc𝔪 hdiff

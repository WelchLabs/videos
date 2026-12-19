import Theorems.Thm_WeierstrassCurve_isResiduallyModular_three_and_noInertiaFixedTorsion_and_not_cube_dvd_of_isSemistableModel
import Theorems.Thm_WeierstrassCurve_modularityLiftingAtConductor_threeFive_of_level_of_inertia_moves_torsion_of_eq_three_of_not_cube_dvd
import Theorems.Thm_WeierstrassCurve_modularityLiftingAtConductor_threeFive_of_level_of_not_sq_dvd_of_not_cube_dvd
import Theorems.Thm_WeierstrassCurve_modThreeOrFiveIrreducible
import Theorems.Thm_WeierstrassCurve_threeFiveSwitchCurve
import Theorems.Thm_WeierstrassCurve_isResiduallyModularOfLevel_of_switch
import Theorems.Thm_WeierstrassCurve_IsModularModelOfExactConductorLevel_isModularModelOfConductorLevel
import Theorems.Thm_WeierstrassCurve_isModular_map_of_isModularModel

set_option autoImplicit false

noncomputable section

namespace WeierstrassCurve

open FLTPrelim

open scoped WeierstrassCurve.Affine in

theorem liftingAtConductor_three_of_level_hns (p : ℕ) (hp : p = 3)
    (W : WeierstrassCurve ℤ) (hΔ : W.Δ ≠ 0) (hW : W.IsSemistableModel) (hirr : W.ModRepIsIrreducible p)
    (M₀ : ℕ) [NeZero M₀] (hres₀ : W.IsResiduallyModularOfLevel p M₀)
    (hns : p ^ 2 ∣ M₀ →
      ∀ A : ValuationSubring (AlgebraicClosure ℚ), A.LiesOverPrime p →
        ∀ x : Submodule.torsionBy ℤ ((W.map (Int.castRingHom ℚ))⁄(AlgebraicClosure ℚ)).Point p,
          (∀ σ ∈ A.inertiaSubgroupIn ℚ, σ • x = x) → x = 0)
    (hM₀3 : ∀ q : ℕ, q.Prime → q ≠ p → ¬ q ^ 3 ∣ M₀) :
    Mlc1IsModularModelOfExactConductorLevel W :=
  modularityLiftingAtConductor_threeFive_of_level_of_inertia_moves_torsion_of_eq_three_of_not_cube_dvd p hp W hΔ hW hirr M₀ hres₀ hns hM₀3

theorem liftingAtConductor_threeFive_of_level_not_sq_dvd (p : ℕ) (hp : p = 3 ∨ p = 5)
    (W : WeierstrassCurve ℤ) (hΔ : W.Δ ≠ 0) (hW : W.IsSemistableModel) (hirr : W.ModRepIsIrreducible p)
    (M₀ : ℕ) [NeZero M₀] (hres₀ : W.IsResiduallyModularOfLevel p M₀) (hM₀ : ¬ p ^ 2 ∣ M₀)
    (hM₀3 : ∀ q : ℕ, q.Prime → q ≠ p → ¬ q ^ 3 ∣ M₀) :
    Mlc1IsModularModelOfExactConductorLevel W :=
  modularityLiftingAtConductor_threeFive_of_level_of_not_sq_dvd_of_not_cube_dvd p hp W hΔ hW hirr M₀ hres₀ hM₀ hM₀3

theorem isModular_map_of_mlc1 {W : WeierstrassCurve ℤ} (h : Mlc1IsModularModelOfExactConductorLevel W) :
    (W.map (Int.castRingHom ℚ)).IsModular :=
  isModular_map_of_isModularModel
    (IsModularModelOfExactConductorLevel.isModularModelOfConductorLevel h).isModularModel

theorem modularity_of_semistableModel' (W : WeierstrassCurve ℤ) (hΔ : W.Δ ≠ 0)
    (hW : W.IsSemistableModel) : (W.map (Int.castRingHom ℚ)).IsModular := by

  by_cases h3 : W.ModRepIsIrreducible 3
  ·

    obtain ⟨M₃, hM₃, hres₃, hcube₃, hns₃⟩ :=
      isResiduallyModular_three_and_noInertiaFixedTorsion_and_not_cube_dvd_of_isSemistableModel W hΔ hW h3
    haveI : NeZero M₃ := ⟨hM₃.ne'⟩
    exact isModular_map_of_mlc1
      (liftingAtConductor_three_of_level_hns 3 rfl W hΔ hW h3 M₃ hres₃ hns₃ hcube₃)
  ·

    have h5 : W.ModRepIsIrreducible 5 := (modThreeOrFiveIrreducible W hΔ hW).resolve_left h3

    obtain ⟨W', hΔ', hW', h3', hcong⟩ := threeFiveSwitchCurve W hΔ hW h5

    obtain ⟨M₃', hM₃', hres₃', hcube₃', hns₃'⟩ :=
      isResiduallyModular_three_and_noInertiaFixedTorsion_and_not_cube_dvd_of_isSemistableModel W' hΔ' hW' h3'
    haveI : NeZero M₃' := ⟨hM₃'.ne'⟩
    obtain ⟨N, hN0, hsq, hsupp, hmodN⟩ :=
      liftingAtConductor_three_of_level_hns 3 rfl W' hΔ' hW' h3' M₃' hres₃' hns₃' hcube₃'

    have hres5 : W.IsResiduallyModularOfLevel 5 N :=
      isResiduallyModularOfLevel_of_switch hmodN (fun ℓ hℓ h => (hsupp ℓ hℓ).mpr h) hcong

    have h25 : ¬ 5 ^ 2 ∣ N := by
      intro h
      have hu : IsUnit (5 : ℕ) := hsq 5 (by rwa [← pow_two])
      exact absurd (Nat.isUnit_iff.mp hu) (by decide)

    have hN3 : ∀ q : ℕ, q.Prime → q ≠ 5 → ¬ q ^ 3 ∣ N := fun q hq _ h =>
      hq.ne_one (Nat.isUnit_iff.mp (hsq q ((Dvd.intro q (by ring)).trans h)))
    haveI : NeZero N := ⟨hN0.ne'⟩

    exact isModular_map_of_mlc1
      (liftingAtConductor_threeFive_of_level_not_sq_dvd 5 (Or.inr rfl) W hΔ hW h5 N hres5 h25 hN3)

end WeierstrassCurve

open CuspForm ModularFormClass UpperHalfPlane

theorem WeierstrassCurve.modularity_of_semistableModel (W : WeierstrassCurve ℤ) (hΔ : W.Δ ≠ 0) (hW : W.IsSemistableModel) :
    (W.map (Int.castRingHom ℚ)).IsModular :=
  WeierstrassCurve.modularity_of_semistableModel' W hΔ hW

end

import Definitions.Def_WeierstrassCurve_ModularityProps
import Definitions.Def_WeierstrassCurve_ModularityLiftingConductor
import Theorems.Thm_WeierstrassCurve_isModularModelOfLevel_conductorLevel_of_not_cube_dvd_of_modRepIsIrreducible_of_not_sq_dvd
import Theorems.Thm_WeierstrassCurve_isModularModelOfExactConductorLevel_of_level_conductorLevel
import Theorems.Thm_WeierstrassCurve_isModularModelOfLevel_of_patchingDatum
import Mathlib.Data.Nat.Factorization.Basic
import Theorems.Thm_WeierstrassCurve_nonempty_deformationRingData_ordinaryCondition_of_isSemistableModel
import Theorems.Thm_WeierstrassCurve_nonempty_deformationRingData_flatCondition_of_isSemistableModel
import Theorems.Thm_WeierstrassCurve_exists_finite_extension_heckeGaloisRepDatum_patchingDatum_of_isResiduallyModular_of_level_of_inertia_moves_torsion_of_eq_three_capped_of_not_cube_dvd
import Theorems.Thm_CuspForm_HeckeGaloisRepDatum_residual_isEquiv_baseChangeAlong_residualGaloisRepOf
import Theorems.Thm_CuspForm_HeckeGaloisRepDatum_ordinaryCondition_or_flatCondition_of_apOfModel
import Theorems.Thm_WeierstrassCurve_tateModuleRep_baseChangeAlong_condition_and_charpoly_flat_odd
import Theorems.Thm_ResidualGaloisRep_isAbsolutelyIrreducible_of_isIrreducible_of_isOdd
import Theorems.Thm_GaloisRep_DeformationRingData_exists_surjective_algHom_of_heckeGaloisRepDatum
import Theorems.Thm_WeierstrassCurve_tateModuleRep_baseChangeAlong_residual_isEquiv
import Theorems.Thm_ResidualGaloisRep_baseChangeAlong_residueFieldMap_algebraMap_self_isEquiv
import Theorems.Thm_WeierstrassCurve_card_torsion_of_isAlgClosed_light
import Theorems.Thm_WeierstrassCurve_galoisRepModuleEnd_factorsThroughFiniteLevel
import Theorems.Thm_ResidualGaloisRep_IsAbsolutelyIrreducible_baseChangeAlong
import Theorems.Thm_WeierstrassCurve_residualGaloisRepOf_isOdd
import Theorems.Thm_WeierstrassCurve_residualGaloisRepOf_isIrreducible_iff

set_option autoImplicit false

open WeierstrassCurve WeierstrassCurve.Affine WeierstrassCurve.Affine.Point

namespace Blk176Arith

theorem dvd_mul_prod_filter_of_mem {N : ℕ} {S : Finset ℕ} {ℓ : ℕ} (hℓ : ℓ ∈ S) :
    ℓ ∣ N * ∏ q ∈ S.filter (fun q => ¬ q ∣ N), q := by
  by_cases h : ℓ ∣ N
  · exact h.mul_right _
  · exact (Finset.dvd_prod_of_mem (fun q => q) (Finset.mem_filter.mpr ⟨hℓ, h⟩)).mul_left N

theorem not_cube_dvd_mul_prod_filter {N : ℕ} (hN0 : N ≠ 0) {S : Finset ℕ} (hS : ∀ q ∈ S, q.Prime)
    (hN3 : ∀ q : ℕ, q.Prime → ¬ q ^ 3 ∣ N) (q : ℕ) (hq : q.Prime) :
    ¬ q ^ 3 ∣ N * ∏ r ∈ S.filter (fun r => ¬ r ∣ N), r := by
  classical
  set P := ∏ r ∈ S.filter (fun r => ¬ r ∣ N), r with hP
  have hPfac : ∀ r : ℕ, r.Prime → P.factorization r ≤ 1 := by
    intro r hr
    rw [hP, Nat.factorization_prod (fun x hx => (hS x (Finset.mem_filter.mp hx).1).ne_zero)]
    rw [Finset.sum_apply']
    calc ∑ x ∈ S.filter (fun r => ¬ r ∣ N), (Nat.factorization x) r
        = ∑ x ∈ S.filter (fun r => ¬ r ∣ N), (if x = r then 1 else 0) := by
          refine Finset.sum_congr rfl fun x hx => ?_
          rw [(hS x (Finset.mem_filter.mp hx).1).factorization]
          simp only [Finsupp.single_apply]
      _ ≤ 1 := by
          rw [Finset.sum_ite_eq' ]
          split_ifs <;> simp
  have hP0 : P ≠ 0 := Finset.prod_ne_zero_iff.mpr fun x hx => (hS x (Finset.mem_filter.mp hx).1).ne_zero
  intro h
  have h3 : 3 ≤ (N * P).factorization q := (hq.pow_dvd_iff_le_factorization (mul_ne_zero hN0 hP0)).mp h
  rw [Nat.factorization_mul hN0 hP0, Finsupp.add_apply] at h3
  have hN2 : N.factorization q ≤ 2 := by
    by_contra hlt
    exact hN3 q hq ((hq.pow_dvd_iff_le_factorization hN0).mpr (by omega))
  by_cases hqN : q ∣ N
  ·
    have : P.factorization q = 0 := by
      apply Nat.factorization_eq_zero_of_not_dvd
      intro hqP
      obtain ⟨x, hx, hqx⟩ := (Prime.dvd_finset_prod_iff hq.prime _).mp hqP
      have hxq : x = q := ((Nat.prime_dvd_prime_iff_eq hq (hS x (Finset.mem_filter.mp hx).1)).mp hqx).symm
      exact (Finset.mem_filter.mp hx).2 (hxq ▸ hqN)
    omega
  · have : N.factorization q = 0 := Nat.factorization_eq_zero_of_not_dvd hqN
    have := hPfac q hq
    omega

theorem dvd_and_not_sq_dvd_mul_prod_filter {N : ℕ} (hN0 : N ≠ 0) {S : Finset ℕ} (hS : ∀ q ∈ S, q.Prime)
    {p : ℕ} (hp : p.Prime) (hpS : p ∈ S) (hpN : ¬ p ^ 2 ∣ N) :
    p ∣ N * ∏ r ∈ S.filter (fun r => ¬ r ∣ N), r ∧ ¬ p ^ 2 ∣ N * ∏ r ∈ S.filter (fun r => ¬ r ∣ N), r := by
  classical
  refine ⟨dvd_mul_prod_filter_of_mem hpS, ?_⟩
  set P := ∏ r ∈ S.filter (fun r => ¬ r ∣ N), r with hP
  have hP0 : P ≠ 0 := Finset.prod_ne_zero_iff.mpr fun x hx => (hS x (Finset.mem_filter.mp hx).1).ne_zero
  have hPfac : P.factorization p ≤ 1 := by
    rw [hP, Nat.factorization_prod (fun x hx => (hS x (Finset.mem_filter.mp hx).1).ne_zero)]
    rw [Finset.sum_apply']
    calc ∑ x ∈ S.filter (fun r => ¬ r ∣ N), (Nat.factorization x) p
        = ∑ x ∈ S.filter (fun r => ¬ r ∣ N), (if x = p then 1 else 0) := by
          refine Finset.sum_congr rfl fun x hx => ?_
          rw [(hS x (Finset.mem_filter.mp hx).1).factorization]
          simp only [Finsupp.single_apply]
      _ ≤ 1 := by
          rw [Finset.sum_ite_eq']
          split_ifs <;> simp
  intro h
  have h2 : 2 ≤ (N * P).factorization p := (hp.pow_dvd_iff_le_factorization (mul_ne_zero hN0 hP0)).mp h
  rw [Nat.factorization_mul hN0 hP0, Finsupp.add_apply] at h2
  have hN1 : N.factorization p ≤ 1 := by
    by_contra hlt
    exact hpN ((hp.pow_dvd_iff_le_factorization hN0).mpr (by omega))
  by_cases hpdN : p ∣ N
  · have : P.factorization p = 0 := by
      apply Nat.factorization_eq_zero_of_not_dvd
      intro hpP
      obtain ⟨x, hx, hpx⟩ := (Prime.dvd_finset_prod_iff hp.prime _).mp hpP
      have hxp : x = p := ((Nat.prime_dvd_prime_iff_eq hp (hS x (Finset.mem_filter.mp hx).1)).mp hpx).symm
      exact (Finset.mem_filter.mp hx).2 (hxp ▸ hpdN)
    omega
  · have : N.factorization p = 0 := Nat.factorization_eq_zero_of_not_dvd hpdN
    omega

end Blk176Arith

namespace W5Red

theorem isElliptic_map (W : WeierstrassCurve ℤ) (hΔ : W.Δ ≠ 0) :
    (W.map (Int.castRingHom ℚ)).IsElliptic := by
  rw [WeierstrassCurve.isElliptic_iff, WeierstrassCurve.map_Δ, isUnit_iff_ne_zero, eq_intCast,
    Int.cast_ne_zero]
  exact hΔ

theorem card_torsionBy (W : WeierstrassCurve ℤ) (hΔ : W.Δ ≠ 0) {n : ℕ} (hn : n ≠ 0) :
    Nat.card (Submodule.torsionBy ℤ ((W.map (Int.castRingHom ℚ))⁄(AlgebraicClosure ℚ)).Point n) =
      n ^ 2 :=
  haveI := isElliptic_map W hΔ
  WeierstrassCurve.card_torsion_of_isAlgClosed_light (K := AlgebraicClosure ℚ)
    (W.map (Int.castRingHom ℚ)) (by exact_mod_cast hn)

theorem residualGaloisRepOf_isAbsolutelyIrreducible (W : WeierstrassCurve ℤ) (p : ℕ) [Fact p.Prime]
    (hp2 : p ≠ 2) (hΔ : W.Δ ≠ 0) (hirr : W.ModRepIsIrreducible p)
    (hcard₁ : Nat.card (Submodule.torsionBy ℤ
      ((W.map (Int.castRingHom ℚ))⁄(AlgebraicClosure ℚ)).Point p) = p ^ 2)
    (hker : GaloisFactorsThroughFiniteLevel
      (WeierstrassCurve.Affine.Point.galoisRepModuleEnd (K := AlgebraicClosure ℚ) ℚ
        (W.map (Int.castRingHom ℚ)) p)) :
    ((W.map (Int.castRingHom ℚ)).residualGaloisRepOf p hcard₁ hker).IsAbsolutelyIrreducible := by
  haveI := isElliptic_map W hΔ
  have h2 : (2 : ZMod p) ≠ 0 := by
    intro h
    have hdvd : p ∣ 2 := (ZMod.natCast_eq_zero_iff 2 p).mp (by exact_mod_cast h)
    exact hp2 ((Nat.prime_dvd_prime_iff_eq (Fact.out : p.Prime) Nat.prime_two).mp hdvd)
  exact ResidualGaloisRep.isAbsolutelyIrreducible_of_isIrreducible_of_isOdd _ h2
    ((WeierstrassCurve.residualGaloisRepOf_isIrreducible_iff _ p hcard₁ hker).mpr hirr)
    (WeierstrassCurve.residualGaloisRepOf_isOdd _ p hcard₁ hker)

theorem isEquiv_symm {k : Type} [Field k] {ρ₁ ρ₂ : ResidualGaloisRep k}
    (h : ρ₁.IsEquiv ρ₂) : ρ₂.IsEquiv ρ₁ := ⟨(Classical.choice h).symm⟩

theorem isEquiv_trans {k : Type} [Field k]
    {ρ₁ ρ₂ ρ₃ : ResidualGaloisRep k} (h₁ : ρ₁.IsEquiv ρ₂) (h₂ : ρ₂.IsEquiv ρ₃) : ρ₁.IsEquiv ρ₃ :=
  ⟨(Classical.choice h₁).trans (Classical.choice h₂)⟩

theorem exists_isModularModelOfLevel_of_odd_prime (p : ℕ) (hp : p.Prime) (hp2 : p ≠ 2) (hp3 : p = 3)
    (W : WeierstrassCurve ℤ) (hΔ : W.Δ ≠ 0) (hW : W.IsSemistableModel) (hirr : W.ModRepIsIrreducible p)
    (M₀ : ℕ) [NeZero M₀] (hres₀ : W.IsResiduallyModularOfLevel p M₀)
    (hns : p ^ 2 ∣ M₀ →
      ∀ A : ValuationSubring (AlgebraicClosure ℚ), A.LiesOverPrime p →
        ∀ x : Submodule.torsionBy ℤ ((W.map (Int.castRingHom ℚ))⁄(AlgebraicClosure ℚ)).Point p,
          (∀ σ ∈ A.inertiaSubgroupIn ℚ, σ • x = x) → x = 0)
    (hM₀3 : ∀ q : ℕ, q.Prime → q ≠ p → ¬ q ^ 3 ∣ M₀) :
    ∃ N' : ℕ, W.IsModularModelOfLevel N' ∧ (∀ ℓ : ℕ, ℓ.Prime → (ℓ : ℤ) ∣ W.Δ → ℓ ∣ N') ∧
      (∀ q : ℕ, q.Prime → ¬ q ^ 3 ∣ N') ∧ (p ∣ N' ∧ ¬ p ^ 2 ∣ N') := by
  haveI : Fact p.Prime := ⟨hp⟩

  have hcard : ∀ n : ℕ, Nat.card (Submodule.torsionBy ℤ
      ((W.map (Int.castRingHom ℚ))⁄(AlgebraicClosure ℚ)).Point ((p ^ n : ℕ) : ℤ)) = (p ^ n) ^ 2 :=
    fun n => card_torsionBy W hΔ (pow_ne_zero n hp.ne_zero)
  have hcard₁ : Nat.card (Submodule.torsionBy ℤ
      ((W.map (Int.castRingHom ℚ))⁄(AlgebraicClosure ℚ)).Point p) = p ^ 2 :=
    card_torsionBy W hΔ hp.ne_zero
  haveI hell : (W.map (Int.castRingHom ℚ)).IsElliptic := isElliptic_map W hΔ
  have hker : GaloisFactorsThroughFiniteLevel
      (WeierstrassCurve.Affine.Point.galoisRepModuleEnd (K := AlgebraicClosure ℚ) ℚ
        (W.map (Int.castRingHom ℚ)) p) :=
    WeierstrassCurve.galoisRepModuleEnd_factorsThroughFiniteLevel (W.map (Int.castRingHom ℚ)) p

  have hp𝒪 : (p : ℤ_[p]) ∈ IsLocalRing.maximalIdeal ℤ_[p] := by
    rw [PadicInt.maximalIdeal_eq_span_p]; exact Ideal.mem_span_singleton_self _
  haveI : Finite (IsLocalRing.ResidueField ℤ_[p]) :=
    Finite.of_equiv _ (PadicInt.residueField (p := p)).symm.toEquiv
  let ι : ZMod p →+* IsLocalRing.ResidueField ℤ_[p] := (PadicInt.residueField (p := p)).symm.toRingHom

  have habs : (((W.map (Int.castRingHom ℚ)).residualGaloisRepOf p hcard₁ hker).baseChangeAlong
      ι).IsAbsolutelyIrreducible :=
    (residualGaloisRepOf_isAbsolutelyIrreducible W p hp2 hΔ hirr hcard₁ hker).baseChangeAlong ι

  obtain ⟨𝒪', _o1, _o2, _o3, _o4, _o5, _o6, _o7, _o8, _o9, _hinj, hp𝒪', S, hS, hpS, hbadS, N, _instN, hNS, hNS2, hN3S, hNpo, hNpf, hN, θ, hθ, T, _i1, _i2, _i3, _i4, _i5,
    _i6, _i7, _i8, ⟨HD⟩, hP⟩ := WeierstrassCurve.exists_finite_extension_heckeGaloisRepDatum_patchingDatum_of_isResiduallyModular_of_level_of_inertia_moves_torsion_of_eq_three_capped_of_not_cube_dvd p hp2 hp3 W hΔ hW hirr M₀ hres₀ hns hM₀3 hp𝒪

  have hN0 : N ≠ 0 := NeZero.ne N
  have hN3 : ∀ q : ℕ, q.Prime → ¬ q ^ 3 ∣ N := by
    intro q hq h
    have hqN : q ∣ N := (dvd_pow_self q three_ne_zero).trans h
    by_cases hqp : q = p
    · rw [hqp] at h hqN
      by_cases hc : W.IsGoodPrimeFor p ∧ (p : ℤ) ∣ W.apOfModel p
      · exact hNpf hc.1 hc.2 hqN
      · exact (hNpo (not_and_or.mp hc)).2 ((pow_dvd_pow p (by norm_num : 2 ≤ 3)).trans h)
    · exact hN3S q (hNS q hq hqN) hqp h
  have hbad' : ∀ ℓ : ℕ, ℓ.Prime → (ℓ : ℤ) ∣ W.Δ → ℓ ∣ N * ∏ q ∈ S.filter (fun q => ¬ q ∣ N), q :=
    fun ℓ hℓ hℓΔ => Blk176Arith.dvd_mul_prod_filter_of_mem (hbadS ℓ hℓ hℓΔ)
  have hN3' : ∀ q : ℕ, q.Prime → ¬ q ^ 3 ∣ N * ∏ q ∈ S.filter (fun q => ¬ q ∣ N), q :=
    Blk176Arith.not_cube_dvd_mul_prod_filter hN0 hS hN3

  have hpN2 : ¬ p ^ 2 ∣ N := fun h2 => by
    by_cases hc : W.IsGoodPrimeFor p ∧ (p : ℤ) ∣ W.apOfModel p
    · exact hNpf hc.1 hc.2 ((dvd_pow_self p two_ne_zero).trans h2)
    · exact (hNpo (not_and_or.mp hc)).2 h2
  have hp1' : p ∣ N * ∏ q ∈ S.filter (fun q => ¬ q ∣ N), q ∧ ¬ p ^ 2 ∣ N * ∏ q ∈ S.filter (fun q => ¬ q ∣ N), q :=
    Blk176Arith.dvd_and_not_sq_dvd_mul_prod_filter hN0 hS hp hpS hpN2
  let ι' : ZMod p →+* IsLocalRing.ResidueField 𝒪' := (IsLocalRing.ResidueField.map (algebraMap ℤ_[p] 𝒪')).comp ι
  have habs' : (((W.map (Int.castRingHom ℚ)).residualGaloisRepOf p hcard₁ hker).baseChangeAlong
      ι').IsAbsolutelyIrreducible :=
    (residualGaloisRepOf_isAbsolutelyIrreducible W p hp2 hΔ hirr hcard₁ hker).baseChangeAlong ι'
  obtain ⟨hPord, hPflat⟩ := hP hcard₁ hker ι' HD
  have hNS' : ∀ q : ℕ, q.Prime → q ∣ N → q ∈ (↑S : Set ℕ) :=
    fun q hq hqN => Finset.mem_coe.mpr (hNS q hq hqN)
  have hresT := CuspForm.HeckeGaloisRepDatum.residual_isEquiv_baseChangeAlong_residualGaloisRepOf p hp2 W hΔ hW hcard₁ hker S hS hpS hbadS hp𝒪' ι' habs' hNS hNS2 hNpo hNpf hθ HD
  obtain ⟨hordT, hflatT⟩ :=
    CuspForm.HeckeGaloisRepDatum.ordinaryCondition_or_flatCondition_of_apOfModel p hp2 W hΔ hW hcard₁ hker S hS hpS hbadS hp𝒪' ι' habs' hNS hNS2 hNpo hNpf hθ HD

  obtain ⟨hEord, hEflat, hWfrob⟩ := WeierstrassCurve.tateModuleRep_baseChangeAlong_condition_and_charpoly_flat_odd p W hΔ hW hcard S hS hpS hbadS hp𝒪'
  have hWres := isEquiv_trans (WeierstrassCurve.tateModuleRep_baseChangeAlong_residual_isEquiv
      (W.map (Int.castRingHom ℚ)) p hcard hcard₁ hker hp𝒪' ι')
    (isEquiv_symm (ResidualGaloisRep.baseChangeAlong_residueFieldMap_algebraMap_self_isEquiv
      (((W.map (Int.castRingHom ℚ)).residualGaloisRepOf p hcard₁ hker).baseChangeAlong ι')))

  by_cases hcase : W.IsGoodPrimeFor p ∧ (p : ℤ) ∣ W.apOfModel p
  ·
    obtain ⟨D⟩ := WeierstrassCurve.nonempty_deformationRingData_flatCondition_of_isSemistableModel p hp2 W hΔ hW hcard₁ hker S hS hpS hbadS hp𝒪' ι' habs' hcase.1 hcase.2
    obtain ⟨φ, -, hφ, hφρ⟩ :=
      GaloisRep.DeformationRingData.exists_surjective_algHom_of_heckeGaloisRepDatum D HD hNS'
        (hflatT hcase.1 hcase.2) hresT
    obtain ⟨M, _m1, _m2, _m3, _m4, hcompat, r, ⟨P⟩⟩ := hPflat hcase.1 hcase.2 D φ hφ hφρ
    exact ⟨_, WeierstrassCurve.isModularModelOfLevel_of_patchingDatum p W hΔ hp𝒪' D hS
      hNS hN HD φ hφ hφρ hcompat P _ (hEflat hp2 hcase.1 hcase.2) hWres hWfrob, hbad', hN3', hp1'⟩
  ·
    have hord : ¬ W.IsGoodPrimeFor p ∨ ¬ (p : ℤ) ∣ W.apOfModel p := not_and_or.mp hcase
    obtain ⟨D⟩ := WeierstrassCurve.nonempty_deformationRingData_ordinaryCondition_of_isSemistableModel p hp2 W hΔ hW hcard₁ hker S hS hpS hbadS hp𝒪' ι' habs' hord
    obtain ⟨φ, -, hφ, hφρ⟩ :=
      GaloisRep.DeformationRingData.exists_surjective_algHom_of_heckeGaloisRepDatum D HD hNS'
        (hordT hord) hresT
    obtain ⟨M, _m1, _m2, _m3, _m4, hcompat, r, ⟨P⟩⟩ := hPord hord D φ hφ hφρ
    exact ⟨_, WeierstrassCurve.isModularModelOfLevel_of_patchingDatum p W hΔ hp𝒪' D hS
      hNS hN HD φ hφ hφρ hcompat P _ (hEord hord) hWres hWfrob, hbad', hN3', hp1'⟩

end W5Red

theorem isModularModelOfExactConductorLevel_of_odd_prime (p : ℕ) (hp : p.Prime) (hp2 : p ≠ 2) (hp3 : p = 3)
    (W : WeierstrassCurve ℤ) (hΔ : W.Δ ≠ 0) (hW : W.IsSemistableModel) (hirr : W.ModRepIsIrreducible p)
    (M₀ : ℕ) [NeZero M₀] (hres₀ : W.IsResiduallyModularOfLevel p M₀)
    (hns : p ^ 2 ∣ M₀ →
      ∀ A : ValuationSubring (AlgebraicClosure ℚ), A.LiesOverPrime p →
        ∀ x : Submodule.torsionBy ℤ ((W.map (Int.castRingHom ℚ))⁄(AlgebraicClosure ℚ)).Point p,
          (∀ σ ∈ A.inertiaSubgroupIn ℚ, σ • x = x) → x = 0)
    (hM₀3 : ∀ q : ℕ, q.Prime → q ≠ p → ¬ q ^ 3 ∣ M₀) :
    W.IsModularModelOfExactConductorLevel := by
  obtain ⟨N', hmod, hbad, hN3, hp1⟩ :=
    W5Red.exists_isModularModelOfLevel_of_odd_prime p hp hp2 hp3 W hΔ hW hirr M₀ hres₀ hns hM₀3
  haveI : Fact p.Prime := ⟨hp⟩

  exact WeierstrassCurve.isModularModelOfExactConductorLevel_of_level_conductorLevel W hΔ
    (WeierstrassCurve.isModularModelOfLevel_conductorLevel_of_not_cube_dvd_of_modRepIsIrreducible_of_not_sq_dvd
      W hW N' p hp2 hirr hp1.2 hmod hbad hN3)

theorem WeierstrassCurve.modularityLiftingAtConductor_threeFive_of_level_of_inertia_moves_torsion_of_eq_three_of_not_cube_dvd (p : ℕ) (hp : p = 3)
    (W : WeierstrassCurve ℤ) (hΔ : W.Δ ≠ 0) (hW : W.IsSemistableModel) (hirr : W.ModRepIsIrreducible p)
    (M₀ : ℕ) [NeZero M₀] (hres₀ : W.IsResiduallyModularOfLevel p M₀)
    (hns : p ^ 2 ∣ M₀ →
      ∀ A : ValuationSubring (AlgebraicClosure ℚ), A.LiesOverPrime p →
        ∀ x : Submodule.torsionBy ℤ ((W.map (Int.castRingHom ℚ))⁄(AlgebraicClosure ℚ)).Point p,
          (∀ σ ∈ A.inertiaSubgroupIn ℚ, σ • x = x) → x = 0)

    (hM₀3 : ∀ q : ℕ, q.Prime → q ≠ p → ¬ q ^ 3 ∣ M₀) :
    Mlc1IsModularModelOfExactConductorLevel W := by
  subst hp
  exact isModularModelOfExactConductorLevel_of_odd_prime 3 Nat.prime_three (by decide) rfl W hΔ hW hirr M₀ hres₀ hns hM₀3

import Definitions.Def_CuspForm_Newforms
import Definitions.Def_FreyPackage_AtPNewLowering
import Definitions.Def_FreyPackage_IsConductorLevel
import Theorems.Thm_FreyPackage_atPNewLowering
import Theorems.Thm_CuspForm_newformBadPrimeCoeff
import Theorems.Thm_FreyCurve_isPeuRamifieeAt_odd_of_integralForm
import Theorems.Thm_FreyPackage_not_isGoodPrimeFor_of_isIntegralModelOf_freyCurve

set_option autoImplicit false

noncomputable section

open scoped CongruenceSubgroup

namespace CuspForm

private theorem exists_isNewform_descent_aux :
    ∀ N : ℕ, 0 < N → ∀ f : CuspForm (CongruenceSubgroup.Gamma0 N) 2, f.IsNormalizedEigenform →
      ∃ (M : ℕ) (_ : M ∣ N) (g : CuspForm (CongruenceSubgroup.Gamma0 M) 2), g.IsNewform ∧
        ∀ ℓ : ℕ, ℓ.Prime → ¬ ℓ ∣ N → qCoeff g ℓ = qCoeff f ℓ := by
  intro N
  induction N using Nat.strong_induction_on with
  | _ N IH =>
    intro hN f hf
    by_cases hnew : ∀ M : ℕ, M ∣ N → M ≠ N → ¬ GoodEigensystemOccursAt f M
    · exact ⟨N, dvd_refl N, f, ⟨hf, hnew⟩, fun _ _ _ => rfl⟩
    · push Not at hnew
      obtain ⟨M, hMN, hMne, g, hg, hgf⟩ := hnew
      have hM0 : 0 < M := Nat.pos_of_dvd_of_pos hMN hN
      have hMlt : M < N := lt_of_le_of_ne (Nat.le_of_dvd hN hMN) hMne
      obtain ⟨M', hM'M, h, hhnew, hhg⟩ := IH M hMlt hM0 g hg
      refine ⟨M', hM'M.trans hMN, h, hhnew, fun ℓ hℓ hℓN => ?_⟩
      have hℓM : ¬ ℓ ∣ M := fun hd => hℓN (hd.trans hMN)
      rw [hhg ℓ hℓ hℓM, hgf ℓ hℓ hℓN]

theorem exists_isNewform_descent {N : ℕ} [NeZero N] (f : CuspForm (CongruenceSubgroup.Gamma0 N) 2)
    (hf : f.IsNormalizedEigenform) :
    ∃ (M : ℕ) (_ : M ∣ N) (g : CuspForm (CongruenceSubgroup.Gamma0 M) 2), g.IsNewform ∧
      ∀ ℓ : ℕ, ℓ.Prime → ¬ ℓ ∣ N → qCoeff g ℓ = qCoeff f ℓ :=
  exists_isNewform_descent_aux N (Nat.pos_of_ne_zero (NeZero.ne N)) f hf

end CuspForm

namespace FreyPackage

noncomputable local instance instDecEqQbarNo3aAsm :
    DecidableEq (AlgebraicClosure ℚ) := Classical.decEq _

private theorem _root_.FreyPackage.modularRepOfNewLevelLE_of_modularRepOfLevel (P : FreyPackage) {N : ℕ} (hN : 0 < N)
    (h : P.ModularRepOfLevel N) :
    ∃ M : ℕ, M ∣ N ∧ 0 < M ∧ P.ModularRepOfNewLevelLE N M := by
  haveI : NeZero N := ⟨hN.ne'⟩
  obtain ⟨f, W, 𝔪, hf, hW, h𝔪, hp𝔪, hcong⟩ := h
  obtain ⟨M, hMN, g, hgnew, hgf⟩ := exists_isNewform_descent f hf
  refine ⟨M, hMN, Nat.pos_of_dvd_of_pos hMN hN, g, W, 𝔪, hgnew, hW, h𝔪, hp𝔪, ?_⟩
  intro ℓ hℓ hℓW hℓN hℓp
  obtain ⟨a, ha, ha𝔪⟩ := hcong ℓ hℓ hℓW hℓN hℓp
  exact ⟨a, ha.trans (hgf ℓ hℓ hℓN).symm, ha𝔪⟩

private theorem _root_.FreyPackage.modularRepOfLevel_of_modularRepOfNewLevelLE_self (P : FreyPackage) {M : ℕ}
    (h : P.ModularRepOfNewLevelLE M M) : P.ModularRepOfLevel M := by
  obtain ⟨g, W, 𝔪, hgnew, hW, h𝔪, hp𝔪, hcong⟩ := h
  exact ⟨g, W, 𝔪, hgnew.isNormalizedEigenform, hW, h𝔪, hp𝔪, hcong⟩

private theorem _root_.FreyPackage.modularRepOfLevelNewAt_of_modularRepOfNewLevelLE_self (P : FreyPackage) {M q : ℕ}
    (hALL : CuspForm.NewformBadPrimeCoeff M) (hq : q.Prime) (hqM : q ∣ M)
    (hsq : ¬ q ^ 2 ∣ M) (h : P.ModularRepOfNewLevelLE M M) :
    P.ModularRepOfLevelNewAt M q := by
  obtain ⟨g, W, 𝔪, hgnew, hW, h𝔪, hp𝔪, hcong⟩ := h
  refine ⟨g, W, 𝔪, ⟨hgnew.isNormalizedEigenform, hW, h𝔪, hp𝔪, hcong⟩, ?_⟩
  exact (hALL g hgnew q hq hqM).1 hsq

private theorem _root_.FreyPackage.modularRepOfNewLevelLE_self_of_isConductorLevel (P : FreyPackage) {N M : ℕ}
    (hN : P.IsConductorLevel N) (h : P.ModularRepOfNewLevelLE N M) :
    P.ModularRepOfNewLevelLE M M := by
  obtain ⟨g, W, 𝔪, hgnew, hW, h𝔪, hp𝔪, hcong⟩ := h
  refine ⟨g, W, 𝔪, hgnew, hW, h𝔪, hp𝔪, fun ℓ hℓ hgood hℓM hℓp => ?_⟩
  by_cases hℓN : ℓ ∣ N
  · exact absurd hgood
      (P.not_isGoodPrimeFor_of_isIntegralModelOf_freyCurve hW hℓ (hN.support ℓ hℓ hℓN))
  · exact hcong ℓ hℓ hgood hℓN hℓp

set_option linter.unusedVariables false in

private theorem _root_.FreyPackage.level_lowering_at_p_of_citations_of_conductorLevel₁₆ (P : FreyPackage) {N : ℕ}
    (hAtP : P.AtPNewLowering)
    (hALL : ∀ M : ℕ, M ∣ N → CuspForm.NewformBadPrimeCoeff M)
    (hcond : P.IsConductorLevel N)
    (hpN : P.p ∣ N)
    (hirr : GaloisRepIsIrreducible (K := AlgebraicClosure ℚ) ℚ P.freyCurve P.p)
    (hmod : P.ModularRepOfLevel N) :
    ∃ M : ℕ, M ∣ N ∧ ¬ P.p ∣ M ∧ P.ModularRepOfLevel M := by
  have hN : 0 < N := hcond.pos

  have hM₁sq : ¬ P.p ^ 2 ∣ N := hcond.sq_not_dvd P.pp

  obtain ⟨M₀, hM₀N, hM₀pos, hnewLE⟩ :=
    P.modularRepOfNewLevelLE_of_modularRepOfLevel hN hmod

  have hnew₀ : P.ModularRepOfNewLevelLE M₀ M₀ :=
    P.modularRepOfNewLevelLE_self_of_isConductorLevel hcond hnewLE
  by_cases hpM₀ : P.p ∣ M₀
  ·
    have hM₀sq : ¬ P.p ^ 2 ∣ M₀ := fun h => hM₁sq (h.trans hM₀N)
    set N₀ := M₀ / P.p with hN₀def
    have hN₀q : N₀ * P.p = M₀ := Nat.div_mul_cancel hpM₀
    have hN₀pos : 0 < N₀ := Nat.div_pos (Nat.le_of_dvd hM₀pos hpM₀) P.pp.pos
    have hpN₀ : ¬ P.p ∣ N₀ := by
      intro h
      exact hM₀sq (by rw [pow_two, ← hN₀q]; exact mul_dvd_mul h dvd_rfl)
    have hnewAt : P.ModularRepOfLevelNewAt (N₀ * P.p) P.p := by
      rw [hN₀q]
      exact P.modularRepOfLevelNewAt_of_modularRepOfNewLevelLE_self
        (hALL M₀ hM₀N) P.pp hpM₀ hM₀sq hnew₀

    have hp2 : P.p ≠ 2 := by have := P.hp5; omega
    haveI : Fact P.p.Prime := ⟨P.pp⟩
    have hpeu : P.freyCurve.IsPeuRamifieeAt P.p P.p :=
      FreyCurve.isPeuRamifieeAt_odd_of_integralForm P hp2

    have hmodN₀ : P.ModularRepOfLevel N₀ := hAtP N₀ hN₀pos hpN₀ hirr hpeu hnewAt
    have hN₀dvd : N₀ ∣ N := (show N₀ ∣ M₀ from ⟨P.p, hN₀q.symm⟩).trans hM₀N
    exact ⟨N₀, hN₀dvd, hpN₀, hmodN₀⟩
  ·
    exact ⟨M₀, hM₀N, hpM₀,
      P.modularRepOfLevel_of_modularRepOfNewLevelLE_self hnew₀⟩

end FreyPackage

end

open WeierstrassCurve WeierstrassCurve.Affine WeierstrassCurve.Affine.Point

theorem FreyPackage.level_lowering_at_p_of_conductorLevel (P : FreyPackage) {N : ℕ} (hcond : P.IsConductorLevel N) (hpN : P.p ∣ N)
    (hirr : GaloisRepIsIrreducible (K := AlgebraicClosure ℚ) ℚ P.freyCurve P.p)
    (hmod : P.ModularRepOfLevel N) :
    ∃ M : ℕ, M ∣ N ∧ ¬ P.p ∣ M ∧ P.ModularRepOfLevel M :=
  P.level_lowering_at_p_of_citations_of_conductorLevel₁₆
    P.atPNewLowering (fun M _ => CuspForm.newformBadPrimeCoeff M) hcond hpN hirr hmod

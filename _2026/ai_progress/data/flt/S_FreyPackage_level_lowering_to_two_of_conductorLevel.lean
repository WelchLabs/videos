import Theorems.Thm_FreyPackage_level_lowering_odd_prime_of_conductorLevel
import Theorems.Thm_FreyPackage_level_lowering_at_p_of_conductorLevel
import Theorems.Thm_FreyPackage_freyGaloisRep_isUnramifiedAt
import Theorems.Thm_ModularForm_S2_Gamma0_2_eq_zero
import Theorems.Thm_ModularForm_S2_Gamma0_one_eq_zero
import Definitions.Def_FreyPackage_IsConductorLevel

set_option autoImplicit false

open WeierstrassCurve WeierstrassCurve.Affine WeierstrassCurve.Affine.Point
open CuspForm ModularFormClass
open scoped CongruenceSubgroup

namespace FreyPackage

lemma dvd_two_of_squarefree_of_forall_prime_eq_two₁₆ {N : ℕ} (hsq : Squarefree N)
    (h : ∀ q : ℕ, q.Prime → q ∣ N → q = 2) : N ∣ 2 := by
  rcases eq_or_ne N 1 with rfl | hN1
  · exact one_dvd 2
  obtain ⟨q, hq, hqN⟩ := Nat.exists_prime_and_dvd hN1
  obtain rfl := h q hq hqN
  obtain ⟨N', rfl⟩ := hqN
  rcases eq_or_ne N' 1 with rfl | hN'1
  · norm_num
  · exfalso
    obtain ⟨r, hr, hrN'⟩ := Nat.exists_prime_and_dvd hN'1
    obtain rfl := h r hr (Dvd.dvd.mul_left hrN' 2)
    exact Nat.squarefree_iff_prime_squarefree.mp hsq 2 Nat.prime_two
      (mul_dvd_mul_left 2 hrN')

private theorem _root_.FreyPackage.exists_modularRepOfLevel_dvd_two_of_conductorLevel₁₆ (P : FreyPackage)
    (hirr : GaloisRepIsIrreducible (K := AlgebraicClosure ℚ) ℚ P.freyCurve P.p) :
    ∀ N : ℕ, P.IsConductorLevel N → P.ModularRepOfLevel N →
      ∃ M : ℕ, 0 < M ∧ M ∣ 2 ∧ P.ModularRepOfLevel M := by
  intro N
  induction N using Nat.strong_induction_on with
  | _ N ih =>
    intro hcond hmod
    by_cases hodd : ∃ q : ℕ, q.Prime ∧ q ≠ 2 ∧ q ≠ P.p ∧ q ∣ N
    ·
      obtain ⟨q, hq, hq2, hqp, hqN⟩ := hodd
      obtain ⟨M, hMN, hqM, hmodM⟩ :=
        P.level_lowering_odd_prime_of_conductorLevel hcond hq hq2 hqp hqN hirr hmod
          (P.freyGaloisRep_isUnramifiedAt hq hq2 hqp)
      have hM0 : 0 < M := Nat.pos_of_ne_zero fun h => by
        subst h; exact hcond.pos.ne' (Nat.eq_zero_of_zero_dvd hMN)
      have hMlt : M < N :=
        lt_of_le_of_ne (Nat.le_of_dvd hcond.pos hMN) fun h => hqM (h ▸ hqN)
      exact ih M hMlt (hcond.of_dvd hMN hM0) hmodM
    · by_cases hpN : P.p ∣ N
      ·
        obtain ⟨M, hMN, hpM, hmodM⟩ := P.level_lowering_at_p_of_conductorLevel hcond hpN hirr hmod
        have hM0 : 0 < M := Nat.pos_of_ne_zero fun h => by
          subst h; exact hcond.pos.ne' (Nat.eq_zero_of_zero_dvd hMN)
        have hMlt : M < N :=
          lt_of_le_of_ne (Nat.le_of_dvd hcond.pos hMN) fun h => hpM (h ▸ hpN)
        exact ih M hMlt (hcond.of_dvd hMN hM0) hmodM
      ·

        refine ⟨N, hcond.pos,
          dvd_two_of_squarefree_of_forall_prime_eq_two₁₆ hcond.squarefree ?_, hmod⟩
        intro q hq hqN
        by_contra hq2
        rcases eq_or_ne q P.p with rfl | hqp
        · exact hpN hqN
        · exact hodd ⟨q, hq, hq2, hqp, hqN⟩

end FreyPackage

theorem ModularForm.S2_Gamma0_eq_zero_of_dvd_two₁₆ {M : ℕ} (hM0 : 0 < M) (hM2 : M ∣ 2)
    (f : CuspForm (CongruenceSubgroup.Gamma0 M) 2) : f = 0 := by
  have hMle : M ≤ 2 := Nat.le_of_dvd (by norm_num) hM2
  interval_cases M
  · exact ModularForm.S2_Gamma0_one_eq_zero f
  · exact ModularForm.S2_Gamma0_2_eq_zero f

theorem FreyPackage.level_lowering_to_two_of_conductorLevel (P : FreyPackage)
    (hirr : GaloisRepIsIrreducible (K := AlgebraicClosure ℚ) ℚ P.freyCurve P.p)
    {N : ℕ} (hcond : P.IsConductorLevel N) (hmod : P.ModularRepOfLevel N) :
    ∃ f : CuspForm (CongruenceSubgroup.Gamma0 2) 2, f ≠ 0 := by
  obtain ⟨M, hM0, hM2, hmodM⟩ :=
    P.exists_modularRepOfLevel_dvd_two_of_conductorLevel₁₆ hirr N hcond hmod
  obtain ⟨f, W, 𝔪, hf, -⟩ := hmodM
  exact absurd (ModularForm.S2_Gamma0_eq_zero_of_dvd_two₁₆ hM0 hM2 f) hf.ne_zero

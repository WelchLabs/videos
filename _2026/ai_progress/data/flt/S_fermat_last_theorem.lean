import Mathlib.NumberTheory.FLT.Basic
import Theorems.Thm_FLT_fermatLastTheorem

theorem fermat_last_theorem (n : ℕ) (hn : 3 ≤ n) (a b c : ℕ) (ha : 0 < a) (hb : 0 < b) (hc : 0 < c) : a ^ n + b ^ n ≠ c ^ n :=
  FLT.fermatLastTheorem n hn a b c ha.ne' hb.ne' hc.ne'

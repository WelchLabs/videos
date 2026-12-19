import Theorems.Thm_FreyPackage_fermatLastTheoremFor_of_five_le

set_option autoImplicit false

theorem FLT.fermatLastTheorem : FermatLastTheorem := by
  apply FermatLastTheorem.of_odd_primes
  intro p pp p_odd
  by_cases hp5 : 5 ≤ p
  · exact FreyPackage.fermatLastTheoremFor_of_five_le p pp hp5
  · have hp2 := pp.two_le
    interval_cases p
    · exact absurd p_odd (by decide)
    · exact fermatLastTheoremThree
    · exact absurd pp (by decide)

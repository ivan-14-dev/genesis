from fractions import Fraction

from genesis.external import check


def test_a_wrong_sum_is_corrected_and_carried_forward():
    r = check.check("First, 12 * 7 = 84. Then 84 + 10 = 94. Then 94 / 2 = 46. The answer is 46.")
    assert r["claimed"] == 46 and r["answer"] == 47 and r["wrong"] == ["94 / 2 = 46, right 47"]


def test_a_chain_of_several_numbers_is_read_whole():
    r = check.check("$$\n24 - 2 - 14 + 28 - 5 = 31\n$$\nThe answer is **31**.")
    assert r["answer"] == 31 and not r["wrong"] and r["calculations"] == 1


def test_latex_products_and_text_units():
    r = check.check(r"12 \text{ dollars/day} \times 2 \text{ weeks} \times 7 = 168. The answer is 168")
    assert r["answer"] == 168 and not r["wrong"]


def test_an_error_reused_later_is_fixed_everywhere():
    r = check.check("3 * 4 = 13\n13 + 1 = 14\nThe answer is 14")
    assert r["answer"] == 13 and r["wrong"] == ["3 * 4 = 13, right 12", "13 + 1 = 14, right 13"]
    assert check.check("1/2 + 1/4 = 0.75. The answer is 0.75")["answer"] == Fraction(3, 4)

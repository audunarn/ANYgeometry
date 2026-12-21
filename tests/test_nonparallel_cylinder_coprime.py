"""Exact coprimality witnesses for the round-cylinder chart polynomials."""
from fractions import Fraction
from math import isqrt

from anygeometry import r4_legacy_nonparallel_cylinders as legacy


def test_specialisation_moduli_are_primes_with_the_required_root_exponent():
    for p in legacy._SPLIT_PRIMES:
        assert p > 2 and p % 4 == 3
        assert all(p % i for i in range(2, isqrt(p)+1))


def test_bad_images_do_not_certify_coprimality(monkeypatch):
    monkeypatch.setattr(legacy, "_SPLIT_PRIMES", (7,))
    field = legacy._Q()
    x = [Fraction(0), Fraction(1)]
    for poly in ([Fraction(1, 7), Fraction(1)], [Fraction(1), Fraction(7)], [Fraction(7), Fraction(1)]):
        assert not legacy._proved_coprime(field, x, poly)
        assert legacy._pgcd(field, x, poly) == [Fraction(1)]
    # A common factor specialising to a constant must never disappear silently.
    common = [Fraction(1), Fraction(7)]
    assert legacy._pgcd(field, common, [Fraction(0), *common]) == [Fraction(1, 7), Fraction(1)]
    assert legacy._pgcd(field, [], x) == x
    assert legacy._pgcd(field, [], []) == []


def test_tower_witness_and_repeated_roots(monkeypatch):
    field, s, t = legacy._tower(Fraction(2), Fraction(3))
    one = field.lift(1)
    left, right = [s, one], [t, one]
    assert legacy._proved_coprime(field, left, right)
    square = [field.lift(2), field.scale(s, 2), one]
    assert not legacy._proved_coprime(field, square, left)
    assert legacy._squarefree(field, square) == left
    monkeypatch.setattr(legacy, "_SPLIT_PRIMES", (7,))  # 3 has no square root
    assert not legacy._proved_coprime(field, left, right)
    assert legacy._pgcd(field, left, right) == [one]


def test_real_prime_specialisations(monkeypatch):
    prime = legacy._SPLIT_PRIMES[0]
    monkeypatch.setattr(legacy, "_SPLIT_PRIMES", (prime,))
    field = legacy._Q()
    x = [Fraction(0), Fraction(1)]
    for poly in ([Fraction(1), Fraction(prime)], [Fraction(1, prime), Fraction(1)]):
        assert not legacy._proved_coprime(field, poly, x)
    nested, _, _ = legacy._tower(Fraction(prime-1), Fraction(prime))
    assert legacy._specialise(nested, prime) is None  # inner root of -1 is impossible
    ramified, s, _ = legacy._tower(Fraction(prime), Fraction(1))
    assert legacy._specialise(ramified, prime)(s) == 0
    assert legacy._proved_coprime(ramified, [s, ramified.lift(1)], [ramified.lift(1)]*2)


def test_gcd_matches_exact_division_over_all_tower_shapes(monkeypatch):
    from random import Random
    random = Random(1729)
    for g, h in ((1, 4), (2, 1), (1, 3), (2, 8), (2, 3)):
        field, s, t = legacy._tower(Fraction(g), Fraction(h))

        def coefficient():
            return field.add(field.scale(s, Fraction(random.randint(-5, 5), 3)),
                             field.scale(t, Fraction(random.randint(-5, 5), 7)))

        for degree in range(1, 5):
            p = [coefficient() for _ in range(degree)] + [field.lift(1)]
            q = [coefficient() for _ in range(5-degree)] + [field.lift(1)]
            common = [coefficient(), field.lift(1)]
            for factor in ([field.lift(1)], common):
                a, b = legacy._pmul(field, p, factor), legacy._pmul(field, q, factor)
                with monkeypatch.context() as patch:
                    patch.setattr(legacy, "_SPLIT_PRIMES", ())
                    expected = legacy._pgcd(field, a, b)
                assert legacy._pgcd(field, a, b) == expected

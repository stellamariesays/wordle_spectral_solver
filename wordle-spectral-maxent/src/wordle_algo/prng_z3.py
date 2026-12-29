from __future__ import annotations
from typing import Optional, Sequence, Tuple

try:
    import z3
    HAS_Z3 = True
except ImportError:
    HAS_Z3 = False


class Xorshift128PlusZ3:
    """Recovers 128-bit PRNG state (s0, s1) from observed modulo-N word indices."""

    @staticmethod
    def step_concrete(s0: int, s1: int) -> Tuple[int, int]:
        mask = (1 << 64) - 1
        x = s0 & mask
        y = s1 & mask
        s0_next = y
        x ^= (x << 23) & mask
        x ^= (x >> 17)
        x ^= y ^ (y >> 26)
        return s0_next, x & mask

    def solve_state(
        self, observed: Sequence[Optional[int]], pool_size: int
    ) -> Optional[Tuple[int, int]]:
        if not HAS_Z3:
            raise RuntimeError("z3-solver is not installed. Run: pip install z3-solver")

        solver = z3.Solver()
        s0 = z3.BitVec("s0", 64)
        s1 = z3.BitVec("s1", 64)
        cur0, cur1 = s0, s1

        for idx in observed:
            x, y = cur0, cur1
            cur0 = y
            x = x ^ (x << 23)
            x = x ^ z3.LShR(x, 17)
            x = x ^ y ^ z3.LShR(y, 26)
            cur1 = x
            if idx is not None:
                solver.add(z3.URem(cur1, pool_size) == int(idx))

        if solver.check() != z3.sat:
            return None
        model = solver.model()
        return model[s0].as_long(), model[s1].as_long()

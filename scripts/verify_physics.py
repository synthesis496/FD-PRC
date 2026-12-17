import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "tests"))

import test_physics

TESTS = [
    ("Limit Cycle Bounded", test_physics.test_limit_cycle_map_is_bounded),
    ("Dissipation Bounded", test_physics.test_dissipative_evolution_keeps_state_finite_and_normalized),
    ("Complex Modes Stable", test_physics.test_complex_mode_dynamics_are_stable),
    ("Mirror Involution", test_physics.test_mirror_folding_is_an_involution),
    ("Fibonacci Timing", test_physics.test_fibonacci_time_injection_is_bounded_and_nonconstant),
    ("Healing Converges", test_physics.test_healing_converges_toward_reference_and_stays_normalized),
]


def run_test(name, test_fn):
    try:
        test_fn()
    except AssertionError as error:
        print(f"{name:<25} | FAIL: {error}")
        return False
    print(f"{name:<25} | PASS")
    return True


def main():
    print(f"{'Physics Check':<25} | Status")
    print("-" * 35)
    results = [run_test(name, fn) for name, fn in TESTS]
    return 0 if all(results) else 1


if __name__ == "__main__":
    sys.exit(main())

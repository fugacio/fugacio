import jax
import jax.numpy as jnp
import pytest

from fugacio.sim.flowsheet import tear_solve_with_info


def test_anderson_backtracks_nonfinite_full_step_and_preserves_implicit_derivatives():
    # At x=0, the full step 4*log(4) crosses the logarithm's domain boundary.
    # The backtracked point converges to the exact root x=theta-1.
    def solve(theta):
        return tear_solve_with_info(
            lambda x, t: x + 4 * jnp.log(t - x),
            jnp.array(0.0),
            theta,
            method="anderson",
            tol=1e-11,
        )

    result = jax.jit(solve)(4.0)
    assert result.report.converged and result.value == pytest.approx(3.0, abs=1e-10)
    assert 1 < result.report.iterations < 20
    derivative = jax.jit(jax.grad(lambda t: solve(t).value))(4.0)
    assert derivative == pytest.approx(1.0, abs=1e-10)
    assert jax.jvp(lambda t: solve(t).value, (4.0,), (2.0,))[1] == pytest.approx(2.0)
    assert jax.grad(jax.grad(lambda t: solve(t).value))(4.0) == pytest.approx(0.0, abs=1e-10)


def test_anderson_exhausted_search_and_initially_converged_point_have_honest_reports():
    failed = jax.jit(
        lambda: tear_solve_with_info(
            lambda x, t: jnp.where(x == 0, t, jnp.nan),
            jnp.array(0.0),
            jnp.array(1.0),
            method="anderson",
            max_iter=4,
        )
    )()
    assert not failed.report.converged
    assert failed.report.iterations == 1
    assert failed.value == pytest.approx(1.0)  # a plain pass, after every shorter step
    exact = tear_solve_with_info(
        lambda x, t: x + 4 * jnp.log(t - x),
        jnp.array(3.0),
        jnp.array(4.0),
        method="anderson",
        max_iter=0,
    )
    assert exact.report.converged and exact.report.iterations == 0


def test_anderson_keeps_what_it_learned_close_to_the_solution():
    # A step of 1e-8 is small, but it still says how the loop responds.
    rates = jnp.linspace(0.5, 0.98, 6)

    def loop(x, theta):
        return rates * x + (1 - rates) * theta

    result = tear_solve_with_info(loop, jnp.zeros(6), jnp.ones(6), tol=1e-12, atol=1e-14)
    assert result.report.converged
    assert int(result.report.iterations) < 25  # It took 37 without the memory.


def test_a_strongly_coupled_loop_with_a_kink_converges_in_a_few_passes():
    # Nearly everything returns, and the last two entries repeat others, as phase flows do.
    keep = jnp.array([0.995, 0.97, 0.9, 0.5])
    feed = jnp.array([0.01, 0.3, 2.0, 5.0])

    def loop(x, theta):
        lost = 0.1 * jnp.maximum(x[3] - 8.0, 0.0)
        n = keep * x[:4] + theta * feed + lost * jnp.array([0.0, 0.2, 0.3, -0.5])
        return jnp.concatenate([n, n[:2]])

    result = tear_solve_with_info(loop, jnp.ones(6), 1.0, tol=1e-10)
    assert result.report.converged and result.report.iterations < 20
    assert jnp.allclose(loop(result.value, 1.0), result.value, rtol=1e-9)

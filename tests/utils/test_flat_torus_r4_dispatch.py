# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the CC-by-NC license found in the
# LICENSE file in the root directory of this source tree.

import unittest
from unittest.mock import patch

import torch
import torch.autograd.forward_ad as fwAD

from flow_matching.utils.manifolds import FlatTorus, Manifold


class TestFlatTorusDispatchAndFastPathGuards(unittest.TestCase):
    """Tests for FlatTorus dispatch, half-precision result dtypes, and fast-path guards."""

    def _jvp_calls(self, m: FlatTorus) -> int:
        x0 = torch.tensor([[0.1, 6.2], [3.0, 1.0]], dtype=torch.float64)
        x1 = torch.tensor([[6.2, 0.1], [1.0, 3.0]], dtype=torch.float64)
        a = torch.full((2, 1), 0.3, dtype=torch.float64)
        with patch.object(
            Manifold,
            "_jvp_geodesic_and_velocity",
            autospec=True,
            side_effect=Manifold._jvp_geodesic_and_velocity,
        ) as spy:
            m.geodesic_and_velocity(x0, x1, a, torch.ones_like(a))
        return spy.call_count

    def test_closed_form_dispatch_for_subclasses_and_instance_overrides(self) -> None:
        """Verify subclass and instance expmap/logmap overrides dispatch cleanly."""

        class Trivial(FlatTorus):
            pass

        class CustomExp(FlatTorus):
            def expmap(self, x: torch.Tensor, u: torch.Tensor) -> torch.Tensor:
                return super().expmap(x, u)

        class CustomLog(FlatTorus):
            def logmap(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
                return super().logmap(x, y)

        self.assertEqual(self._jvp_calls(FlatTorus()), 0)
        self.assertEqual(self._jvp_calls(Trivial()), 0)
        self.assertEqual(self._jvp_calls(CustomExp()), 1)
        self.assertEqual(self._jvp_calls(CustomLog()), 1)
        m = FlatTorus()
        setattr(m, "expmap", lambda x, u: FlatTorus.expmap(m, x, u))
        self.assertEqual(self._jvp_calls(m), 1)
        delattr(m, "expmap")
        self.assertEqual(self._jvp_calls(m), 0)

    def test_instance_logmap_override_keeps_closed_form(self) -> None:
        """Instance logmap overrides must stay on the closed form (no JVP/vmap fallback)."""
        m = FlatTorus()
        calls = {"n": 0}

        def counting_logmap(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
            calls["n"] += 1
            return FlatTorus.logmap(m, x, y)

        setattr(m, "logmap", counting_logmap)
        x0 = torch.tensor([[0.1, 6.2], [3.0, 1.0]], dtype=torch.float64)
        x1 = torch.tensor([[6.2, 0.1], [1.0, 3.0]], dtype=torch.float64)
        a = torch.full((2, 1), 0.3, dtype=torch.float64)
        with patch.object(
            Manifold,
            "_jvp_geodesic_and_velocity",
            autospec=True,
            side_effect=Manifold._jvp_geodesic_and_velocity,
        ) as spy:
            x_t, dx_t = m.geodesic_and_velocity(x0, x1, a, torch.ones_like(a))
        self.assertEqual(spy.call_count, 0)
        self.assertEqual(calls["n"], 1)
        x_ref, dx_ref = FlatTorus().geodesic_and_velocity(x0, x1, a, torch.ones_like(a))
        torch.testing.assert_close(x_t, x_ref, rtol=0.0, atol=0.0)
        torch.testing.assert_close(dx_t, dx_ref, rtol=0.0, atol=0.0)

    def test_half_geodesic_keeps_eager_result_dtypes(self) -> None:
        """0-D and mixed-dtype coefficients must preserve PyTorch eager result dtypes."""
        m = FlatTorus()
        for dt in (torch.float16, torch.bfloat16):
            x0 = torch.tensor([[0.05, 6.25]], dtype=dt)
            x1 = torch.tensor([[6.25, 0.05]], dtype=dt)
            cases = (
                (torch.tensor(0.5), torch.tensor(1.0), dt, dt),
                (
                    torch.tensor(0.5, dtype=torch.float64),
                    torch.tensor(1.0, dtype=torch.float64),
                    dt,
                    dt,
                ),
                (
                    torch.full((1, 1), 0.5, dtype=dt),
                    torch.ones(1, 1),
                    dt,
                    torch.float32,
                ),
                (
                    torch.full((1, 1), 0.5),
                    torch.ones(1, 1),
                    torch.float32,
                    torch.float32,
                ),
            )
            for a, da, xt_dtype, dxt_dtype in cases:
                x_t, dx_t = m.geodesic_and_velocity(x0, x1, a, da)
                self.assertEqual((x_t.dtype, dx_t.dtype), (xt_dtype, dxt_dtype))
                _, dx_ref = m.geodesic_and_velocity(
                    x0.double(), x1.double(), a.double(), da.double()
                )
                if dxt_dtype in (torch.float16, torch.bfloat16):
                    torch.testing.assert_close(
                        dx_t, dx_ref.to(dxt_dtype), rtol=0.0, atol=0.0
                    )
                else:
                    torch.testing.assert_close(
                        dx_t, dx_ref.to(dxt_dtype), rtol=1e-6, atol=1e-6
                    )

    def test_overridden_logmap_is_used_by_no_grad_dist(self) -> None:
        """Both subclass and instance logmap overrides must be called by no-grad dist."""
        calls = {"n": 0}

        class CountingLog(FlatTorus):
            def logmap(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
                calls["n"] += 1
                return super().logmap(x, y)

        x = torch.tensor([[0.05, 6.25]])
        y = torch.tensor([[6.25, 0.05]])
        for m in (CountingLog(), FlatTorus()):
            if type(m) is FlatTorus:

                def inst_log(
                    p: torch.Tensor, q: torch.Tensor, _m: FlatTorus = m
                ) -> torch.Tensor:
                    calls["n"] += 1
                    return FlatTorus.logmap(_m, p, q)

                setattr(m, "logmap", inst_log)
            calls["n"] = 0
            with torch.no_grad():
                m.dist(x, y)
            self.assertGreater(calls["n"], 0)

    def test_fast_dist_path_never_runs_when_gradients_are_tracked(self) -> None:
        """A NaN in an unselected row must not poison the gradient of a shared input."""
        m = FlatTorus()
        y = torch.tensor([[1.0, 2.0], [float("nan"), 0.0]])
        expected = torch.tensor([[-1.0, -2.0]]) / 5.0**0.5
        x = torch.zeros(1, 2, requires_grad=True)
        m.dist(x, y)[0].backward()
        torch.testing.assert_close(x.grad, expected)
        g = torch.func.grad(lambda p: m.dist(p, y)[0])(torch.zeros(1, 2))
        torch.testing.assert_close(g, expected)
        with fwAD.dual_level():
            out = m.dist(fwAD.make_dual(torch.zeros(1, 2), torch.ones(1, 2)), y)
            tangent = fwAD.unpack_dual(out).tangent
        assert tangent is not None
        torch.testing.assert_close(tangent[0], expected.sum())

    def test_half_geodesic_point_rounding_to_two_pi_wraps_to_zero(self) -> None:
        """Half-precision geodesic points rounding up to dtype(2*pi) must wrap to 0.0."""
        m = FlatTorus()
        x0 = torch.tensor([[6.27734375]], dtype=torch.float16)
        x1 = torch.tensor([[0.00390625]], dtype=torch.float16)
        a = torch.full((1, 1), 0.5, dtype=torch.float16)
        x_t, _ = m.geodesic_and_velocity(x0, x1, a, torch.ones_like(a))
        self.assertEqual(x_t.dtype, torch.float16)
        self.assertEqual(x_t.item(), 0.0)


if __name__ == "__main__":
    unittest.main()

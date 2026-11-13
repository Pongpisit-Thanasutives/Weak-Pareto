"""Cases with independent analytic reference solutions for branch validation."""
import numpy as np
from scipy.special import erfcx

from reproduce.revision_branches import exact_decay, modal_field, field_error
from reproduce.revision_prediction import DOMAIN, TRUE, nonlinear_pece, solve_linear


def test_subunit_inversion_has_the_known_half_order_solution():
    t = np.linspace(0., 1., 15)
    decay = 0.42
    np.testing.assert_allclose(exact_decay(t, .5, decay), erfcx(decay*np.sqrt(t)),
                               rtol=2e-11, atol=3e-13)


def test_superunit_inversion_with_zero_initial_rate_matches_the_modal_series():
    t = np.linspace(0., 1., 17)
    x = np.arange(32)*2*np.pi/32
    modes = [(1,1.,.2), (3,.5,-.1)]
    reference = modal_field(t,x,modes,1.65,1.7,.12,reference=True)
    predicted = modal_field(t,x,modes,1.65,1.7,.12)
    assert field_error(predicted,reference) < 1e-12


def test_prediction_integrator_resolves_integer_and_fractional_linear_fields():
    t = np.linspace(0., 1., 160)
    x = DOMAIN*np.arange(48)/48
    for alpha in (.82, 1., 1.65):
        model = dict(TRUE,alpha=alpha)
        exact = solve_linear(t,x,model)
        assert field_error(nonlinear_pece(t,x,model),exact) < 4e-6

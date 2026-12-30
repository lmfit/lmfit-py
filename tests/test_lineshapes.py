"""Tests for lineshape functions."""

import inspect

import numpy as np
from numpy.testing import (assert_allclose, assert_almost_equal,
                           assert_array_equal)
import pytest
from scipy.stats import lognorm

import lmfit
from lmfit.lineshapes import not_zero, tiny


@pytest.mark.parametrize('expon', [1.0, 100.0, 172.0, 180.0, 1000.0])
@pytest.mark.parametrize('amplitude', [2.0, -2.0])
def test_pearson7_normalization(expon, amplitude):
    """Compare Pearson VII with a scaled Student distribution."""
    from scipy.stats import t

    center, sigma = 1.2, 0.7
    x = np.linspace(center - sigma, center + sigma, 101)
    degrees = 2*expon - 1
    expected = amplitude*t.pdf(x, degrees, loc=center,
                               scale=sigma/np.sqrt(degrees))
    actual = lmfit.lineshapes.pearson7(x, amplitude, center, sigma, expon)
    np.testing.assert_allclose(actual, expected, rtol=1e-11, atol=1e-300)
    actual_center = lmfit.lineshapes.pearson7(center, amplitude, center,
                                              sigma, expon)
    expected_center = amplitude*t.pdf(center, degrees, loc=center,
                                      scale=sigma/np.sqrt(degrees))
    np.testing.assert_allclose(actual_center, expected_center, rtol=1e-11)


@pytest.mark.parametrize('sigma', [1.0e-8, 1.0, 100.0, 342.0, 350.0, 1000.0])
@pytest.mark.parametrize('amplitude', [2.0, -2.0])
def test_students_t_normalization(sigma, amplitude):
    """Compare Student peaks with SciPy across the gamma overflow boundary."""
    from scipy.stats import t

    center = 1.2
    x = np.linspace(center - 5, center + 5, 101)
    expected = amplitude*t.pdf(x, sigma, loc=center)
    actual = lmfit.lineshapes.students_t(x, amplitude, center, sigma)
    np.testing.assert_allclose(actual, expected, rtol=1e-11)
    actual_center = lmfit.lineshapes.students_t(center, amplitude, center, sigma)
    expected_center = amplitude*t.pdf(center, sigma, loc=center)
    np.testing.assert_allclose(actual_center, expected_center, rtol=1e-11)


@pytest.mark.parametrize(
    "value, expected_result",
    [(1, 1.0), (-1, -1.0), (0, tiny), (-0, -tiny)])
def test_not_zero(value, expected_result):
    """Test that not_zero gives the expected results"""
    assert_almost_equal(not_zero(value), expected_result)


@pytest.mark.parametrize('storage', ['array', 'readonly', 'view'])
@pytest.mark.parametrize('clipped', [False, True])
def test_lognormal_preserves_input(storage, clipped):
    """Clipping uses a local copy, including for views and read-only arrays."""
    values = [-1.0, 0.0, tiny/2, 0.5, 2.0] if clipped else [0.5, 1.0, 2.0]
    x = np.array(values)
    if storage == 'view':
        parent = np.column_stack((x, np.full_like(x, 42.0)))
        parent_original = parent.copy()
        x = parent[:, 0]
    elif storage == 'readonly':
        x.setflags(write=False)
    original = x.copy()
    amplitude, center, sigma = 2.5, 0.2, 0.8
    expected_x = np.array([tiny, tiny, tiny, 0.5, 2.0]) if clipped else original
    expected = amplitude*lognorm.pdf(expected_x, s=sigma, scale=np.exp(center))

    result = lmfit.lineshapes.lognormal(x, amplitude, center, sigma)

    assert_allclose(result, expected)
    assert_array_equal(x, original)
    if storage == 'view':
        assert_array_equal(parent, parent_original)
    if storage == 'readonly':
        assert not x.flags.writeable


@pytest.mark.parametrize("lineshape", lmfit.lineshapes.functions)
def test_no_ZeroDivisionError_and_finite_output(lineshape):
    """Tests for finite output and ZeroDivisionError is not raised."""
    xvals = np.linspace(0, 10, 100)

    func = getattr(lmfit.lineshapes, lineshape)
    assert callable(func)
    sig = inspect.signature(func)

    # set the following function arguments:
    #   x = xvals
    #   center = 0.5*(max(xvals)-min(xvals))
    #   center1 = 0.25*(max(xvals)-min(xvals))
    #   center2 = 0.75*(max(xvals)-min(xvals))
    #   form = default value (i.e., 'linear' or 'bose')
    xvals_mid_range = xvals.mean()
    zero_pars = [par_name for par_name in sig.parameters.keys() if par_name
                 not in ('x', 'form')]

    for par_zero in zero_pars:
        fnc_args = []
        for par in sig.parameters.keys():
            if par == 'x':
                fnc_args.append(xvals)
            elif par == 'center':
                fnc_args.append(0.5*xvals_mid_range)
            elif par == 'center1':
                fnc_args.append(0.25*xvals_mid_range)
            elif par == 'center2':
                fnc_args.append(0.75*xvals_mid_range)
            elif par == par_zero:
                fnc_args.append(0.0)
            else:
                fnc_args.append(sig.parameters[par].default)

        fnc_output = func(*fnc_args)
        assert len(xvals) == len(fnc_output)
        assert np.all(np.isfinite(fnc_output))


COMPLEX_LINESHAPES = ('complex_constant',)


@pytest.mark.parametrize("lineshape", lmfit.lineshapes.functions)
def test_x_float_value(lineshape):
    """Test lineshapes when x is not an array but a float."""
    xval = 7.0

    func = getattr(lmfit.lineshapes, lineshape)
    sig = inspect.signature(func)

    fnc_args = [xval]

    for par in [par_name for par_name in sig.parameters.keys()
                if par_name != 'x']:
        fnc_args.append(sig.parameters[par].default)

    fnc_output = func(*fnc_args)
    if lineshape in COMPLEX_LINESHAPES:
        assert isinstance(fnc_output, complex)
    else:
        assert isinstance(fnc_output, float)


rising_form = ['erf', 'logistic', 'atan', 'arctan', 'linear', 'unknown']


@pytest.mark.parametrize("form", rising_form)
@pytest.mark.parametrize("lineshape", ['step', 'rectangle'])
def test_form_argument_step_rectangle(form, lineshape):
    """Test 'form' argument for step- and rectangle-functions."""
    xvals = np.linspace(0, 10, 100)

    func = getattr(lmfit.lineshapes, lineshape)
    sig = inspect.signature(func)

    fnc_args = [xvals]
    for par in [par_name for par_name in sig.parameters.keys()
                if par_name != 'x']:
        if par == 'form':
            fnc_args.append(form)
        else:
            fnc_args.append(sig.parameters[par].default)

    if form == 'unknown':
        msg = r"Invalid value .* for argument .*; should be one of .*"
        with pytest.raises(ValueError, match=msg):
            func(*fnc_args)
    else:
        fnc_output = func(*fnc_args)
        assert len(fnc_output) == len(xvals)


@pytest.mark.parametrize('form', rising_form)
@pytest.mark.parametrize('lineshape', ['step', 'rectangle'])
def test_value_step_rectangle(form, lineshape):
    """Test values at mu1/mu2 for step- and rectangle-functions."""
    func = getattr(lmfit.lineshapes, lineshape)
    # at position mu1 we should be at A/2
    assert_almost_equal(func(0), 0.5)
    # for a rectangular shape we have the same at mu2
    if lineshape == 'rectangle':
        assert_almost_equal(func(1), 0.5)


thermal_form = ['bose', 'maxwell', 'fermi', 'Bose-Einstein', 'unknown']


@pytest.mark.parametrize("form", thermal_form)
def test_form_argument_thermal_distribution(form):
    """Test 'form' argument for thermal_distribution function."""
    xvals = np.linspace(0, 10, 100)

    func = lmfit.lineshapes.thermal_distribution
    sig = inspect.signature(lmfit.lineshapes.thermal_distribution)

    fnc_args = [xvals]
    for par in [par_name for par_name in sig.parameters.keys()
                if par_name != 'x']:
        if par == 'form':
            fnc_args.append(form)
        else:
            fnc_args.append(sig.parameters[par].default)

    if form == 'unknown':
        msg = r"Invalid value .* for argument .*; should be one of .*"
        with pytest.raises(ValueError, match=msg):
            func(*fnc_args)
    else:
        fnc_output = func(*fnc_args)
        assert len(fnc_output) == len(xvals)


def test_bose_near_center():
    """bose() must not lose precision for x close to center."""
    for dx in (1e-8, 1e-12, 1e-15):
        val = lmfit.lineshapes.bose(dx, amplitude=1.0, center=0.0, kt=1.0)
        assert val == pytest.approx(1.0/dx - 0.5, rel=1e-12)


def test_bose_model():
    """Test 'bose' Model """
    xdat = np.linspace(0, 300, 100)
    ytrue = lmfit.lineshapes.bose(xdat, amplitude=15, center=-4.0, kt=26.3)
    ydat = ytrue + np.random.normal(size=len(xdat), scale=0.4)

    model = lmfit.models.BoseModel()
    params = model.make_params(amplitude={'value': 10, 'min': 0},
                               center={'value': -2, 'max': -0.001},
                               kt={'value': 15, 'min': 0})

    result = model.fit(ydat, params, x=xdat)

    assert result.nfev > 10
    assert result.nfev < 500
    assert result.chisqr > 3
    assert result.chisqr < 300
    assert result.errorbars
    assert result.params['amplitude'].value > 12.0
    assert result.params['amplitude'].value < 20.0
    assert result.params['amplitude'].stderr > 0.4
    assert result.params['amplitude'].stderr < 2.0
    assert result.params['center'].value > -8.0
    assert result.params['center'].value < -1.0
    assert result.params['center'].stderr > 0.002
    assert result.params['center'].stderr < 0.4


def test_fermi_model():
    """Test 'fermi' Model """
    xdat = np.linspace(0, 300, 100)
    ytrue = lmfit.lineshapes.fermi(xdat, amplitude=15, center=123.0, kt=26.3)
    ydat = ytrue + np.random.normal(size=len(xdat), scale=0.4)

    model = lmfit.models.FermiModel()
    params = model.make_params(amplitude={'value': 10, 'min': 0},
                               center={'value': 100, 'min': 0},
                               kt={'value': 15, 'min': 0})

    result = model.fit(ydat, params, x=xdat)

    assert result.nfev > 10
    assert result.nfev < 500
    assert result.chisqr > 3
    assert result.chisqr < 300
    assert result.errorbars
    assert result.params['amplitude'].value > 12.0
    assert result.params['amplitude'].value < 20.0
    assert result.params['amplitude'].stderr > 0.02
    assert result.params['amplitude'].stderr < 1.0
    assert result.params['center'].value > 110.0
    assert result.params['center'].value < 150.0
    assert result.params['center'].stderr > 0.2
    assert result.params['center'].stderr < 3.0


@pytest.mark.parametrize("center, sigma, gamma",
                         [(1.0, 0.7, 1.3), (0.0, 1.0, 20.0), (0.0, 0.05, 3.0)])
def test_expgaussian_far_from_center(center, sigma, gamma):
    """Test that expgaussian stays finite far below the center.

    exp(gamma*(center - x)) overflowed there and multiplied by
    erfc(...) = 0 gave nan.
    """
    from scipy.stats import exponnorm

    xvals = np.linspace(center - 1000, center + 1000, 401)
    yvals = lmfit.lineshapes.expgaussian(xvals, 2.0, center, sigma, gamma)
    expected = 2.0 * exponnorm.pdf(xvals, 1.0/(gamma*sigma), center, sigma)
    assert np.all(np.isfinite(yvals))
    np.testing.assert_allclose(yvals, expected, rtol=1e-10, atol=1e-300)


def test_dho_numerical_stability():
    """dho() must avoid cancellation near x=0, at large |x|, and for small |x/gamma|."""
    # Exact small-|x/gamma| limit: (amplitude*sigma/pi) * 4*gamma*center/(center**2+sigma**2)**2
    # with relative correction O(x/gamma, x**2).
    for x, gamma in ((1e-6, 1e6), (1e-6, 1e9), (-1e-6, 1e9), (-1e-6, 1e10)):
        expected = (1.0 / np.pi) * 4.0 * gamma / 4.0
        val_scalar = lmfit.lineshapes.dho(x, amplitude=1.0, center=1.0, sigma=1.0, gamma=gamma)
        val_array = lmfit.lineshapes.dho(np.array([x]), amplitude=1.0, center=1.0, sigma=1.0, gamma=gamma)
        assert isinstance(val_scalar, float)
        assert val_scalar == pytest.approx(expected, rel=1e-10)
        assert_allclose(val_array, [expected], rtol=1e-10)

    # Small gamma with |x| == gamma must not snap to the x=0 limit
    x_small = 1e-8
    g_small = 1e-8
    expected_pos = (1.0 / np.pi) * (4.0 * x_small / ((x_small - 1.0)**2 + 1.0) / ((x_small + 1.0)**2 + 1.0)) / (1.0 - np.exp(-1.0))
    expected_neg = (1.0 / np.pi) * (-4.0 * x_small / ((-x_small - 1.0)**2 + 1.0) / ((-x_small + 1.0)**2 + 1.0)) / (1.0 - np.exp(1.0))
    assert lmfit.lineshapes.dho(x_small, gamma=g_small) == pytest.approx(expected_pos, rel=1e-12)
    assert lmfit.lineshapes.dho(-x_small, gamma=g_small) == pytest.approx(expected_neg, rel=1e-12)

    # Large |x| tail must not cancel lm - lp to zero
    x_large = 1e9
    expected_tail = (1.0 / np.pi) * 4.0 / (x_large**3)
    assert lmfit.lineshapes.dho(x_large, amplitude=1.0, center=1.0, sigma=1.0, gamma=1.0) == pytest.approx(expected_tail, rel=1e-12)

    # Large negative x must stay finite (0.0) without overflow warnings
    x_neg = np.array([-1000.0, -5000.0])
    x_neg.setflags(write=False)
    res_neg = lmfit.lineshapes.dho(x_neg, amplitude=1.0, center=1.0, sigma=1.0, gamma=1.0)
    assert_array_equal(res_neg, np.zeros_like(x_neg))

"""Tests for saving/loading Models and ModelResults."""

import base64
import inspect
import json
import os
import time

import numpy as np
from numpy.testing import assert_allclose, assert_array_equal
import pytest

import lmfit
from lmfit import Parameters
from lmfit.lineshapes import gaussian, lorentzian
from lmfit.model import (Model, ModelResult, load_model, load_modelresult,
                         save_model, save_modelresult)
from lmfit.models import (ConstantModel, ExponentialModel, ExpressionModel,
                          GaussianModel, SplineModel, VoigtModel)

y, x = np.loadtxt(os.path.join(os.path.dirname(__file__), '..',
                               'examples', 'NIST_Gauss2.dat')).T

SAVE_MODEL = 'model_1.sav'
SAVE_MODELRESULT = 'modelresult_1.sav'

MODELRESULT_LMFIT_1_0 = 'gauss_modelresult_lmfit100.sav'


def clear_savefile(fname):
    """Remove save files so that tests start fresh."""
    try:
        os.unlink(fname)
    except OSError:
        pass


def wait_for_file(fname, timeout=10):
    """Check whether file is created within certain amount of time."""
    end_time = time.time() + timeout
    while time.time() < end_time:
        if os.path.exists(fname):
            return True
        time.sleep(0.05)
    return False


def create_model_params(x, y):
    """Create the model and parameters."""
    exp_mod = ExponentialModel(prefix='exp_')
    params = exp_mod.guess(y, x=x)

    gauss1 = GaussianModel(prefix='g1_')
    params.update(gauss1.make_params())

    gauss2 = GaussianModel(prefix='g2_')
    params.update(gauss2.make_params())

    params['g1_center'].set(value=105, min=75, max=125)
    params['g1_sigma'].set(value=15, min=3)
    params['g1_amplitude'].set(value=2000, min=10)

    params['g2_center'].set(value=155, min=125, max=175)
    params['g2_sigma'].set(value=15, min=3)
    params['g2_amplitude'].set(value=2000, min=10)

    model = gauss1 + gauss2 + exp_mod
    return model, params


def check_fit_results(result):
    """Check the result of optimization."""
    assert result.nvarys == 8
    assert_allclose(result.chisqr, 1247.528209, rtol=1.0e-5)
    assert_allclose(result.aic, 417.864631, rtol=1.0e-5)

    pars = result.params
    assert_allclose(pars['exp_decay'], 90.950886, rtol=1.0e-5)
    assert_allclose(pars['exp_amplitude'], 99.018328, rtol=1.0e-5)

    assert_allclose(pars['g1_sigma'], 16.672575, rtol=1.0e-5)
    assert_allclose(pars['g1_center'], 107.030954, rtol=1.0e-5)
    assert_allclose(pars['g1_amplitude'], 4257.773192, rtol=1.0e-5)
    assert_allclose(pars['g1_fwhm'], 39.260914, rtol=1.0e-5)
    assert_allclose(pars['g1_height'], 101.880231, rtol=1.0e-5)

    assert_allclose(pars['g2_sigma'], 13.806948, rtol=1.0e-5)
    assert_allclose(pars['g2_center'], 153.270101, rtol=1.0e-5)
    assert_allclose(pars['g2_amplitude'], 2493.417703, rtol=1.0e-5)
    assert_allclose(pars['g2_fwhm'], 32.512878, rtol=1.0e-5)
    assert_allclose(pars['g2_height'], 72.045593, rtol=1.0e-5)


def test_save_load_model():
    """Save/load Model, now always asserting that dill is available."""
    # create/save Model and perform some tests
    model, _pars = create_model_params(x, y)
    save_model(model, SAVE_MODEL)

    file_exists = wait_for_file(SAVE_MODEL, timeout=10)
    assert file_exists

    with open(SAVE_MODEL) as fh:
        text = fh.read()
    assert 1000 < len(text) < 2500

    # load the Model, perform fit and assert results
    saved_model = load_model(SAVE_MODEL)
    params = saved_model.make_params()

    params['exp_decay'].set(100)
    params['exp_amplitude'].set(100)
    params['g1_center'].set(105, min=75, max=125)
    params['g1_sigma'].set(15, min=3)
    params['g1_amplitude'].set(2000, min=10)

    params['g2_center'].set(155, min=125, max=175)
    params['g2_sigma'].set(15, min=3)
    params['g2_amplitude'].set(2000, min=10)

    result = saved_model.fit(y, params, x=x)
    check_fit_results(result)

    clear_savefile(SAVE_MODEL)


@pytest.mark.filterwarnings('error:Setting the shape on a NumPy array:DeprecationWarning')
def test_save_load_modelresult():
    """Save/load ModelResult now always asserting that dill is available."""
    # create model, perform fit, save ModelResult and perform some tests
    model, params = create_model_params(x, y)
    result = model.fit(y, params, x=x)
    save_modelresult(result, SAVE_MODELRESULT)

    file_exists = wait_for_file(SAVE_MODELRESULT, timeout=10)
    assert file_exists

    text = ''
    with open(SAVE_MODELRESULT) as fh:
        text = fh.read()
    assert 12000 < len(text) < 60000

    # load the saved ModelResult from file and compare results
    result_saved = load_modelresult(SAVE_MODELRESULT)
    assert result_saved.residual is not None
    assert_array_equal(result_saved.covar, result.covar)
    check_fit_results(result_saved)

    clear_savefile(SAVE_MODEL)


def test_save_load_modelresult_as_text():
    """Save/load ModelResult as text (not filename)."""
    # create model, perform fit, save ModelResult and perform some tests
    model, params = create_model_params(x, y)
    result = model.fit(y, params, x=x)
    save_modelresult(result, SAVE_MODELRESULT)

    file_exists = wait_for_file(SAVE_MODELRESULT, timeout=10)
    assert file_exists

    text = ''
    with open(SAVE_MODELRESULT) as fh:
        text = fh.read()
    assert 12000 < len(text) < 60000

    # load the saved ModelResult from text and compare results
    result_saved = load_modelresult(text)
    assert result_saved.residual is not None
    check_fit_results(result_saved)

    clear_savefile(SAVE_MODEL)


def test_load_legacy_modelresult():
    """Load legacy ModelResult."""
    fname = os.path.join(os.path.dirname(__file__), MODELRESULT_LMFIT_1_0)
    result_saved = load_modelresult(fname)
    assert result_saved is not None


def test_saveload_modelresult_attributes():
    """Test for restoring all attributes of the ModelResult."""
    model, params = create_model_params(x, y)
    result = model.fit(y, params, x=x)
    save_modelresult(result, SAVE_MODELRESULT)

    time.sleep(0.25)
    file_exists = wait_for_file(SAVE_MODELRESULT, timeout=10)
    assert file_exists
    time.sleep(0.25)

    loaded = load_modelresult(SAVE_MODELRESULT)

    assert len(result.data) == len(loaded.data)
    assert_allclose(result.data, loaded.data)

    for pname in result.params.keys():
        assert_allclose(result.init_params[pname].value,
                        loaded.init_params[pname].value)

    clear_savefile(SAVE_MODELRESULT)


def test_saveload_modelresult_exception():
    """Make sure the proper exceptions are raised when needed."""
    model, _pars = create_model_params(x, y)
    save_model(model, SAVE_MODEL)

    with pytest.raises(AttributeError, match=r'needs saved ModelResult'):
        load_modelresult(SAVE_MODEL)
    clear_savefile(SAVE_MODEL)


@pytest.mark.parametrize("method", ['leastsq', 'nelder', 'powell', 'cobyla',
                                    'cobyqa', 'bfgs', 'lbfgsb',
                                    'differential_evolution', 'brute',
                                    'basinhopping', 'ampgo', 'shgo',
                                    'dual_annealing', 'direct'])
def test_saveload_modelresult_roundtrip(method):
    """Test for modelresult.loads()/dumps() and repeating that."""
    def mfunc(x, a, b):
        return a * (x-b)

    model = Model(mfunc)
    params = model.make_params(a=0.1, b=3.0)
    params['a'].set(min=.01, max=1, brute_step=0.01)
    params['b'].set(min=.01, max=3.1, brute_step=0.01)

    np.random.seed(2020)
    xx = np.linspace(-5, 5, 201)
    yy = 0.5 * (xx - 0.22) + np.random.normal(scale=0.01, size=xx.size)

    result1 = model.fit(yy, params=params, x=xx, method=method)

    result2 = ModelResult(model, Parameters())
    result2.loads(result1.dumps(), funcdefs={'mfunc': mfunc})

    result3 = ModelResult(model, Parameters())
    result3.loads(result2.dumps(), funcdefs={'mfunc': mfunc})

    assert result3 is not None
    assert_allclose(result2.params['a'], 0.5, rtol=1.0e-2)
    assert_allclose(result2.params['b'], 0.22, rtol=1.0e-2)
    assert_allclose(result3.params['a'], 0.50, rtol=1.0e-2)
    assert_allclose(result3.params['b'], 0.22, rtol=1.0e-2)


def test_saveload_modelresult_roundtrip_user_expr_function():
    """Test for modelresult.loads()/dumps() for a model with user defined expr function."""

    def mfunc(x, a, b):
        return a * (x-b)

    def expr_func(x):
        return 3 * x

    model = Model(mfunc)
    params = Parameters(usersyms={"expr_func": expr_func})
    params.add("a", min=.01, max=1)
    params.add("b", min=.01, max=3.1)
    params.add("c", expr="expr_func(a)")

    np.random.seed(2020)
    xx = np.linspace(-5, 5, 201)
    yy = 0.5 * (xx - 0.22) + np.random.normal(scale=0.01, size=xx.size)

    result1 = model.fit(yy, params=params, x=xx)

    result2 = ModelResult(model, Parameters())
    result2.loads(result1.dumps(), funcdefs={'mfunc': mfunc, 'expr_func': expr_func})

    assert result1.userfcn == result2.userfcn
    assert result1.params == result2.params
    assert result1.init_params == result2.init_params
    assert set(result1.params._asteval.symtable) == set(result2.params._asteval.symtable)


def test_saveload_modelresult_eval_uncertainty():
    """Test for ModelResult.loads() and eval_uncertainty
    GH Issue #909

    """
    savefile = 'modres_x.txt'
    x = np.linspace(-10, 10, 201)
    amp, cen, wid = 3.4, 1.8, 0.5

    y = amp * np.exp(-(x-cen)**2 / (2*wid**2)) / (np.sqrt(2*np.pi)*wid)
    y += np.random.normal(size=x.size, scale=0.01)

    gmod = GaussianModel()
    result = gmod.fit(y, x=x, amplitude=5, center=2, sigma=1)
    save_modelresult(result, savefile)
    time.sleep(0.25)

    result2 = load_modelresult(savefile)

    dymod = result2.eval_uncertainty()

    assert len(dymod) == len(x)
    assert dymod.sum() > 0.
    os.unlink(savefile)


def test_saveload_modelresult_expression_model():
    """Test for ModelResult.loads()/dumps() for ExpressionModel.

    * make sure that the loaded ModelResult has `init_params` and `init_fit`.

    """
    savefile = 'expr_modres.txt'
    x = np.linspace(-10, 10, 201)
    amp, cen, wid = 3.4, 1.8, 0.5

    y = amp * np.exp(-(x-cen)**2 / (2*wid**2)) / (np.sqrt(2*np.pi)*wid)
    y = y + np.random.normal(size=x.size, scale=0.01)

    gmod = ExpressionModel("amp * exp(-(x-cen)**2 /(2*wid**2))/(sqrt(2*pi)*wid)")
    result = gmod.fit(y, x=x, amp=5, cen=5, wid=1)
    save_modelresult(result, savefile)
    time.sleep(0.25)

    result2 = load_modelresult(savefile)

    assert result2 is not None
    assert result2.residual is not None
    assert result2.init_fit is not None
    assert_allclose((result2.init_fit - result.init_fit).sum() + 1.00, 1.00,
                    rtol=1.0e-2)
    os.unlink(savefile)


def test_saveload_expression_model_init_script(tmp_path):
    """Test save/load of an ExpressionModel that uses its init_script."""
    script = """
def mycurve(x, amp, cen, sig):
    return amp * exp(-(x-cen)**2 / (2*sig**2))
"""
    x = np.linspace(-10, 10, 201)
    y = 3.4 * np.exp(-(x-1.8)**2 / (2*0.5**2))

    mod = ExpressionModel('mycurve(x, height, mid, wid)', init_script=script)
    result = mod.fit(y, x=x, height=5, mid=1, wid=1)

    model_file = tmp_path / 'expr_model.sav'
    save_model(mod, model_file)
    mod2 = load_model(model_file)
    assert_allclose(mod2.eval(result.params, x=x), result.best_fit)
    assert mod2.init_script == script

    result_file = tmp_path / 'expr_modres.sav'
    save_modelresult(result, result_file)
    result2 = load_modelresult(result_file)
    assert_allclose(result2.best_fit, result.best_fit)
    assert_allclose(result2.init_fit, result.init_fit)


def test_saveload_modelresult_spline_model():
    """Test for ModelResult.loads()/dumps() for Spline Model.

    The spline model is a special case with a possibly indefinite
    amount of arguments. This is a problem for model parsing and
    as a workaround, the number of knots was increased to 100 as
    discussed in https://github.com/lmfit/lmfit-py/issues/985.
    """
    number_of_knots = 80
    model_file = 'spline_modelresult.sav'
    xx = np.linspace(-10, 10, 100)
    yy = 0.6*np.exp(-(xx**2)/(1.3**2))

    spl_model = SplineModel(xknots=np.linspace(-10, 10, number_of_knots))
    params = spl_model.guess(yy, xx)
    result = spl_model.fit(yy, params, x=xx)

    save_modelresult(result, model_file)

    time.sleep(0.25)

    result2 = load_modelresult(model_file)

    # accuracy of storing data should be above 12 decimals
    assert_allclose(result.residual, result2.residual, rtol=0, atol=1e-12)
    assert_allclose(list(result.best_values.values()),
                    list(result2.best_values.values()),
                    rtol=0, atol=1e-12)
    assert_allclose(list(result.init_values.values()),
                    list(result2.init_values.values()),
                    rtol=0, atol=1e-12)
    assert_allclose(list(result.values.values()),
                    list(result2.values.values()),
                    rtol=0, atol=1e-12)
    assert_allclose(result.covar, result2.covar, rtol=0, atol=1e-12)
    assert_allclose(result.userargs[0], result2.userargs[0],
                    rtol=0, atol=1e-12)
    assert_allclose(result.userkws["x"], result2.userkws["x"],
                    rtol=0, atol=1e-12)
    for attr in ('best_fit', 'init_fit'):
        val1 = getattr(result, attr)
        val2 = getattr(result2, attr)
        assert_allclose(val1.mean(), val2.mean(), rtol=0.01, atol=0.01)

    for attr in ['aborted', 'aic', 'bic', 'chisqr', 'ci_out', 'col_deriv',
                 'errorbars', 'flatchain', 'ier', 'lmdif_message', 'message',
                 'method', 'nan_policy', 'ndata', 'nfev', 'nfree', 'nvarys',
                 'redchi', 'rsquared', 'scale_covar', 'calc_covar', 'success',
                 'var_names', 'weights', 'user_options']:
        val1 = getattr(result, attr)
        val2 = getattr(result2, attr)
        if val1 is None:
            assert val2 is None
        else:
            assert val1 == val2
    clear_savefile(model_file)


def test_saveload_usersyms():
    """Test save/load of ModelResult with non-trivial user symbols.

    This example uses a VoigtModel, where `wofz()` is used in a constraint
    expression.

    """
    x = np.linspace(0, 20, 501)
    y = gaussian(x, 1.1, 8.5, 2) + lorentzian(x, 1.7, 8.5, 1.5)
    np.random.seed(20)
    y = y + np.random.normal(size=len(x), scale=0.025)

    model = VoigtModel()
    pars = model.guess(y, x=x)
    result = model.fit(y, pars, x=x)

    savefile = 'tmpvoigt_modelresult.sav'
    save_modelresult(result, savefile)

    assert_allclose(result.params['sigma'], 1.075487, rtol=1.0e-5)
    assert_allclose(result.params['center'], 8.489738, rtol=1.0e-5)
    assert_allclose(result.params['height'], 0.557778, rtol=1.0e-5)

    time.sleep(0.25)
    result2 = load_modelresult(savefile)

    assert result2.residual is not None
    assert_allclose(result2.params['sigma'], 1.075487, rtol=1.0e-5)
    assert_allclose(result2.params['center'], 8.489738, rtol=1.0e-5)
    assert_allclose(result2.params['height'], 0.557778, rtol=1.0e-5)


def test_modelresult_summary():
    """Test summary() method of ModelResult.
    """
    x = np.linspace(0, 20, 501)
    y = gaussian(x, 1.1, 8.5, 2) + lorentzian(x, 1.7, 8.5, 1.5)
    np.random.seed(20)
    y = y + np.random.normal(size=len(x), scale=0.025)

    model = VoigtModel()
    pars = model.guess(y, x=x)
    result = model.fit(y, pars, x=x)

    summary = result.summary()

    assert isinstance(summary, dict)

    for attr in ('ndata', 'nvarys', 'nfree', 'chisqr', 'redchi', 'aic',
                 'bic', 'rsquared', 'nfev', 'max_nfev', 'aborted',
                 'errorbars', 'success', 'message', 'lmdif_message', 'ier',
                 'nan_policy', 'scale_covar', 'calc_covar', 'ci_out',
                 'col_deriv', 'flatchain', 'call_kws', 'var_names',
                 'user_options', 'kws', 'init_values', 'best_values'):
        val = summary.get(attr, '__INVALID__')
        assert val != '__INVALID__'

    assert len(json.dumps(summary)) > 100


def test_modelresult_summary_spline_model():
    """Test summary() of a SplineModel fit is JSON-serializable."""
    xx = np.linspace(-10, 10, 100)
    yy = 0.6*np.exp(-(xx**2)/(1.3**2))
    model = SplineModel(xknots=np.linspace(-10, 10, 8))
    result = model.fit(yy, model.guess(yy, xx), x=xx)

    assert len(json.dumps(result.summary())) > 100


def test_load_model_versions():
    """test multiple loading saved models from different
    python and lmfit versions:

    note that providing the model function is important - these
    cannot be transferred between Python versions
    """
    def local_sine(x, amp, freq, shift):
        return amp * np.sin(x*freq + shift)

    x = np.linspace(0, 10, 101)

    for fname in ('sinemodel_py310_lm122.sav',
                  'sinemodel_py311_lm122.sav',
                  'sinemodel_py312_lm122.sav'):
        fpath = os.path.join(os.path.dirname(__file__), 'saved_models', fname)

        mod = load_model(fpath, funcdefs={'mysine': local_sine})
        pars = mod.make_params(amp=2, freq=0.8, shift=0.200)
        y = mod.eval(pars, x=x)
        assert y.max() > 1.55
        assert y.min() < -1.55


def test_load_constantmodel_versions():
    """Test loading saved ConstantModel from different Python versions.

    Regression test for https://github.com/lmfit/lmfit-py/issues/1033 and
    https://github.com/lmfit/lmfit-py/issues/1045 (the file was saved with
    SciPy >= 1.16 and must also load with older SciPy).
    """
    x = np.linspace(0, 10, 50)

    for fname in ('constantmodel_py312.sav',):
        fpath = os.path.join(os.path.dirname(__file__), 'saved_models', fname)
        result = load_modelresult(fpath)
        y = result.eval(x=x)
        assert_allclose(y, 5.0, rtol=1e-5)
        assert_allclose(result.params['c'].value, 5.0, rtol=1e-3)


def assert_funcdefs_by_reference(serialized, importer='lmfit.lineshapes'):
    """Assert that all model functions in a dumped Model/ModelResult are
    saved by reference, with the given `importer`.

    A function saved by value (bytecode, dill '_create_code') cannot be
    loaded with a different Python version (Issue #1033).
    """
    funcdefs = []

    def find_funcdefs(obj):
        if isinstance(obj, dict):
            if isinstance(obj.get('funcdef'), dict):
                funcdefs.append(obj['funcdef'])
            for val in obj.values():
                find_funcdefs(val)
        elif isinstance(obj, list):
            for val in obj:
                find_funcdefs(val)

    find_funcdefs(json.loads(serialized))
    assert len(funcdefs) > 0
    for funcdef in funcdefs:
        assert funcdef['__class__'] == 'Callable'
        assert funcdef['importer'] == importer
        assert b'_create_code' not in base64.b64decode(funcdef['value'])


def test_saveload_constantmodel_no_dill():
    """Test that ConstantModel roundtrips via dumps/loads without dill.

    Regression test for https://github.com/lmfit/lmfit-py/issues/1033
    """
    xx = np.linspace(0, 10, 50)

    # standalone ConstantModel
    model = ConstantModel()
    yy = np.full_like(xx, 5.0)
    result = model.fit(yy, model.make_params(c=5.0), x=xx)

    serialized = result.dumps()
    assert_funcdefs_by_reference(serialized)

    result2 = ModelResult(model, model.make_params())
    result2.loads(serialized)
    assert_allclose(result2.eval(x=xx), result.eval(x=xx), rtol=1e-5)
    assert_allclose(result2.params['c'].value, 5.0, rtol=1e-3)


# ExpressionModel is excluded: it saves its expression string, not a function
BUILTIN_MODELS = sorted(
    {cls for _, cls in inspect.getmembers(lmfit.models, inspect.isclass)
     if issubclass(cls, Model) and cls.__module__ == 'lmfit.models'}
    - {ExpressionModel}, key=lambda cls: cls.__name__)


@pytest.mark.parametrize("model_class", BUILTIN_MODELS,
                         ids=lambda cls: cls.__name__)
def test_builtin_model_function_saved_by_reference(model_class):
    """Test that every built-in Model saves its function by reference.

    SplineModel's function is a method: it has no module-level importer,
    and dill saves it as the model instance and the method name.

    Regression test for https://github.com/lmfit/lmfit-py/issues/1033
    """
    if model_class is SplineModel:
        model = SplineModel(xknots=np.linspace(-5, 5, 8))
        assert_funcdefs_by_reference(model.dumps(), importer=None)
    else:
        assert_funcdefs_by_reference(model_class().dumps())


def test_saveload_spline_model_eval():
    """Test that a loaded SplineModel ModelResult evaluates identically.

    The function is a method of a SplineModel restored with its knots.
    """
    xx = np.linspace(-10, 10, 100)
    yy = 0.6*np.exp(-(xx**2)/(1.3**2))
    model = SplineModel(xknots=np.linspace(-10, 10, 12), prefix='bkg_')
    result = model.fit(yy, model.guess(yy, xx), x=xx)

    result2 = load_modelresult(result.dumps())

    assert isinstance(result2.model.func.__self__, SplineModel)
    assert_array_equal(result2.model.func.__self__.knots, model.knots)
    assert_array_equal(result2.eval(x=xx), result.eval(x=xx))


# SplineModel keeps its knots internal, as in lmfit 1.3.4: they are not in
# best_values/init_values, the repr or the fit report, and the model
# function evaluates the spline from the coefficients alone. This must also
# hold after a save/load round trip.
SPLINE_XX = np.linspace(-10, 10, 100)
SPLINE_YY = 0.6*np.exp(-(SPLINE_XX**2)/(1.3**2))
SPLINE_NAMES = sorted(f'bkg_s{i}' for i in range(15))
SPLINE_REPR = "Model(spline_model, prefix='bkg_')"


def spline_coefs(model, params):
    """Return the spline coefficients as the model function takes them."""
    return {name[len(model.prefix):]: params[name].value
            for name in model.param_names}


def fit_report_model_line(result):
    """Return the line below '[[Model]]' in the fit report."""
    lines = result.fit_report().splitlines()
    return lines[lines.index('[[Model]]') + 1].strip()


@pytest.mark.parametrize('reload', [False, True], ids=['fresh', 'reloaded'])
def test_spline_model_hides_knots(reload):
    """Test that a SplineModel fit does not expose its knots."""
    model = SplineModel(xknots=np.linspace(-10, 10, 15), prefix='bkg_')
    result = model.fit(SPLINE_YY, model.guess(SPLINE_YY, SPLINE_XX),
                       x=SPLINE_XX)
    expected = model.eval(result.params, x=SPLINE_XX)
    if reload:
        result = load_modelresult(result.dumps())

    assert sorted(result.best_values) == SPLINE_NAMES
    assert sorted(result.init_values) == SPLINE_NAMES
    assert repr(result.model) == SPLINE_REPR
    assert fit_report_model_line(result) == SPLINE_REPR
    svals = spline_coefs(result.model, result.params)
    assert_allclose(result.model.func(SPLINE_XX, **svals), expected,
                    rtol=1e-12)


def test_saveload_spline_model_hides_knots(tmp_path):
    """Test that a SplineModel loaded with load_model hides its knots."""
    original = SplineModel(xknots=np.linspace(-10, 10, 15), prefix='bkg_')
    params = original.guess(SPLINE_YY, SPLINE_XX)
    fname = str(tmp_path / 'spline_model.sav')
    save_model(original, fname)
    model = load_model(fname)

    assert sorted(model.make_params()) == SPLINE_NAMES
    assert repr(model) == SPLINE_REPR
    assert_allclose(model.func(SPLINE_XX, **spline_coefs(model, params)),
                    original.eval(params, x=SPLINE_XX), rtol=1e-12)


def test_saveload_composite_spline_model_hides_knots():
    """Test two SplineModels and a Gaussian after a save/load round trip.

    Each SplineModel keeps its own knots and does not expose them.
    """
    model = (SplineModel(xknots=np.linspace(-10, 10, 6), prefix='a_')
             + SplineModel(xknots=np.linspace(-12, 12, 9), prefix='b_')
             + GaussianModel(prefix='g_'))
    yy = 2.0*np.exp(-(SPLINE_XX-1)**2/(2*0.8**2)) + 0.3 + 0.02*SPLINE_XX
    params = model.make_params(g_amplitude=4, g_center=0.5, g_sigma=1)
    result = model.fit(yy, params, x=SPLINE_XX)
    result2 = load_modelresult(result.dumps())

    names = sorted([f'a_s{i}' for i in range(6)]
                   + [f'b_s{i}' for i in range(9)]
                   + ['g_amplitude', 'g_center', 'g_sigma'])
    assert sorted(result2.best_values) == names
    assert sorted(result2.init_values) == names
    expected = ("((Model(spline_model, prefix='a_') + "
                "Model(spline_model, prefix='b_')) + "
                "Model(gaussian, prefix='g_'))")
    assert repr(result2.model) == expected
    assert fit_report_model_line(result2) == expected
    for comp2, comp in zip(result2.model.components[:2],
                           model.components[:2]):
        assert_allclose(comp2.func(SPLINE_XX,
                                   **spline_coefs(comp2, result2.params)),
                        comp.eval(result.params, x=SPLINE_XX), rtol=1e-12)


@pytest.mark.parametrize('save_result', [False, True])
@pytest.mark.parametrize('path_kind', ['relative', 'absolute', 'long'])
@pytest.mark.parametrize('decoy', [False, True])
def test_load_saved_path_preserves_directory(tmp_path, monkeypatch, save_result,
                                             path_kind, decoy):
    """Load the requested Path even when another file has the same basename."""
    monkeypatch.chdir(tmp_path)
    model = lmfit.models.LinearModel(prefix='line_')
    xx = np.linspace(-2, 2, 21)
    result = model.fit(2*xx + 1 + 0.01*np.cos(xx), x=xx,
                       line_slope=1, line_intercept=0)
    saver = save_modelresult if save_result else save_model
    loader = load_modelresult if save_result else load_model
    original = result if save_result else model
    parent = tmp_path / 'results'
    if path_kind == 'long':
        parent = parent / ('a'*120) / ('b'*120)
    parent.mkdir(parents=True)
    target = parent / 'fit.json'
    saver(original, target)
    if decoy:
        other = lmfit.models.LinearModel(prefix='other_')
        if save_result:
            other = other.fit(3*xx - 4, x=xx, other_slope=1,
                              other_intercept=0)
        saver(other, tmp_path / target.name)
    if path_kind == 'relative':
        target = target.relative_to(tmp_path)
    loaded = loader(target)
    if save_result:
        assert loaded.model.prefix == model.prefix
        assert_array_equal(loaded.best_fit, result.best_fit)
        assert_allclose(loaded.chisqr, result.chisqr)
    else:
        assert loaded.prefix == model.prefix
        assert_array_equal(loaded.eval(result.params, x=xx), result.best_fit)

"""Numerical contracts exercised against real optional upstream packages."""

import numpy as np
import pytest
import robustcov as rc


def _reference_and_linear_model():
    from sklearn.linear_model import LinearRegression
    rng = np.random.default_rng(907)
    X = rng.normal(size=(100, 4))
    beta = np.array([1.2, -.7, .4, .9])
    model = LinearRegression().fit(X, 2. + X @ beta)
    contaminated = X.copy()
    contaminated[-10:] += 12.
    return X, model, rc.RobustExplanationReference(max_samples=40).fit(contaminated)


@pytest.mark.parametrize("conditional", [False, True])
def test_real_shap_linear_local_accuracy_and_reference(conditional):
    pytest.importorskip("shap")
    X, model, reference = _reference_and_linear_model()
    np.random.seed(907)
    kwargs = {"nsamples": 200} if conditional else {}
    explainer = rc.make_shap_explainer(
        model, reference, correlation_dependent=conditional, algorithm="linear", **kwargs
    )
    explanation = explainer(X[:3])
    np.testing.assert_allclose(
        explanation.values.sum(axis=1) + explanation.base_values,
        model.predict(X[:3]), rtol=1e-10, atol=1e-10,
    )
    if conditional:
        np.testing.assert_allclose(explainer.mean, reference.location_)
        np.testing.assert_allclose(explainer.cov, reference.covariance_)
    else:
        expected = (X[:3] - reference.background_.mean(axis=0)) * model.coef_
        np.testing.assert_allclose(explanation.values, expected, rtol=1e-12, atol=1e-12)
    assert explainer.robust_reference_ is reference


def test_real_lime_linear_fidelity_and_full_metric():
    pytest.importorskip("lime.lime_tabular")
    X, model, reference = _reference_and_linear_model()
    explainer = rc.make_lime_tabular_explainer(reference, mode="regression", random_state=907)
    explanation = explainer.explain_instance(
        X[0], model.predict, num_features=4, num_samples=2000
    )
    assert explanation.score > .99
    np.testing.assert_allclose(explanation.local_pred, model.predict(X[:1]), atol=.04)
    scaler = explainer.explainer_.scaler
    a, b = scaler.transform(X[:2])
    expected_squared = (X[0] - X[1]) @ reference.precision_ @ (X[0] - X[1])
    assert explainer.distance_metric_(a, b)**2 == pytest.approx(expected_squared, rel=1e-12)


def _torch_kernel(kind, precision, **kwargs):
    from robustcov.gpytorch_kernels import RobustMahalanobisRBFKernel, RobustMahalanobisMaternKernel
    if kind == "rbf":
        return RobustMahalanobisRBFKernel(precision, **kwargs)
    return RobustMahalanobisMaternKernel(precision, nu=kind, **kwargs)


@pytest.mark.parametrize("kind", ["rbf", .5, 1.5, 2.5, np.inf])
@pytest.mark.parametrize("batched", [False, True])
@pytest.mark.parametrize("dtype_name", ["float32", "float64"])
def test_real_gpytorch_kernel_values_diagonals_gradients_and_state(kind, batched, dtype_name):
    torch = pytest.importorskip("torch")
    pytest.importorskip("gpytorch")
    torch.manual_seed(907)
    dtype = getattr(torch, dtype_name)
    batch = torch.Size([2]) if batched else torch.Size([])
    precision = np.array([[2., .3], [.3, .8]])
    kernel = _torch_kernel(kind, precision, batch_shape=batch).to(dtype=dtype)
    kernel.lengthscale = torch.tensor([[[.7]], [[1.3]]], dtype=dtype) if batched else .7
    X = torch.randn(*(tuple(batch) + (5, 2)), dtype=dtype, requires_grad=True)
    Y = torch.randn(*(tuple(batch) + (3, 2)), dtype=dtype)
    actual = kernel(X, Y).to_dense()
    inputs = [(X[i], Y[i], float(kernel.lengthscale[i, 0, 0].detach())) for i in range(2)] if batched else [(X, Y, float(kernel.lengthscale[0, 0].detach()))]
    expected = []
    for a, b, scale in inputs:
        fn = rc.robust_rbf_kernel if kind == "rbf" else rc.robust_matern_kernel
        extra = {} if kind == "rbf" else {"nu": kind}
        expected.append(fn(a.detach().numpy(), b.detach().numpy(), precision=precision, length_scale=scale, **extra))
    expected = np.stack(expected) if batched else expected[0]
    tolerance = 3e-6 if dtype_name == "float32" else 3e-12
    np.testing.assert_allclose(actual.detach().numpy(), expected, rtol=tolerance, atol=tolerance)
    torch.testing.assert_close(kernel(X, X, diag=True), torch.ones(tuple(batch) + (5,), dtype=dtype))
    same_size_Y = X.detach() + .2
    torch.testing.assert_close(
        kernel(X, same_size_Y, diag=True),
        kernel(X, same_size_Y).to_dense().diagonal(dim1=-2, dim2=-1),
        rtol=tolerance, atol=tolerance,
    )
    actual.sum().backward()
    assert torch.isfinite(X.grad).all()
    assert torch.isfinite(kernel.raw_lengthscale.grad).all()
    restored = _torch_kernel(kind, precision, batch_shape=batch).to(dtype=dtype)
    restored.load_state_dict(kernel.state_dict())
    torch.testing.assert_close(restored(X, Y).to_dense(), actual)


@pytest.mark.parametrize("kind", ["rbf", 1.5])
def test_real_gpytorch_exact_gp_training_and_prediction(kind):
    torch = pytest.importorskip("torch")
    gpytorch = pytest.importorskip("gpytorch")
    torch.manual_seed(907)
    t = torch.linspace(-1., 1., 12, dtype=torch.float64)
    X = torch.stack((t, t**2), dim=1)
    y = torch.sin(2*t)
    likelihood = gpytorch.likelihoods.GaussianLikelihood().double()

    class ExactModel(gpytorch.models.ExactGP):
        def __init__(self):
            super().__init__(X, y, likelihood)
            self.mean_module = gpytorch.means.ConstantMean()
            self.covar_module = gpytorch.kernels.ScaleKernel(_torch_kernel(kind, np.eye(2)))

        def forward(self, x):
            return gpytorch.distributions.MultivariateNormal(self.mean_module(x), self.covar_module(x))

    model = ExactModel().double()
    model.train()
    likelihood.train()
    optimizer = torch.optim.Adam(model.parameters(), lr=.05)
    objective = gpytorch.mlls.ExactMarginalLogLikelihood(likelihood, model)
    losses = []
    for _ in range(15):
        optimizer.zero_grad()
        loss = -objective(model(X), y)
        assert torch.isfinite(loss)
        loss.backward()
        assert all(p.grad is None or torch.isfinite(p.grad).all() for p in model.parameters())
        optimizer.step()
        losses.append(float(loss.detach()))
    assert losses[-1] < losses[0]
    model.eval()
    likelihood.eval()
    with torch.no_grad():
        posterior = likelihood(model(X[:4] + .03))
    assert posterior.mean.shape == (4,)
    assert torch.isfinite(posterior.mean).all()
    assert torch.isfinite(posterior.variance).all()
    assert (posterior.variance > 0).all()


@pytest.mark.parametrize("kind", ["rbf", 1.5])
def test_gpytorch_rejects_unsupported_per_feature_ard(kind):
    pytest.importorskip("torch")
    pytest.importorskip("gpytorch")
    with pytest.raises(ValueError, match="ARD"):
        _torch_kernel(kind, np.eye(2), ard_num_dims=2)


def test_gpytorch_matern_rejects_negative_infinity():
    pytest.importorskip("torch")
    pytest.importorskip("gpytorch")
    with pytest.raises(ValueError, match="nu"):
        _torch_kernel(-np.inf, np.eye(2))

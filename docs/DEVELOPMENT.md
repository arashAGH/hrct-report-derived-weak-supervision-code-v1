# Development and package-build checks

The runtime dependencies are listed in `requirements.txt`.

Install the local build frontend before running package-build checks:

```bash
python -m pip install --upgrade pip setuptools wheel
python -m pip wheel --no-deps --no-build-isolation .
```

The `wheel` package is a development/build dependency and is not required by the scientific runtime after installation.

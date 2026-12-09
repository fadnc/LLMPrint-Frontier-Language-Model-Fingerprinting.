# Prebuilt artifact compatibility

V2.2 includes separate scikit-learn 1.6.1 and 1.7.1 slots. The former was trained once using the original V2 recipe, verified official data and cached encoder vectors. The latter was split from the already fitted V2 bundle. Current production loading gates on the exact scikit-learn version before deserializing. The remaining NumPy, SciPy, Joblib and Python build and runtime versions are recorded in the manifest and profile.

Local Python 3.12.10 ran all four production notebooks against scikit-learn 1.6.1 with no fit or fit_transform in the inference path. The 1.7.1 reference exercised the original archive, the parity comparison, and the full scalability matrix.

The Kaggle log shows Python 3.13. The exact selection image, binary dependency combination, and actual hidden scoring run are unverified. The 1.6.1 slot removes the known sklearn version difference when the Kaggle runtime has 1.6.1. Other sklearn versions fail clearly.

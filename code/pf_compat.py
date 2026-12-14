"""Helper shared by the scripts that rebuild fitted values from a pyfixest model."""
import pandas as pd


def county_effects(model):
    """County fixed effects of a fitted pyfixest model as {fips (int): coefficient (float)}.

    pyfixest 0.70 and later return a table with columns variable / code / level / coefficient;
    earlier releases return a nested dict {"C(fips)": {level: coefficient}}. Both are handled.
    A county has an entry exactly when its cells are in the estimation sample (singleton and
    all-zero counties are dropped by the estimator and have none).
    """
    fe = model.fixef()
    if isinstance(fe, pd.DataFrame) or (hasattr(fe, "keys") and "level" in fe.keys() and "coefficient" in fe.keys()):
        f = pd.DataFrame(fe)
        return dict(zip(f["level"].astype(float).astype(int), f["coefficient"].astype(float)))
    out = {}
    for k, v in fe[list(fe)[0]].items():
        k = str(k)
        if "[" in k:
            k = k.split("[")[-1].rstrip("]")
        if k.startswith("T."):
            k = k[2:]
        out[int(float(k))] = float(v)
    return out

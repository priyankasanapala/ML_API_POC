import numpy as np
import pandas as pd

def to_datetime_2d(X):
    if isinstance(X, pd.DataFrame):
        #X-Date column (in series format)
        s=X.iloc[:,0]
    else:
        X=np.asarray(X)
        s=pd.Series(X[:,0])
    s=pd.to_datetime(s, format='mixed', dayfirst=True, errors='coerce')
    # convert series to array and reshape to 2D
    return s.to_numpy().reshape(-1,1)


def datetime_features_2d(X):
    if isinstance(X, pd.DataFrame):
        #X-Date column (in series format)
        s=X.iloc[:,0]
    else:
        X=np.asarray(X)
        s=pd.Series(X[:,0])
    s=pd.to_datetime(s, format='mixed', dayfirst=True, errors='coerce')
    # extract features and reshape to 2D
    features=pd.DataFrame({
        'year': s.dt.year,      
        'month': s.dt.month,
        'day': s.dt.day,
    }).to_numpy()
    return features


from lifelines.utils import concordance_index
from sklearn.metrics import average_precision_score, roc_auc_score, f1_score, recall_score, precision_score, accuracy_score
import numpy as np
from math import sqrt
from sklearn.linear_model import LinearRegression
from scipy import stats

def get_cindex(Y, P):
    return concordance_index(Y, P)


def get_mse(Y, P):
    Y = np.array(Y)
    P = np.array(P)
    return np.average((Y - P) ** 2)


# Prepare for rm2
def get_k(y_obs, y_pred):
    y_obs = np.array(y_obs)
    y_pred = np.array(y_pred)
    return sum(y_obs * y_pred) / sum(y_pred ** 2)


# Prepare for rm2
def squared_error_zero(y_obs, y_pred):
    k = get_k(y_obs, y_pred)
    y_obs = np.array(y_obs)
    y_pred = np.array(y_pred)
    y_obs_mean = np.mean(y_obs)
    upp = sum((y_obs - k * y_pred) ** 2)
    down = sum((y_obs - y_obs_mean) ** 2)

    return 1 - (upp / down)


# Prepare for rm2
def r_squared_error(y_obs, y_pred):
    y_obs = np.array(y_obs)
    y_pred = np.array(y_pred)
    y_obs_mean = np.mean(y_obs)
    y_pred_mean = np.mean(y_pred)
    mult = sum((y_obs - y_obs_mean) * (y_pred - y_pred_mean)) ** 2
    y_obs_sq = sum((y_obs - y_obs_mean) ** 2)
    y_pred_sq = sum((y_pred - y_pred_mean) ** 2)
    return mult / (y_obs_sq * y_pred_sq)


def get_rm2(Y, P):
    r2 = r_squared_error(Y, P)
    r02 = squared_error_zero(Y, P)

    return r2 * (1 - np.sqrt(np.absolute(r2 ** 2 - r02 ** 2)))


def cos_formula(a, b, c):
    ''' formula to calculate the angle between two edges
        a and b are the edge lengths, c is the angle length.
    '''
    res = (a**2 + b**2 - c**2) / (2 * a * b)
    # sanity check
    res = -1. if res < -1. else res
    res = 1. if res > 1. else res
    return np.arccos(res)

def get_rmse(y,f):
    rmse = sqrt(((y - f)**2).mean(axis=0))
    return rmse

def get_mae(y,f):
    mae = (np.abs(y-f)).mean()
    return mae

def get_sd(y,f):
    f,y = f.reshape(-1,1),y.reshape(-1,1)
    lr = LinearRegression()
    try:
        lr.fit(f,y)
        y_ = lr.predict(f)
        sd = (((y - y_) ** 2).sum() / (len(y) - 1)) ** 0.5
        return sd
    except Exception as exc:
        print(f"Warning: failed to calculate sd metric ({type(exc).__name__}: {exc}); using nan.")
        return np.nan

def get_pearson(y,f):
    rp = np.corrcoef(y, f)[0,1]
    return rp

def get_spearman(y,f):
    sp = stats.spearmanr(y,f)[0]

    return sp

def evaluate_reg(Y, F):
    valid_indices = np.isfinite(Y) & np.isfinite(F)
    skipped = len(Y) - int(valid_indices.sum())
    if skipped:
        print(f"Warning: skipped {skipped} non-finite regression predictions/labels during evaluation.")
    Y = Y[valid_indices]
    F = F[valid_indices]
    
    return { 
        'mse': float(get_mse(Y,F)),
        'rmse': float(get_rmse(Y,F)),
        'mae': float(get_mae(Y,F)),
        'sd': float(get_sd(Y,F)),
        'pearson': float(get_pearson(Y,F)),
        'spearman': float(get_spearman(Y,F)),
        'rm2': float(get_rm2(Y,F)),
        'ci': float(get_cindex(Y,F))
    }

def evaluate_cls(Y,P,threshold=0.5):
    predicted_label = P > threshold
    
    return {
        'roc': float(roc_auc_score(Y,P)),
        'prc': float(average_precision_score(Y,P)),
        'f1': float(f1_score(Y,predicted_label)),
        'recall':float(recall_score(Y, predicted_label)),
        'precision': float(precision_score(Y, predicted_label))
    }

def indices_to_one_hot(data, nb_classes):
    """Convert an iterable of indices to one-hot encoded labels."""
    targets = np.array(data).reshape(-1)
    return np.eye(nb_classes)[targets]

# from sklearn.metrics import precision_recall_curve
# from sklearn.metrics import average_precision_score

def multiclass_ap(Y_test, y_score, n_classes):
    # For each class
    # precision = dict()
    # recall = dict()
    average_precision = dict()
    for i in range(n_classes):
        num_labels = Y_test[:, i].sum()
        if num_labels == 0: continue
        average_precision[i] = average_precision_score(Y_test[:, i], y_score[:, i])
    return sum(average_precision.values()) / len(average_precision)

def evaluate_mcls(Y,P):
    nclass = P.shape[-1]
    # Filter Y and P based on n_classes
    valid_indices = np.isin(Y, np.arange(nclass))
    Y = Y[valid_indices]
    P = P[valid_indices]
    
    onehot_y = indices_to_one_hot(Y,nclass)
    try:
        roc = roc_auc_score(onehot_y, P, average='macro',multi_class='ovo')
        prc = multiclass_ap(onehot_y, P, n_classes=nclass)
    except:
        roc = -999
        prc = -999
    pred_class = np.argmax(P,axis=-1)
    acc = accuracy_score(Y,pred_class)
    multi_result = {
        'multiclass_roc': float(roc),
        'multiclass_prc': float(prc),
        'multiclass_accuracy':float(acc),
        'macro_f1':float(f1_score(Y,pred_class,average='macro')),
    }

    return multi_result

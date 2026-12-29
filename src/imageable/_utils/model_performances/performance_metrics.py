
import numpy as np


def get_mse(
        predictions:list[float],
        ground_truths:list[float])->float:
    """
    Compute the Mean Square Error for lists of predictions and ground truths.

    Parameters
    ----------
    predictions
        List of predicted values.
    ground_truths
        List of ground truth values.

    Returns
    -------
    mse
        The mean square error.
    """
    assert len(predictions) == len(ground_truths), "The length of ground truths and predictions is not equal."
    n_data = len(predictions)
    mse = 0.0
    for i in range(n_data):
        mse += (1/n_data)*(predictions[i] - ground_truths[i])**2

    return mse


def get_rmse(
        predictions:list[float],
        ground_truths:list[float])->float:
    """
    Compute the root mean square error.

    Parameters
    ----------
    predictions
        List of predicted values.
    ground_truths
        List of ground truth values.

    Returns
    -------
    rmse
        The square root of the MSE.
    """
    mse = get_mse(predictions, ground_truths)
    return float(np.sqrt(mse))


def get_mae(
        predictions:list[float],
        ground_truths:list[float])->float:
    """
    Compute the Mean Absolute Error (MAE) from lists of predictions and ground truths.

    Parameters
    ----------
    predictions
        List of predicted values.
    ground_truths
        List of ground truths.

    Returns
    -------
    mae
        The mean absolute error.
    """
    assert len(predictions) == len(ground_truths), "The length of ground truths and predictions is not equal."

    n_data = len(predictions)
    mae = 0.0
    for i in range(n_data):
        mae += (1/n_data) * np.abs(predictions[i] - ground_truths[i])

    return mae

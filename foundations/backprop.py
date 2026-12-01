import numpy as np
from numpy.typing import NDArray
from typing import Tuple


class Solution:
    def backward(self, x: NDArray[np.float64], w: NDArray[np.float64], b: float, y_true: float) -> Tuple[NDArray[np.float64], float]:
        # x: 1D input array
        # w: 1D weight array
        # b: scalar bias
        # y_true: true target value
        
        # Forward: z = dot(x, w) + b, y_hat = sigmoid(z)
        z = np.dot(x, w) + b
        y_hat = 1 / (1 + np.exp(-z))

        # Loss: L = 0.5 * (y_hat - y_true)^2
        error = y_hat - y_true
        sigmoid_grad = y_hat * (1 - y_hat)
        delta = error * sigmoid_grad

        dL_dw = []
        for i in range(x.size): 
            dL_dw.append(np.round(delta * x[i],5))


        # Return: (dL_dw rounded to 5 decimals, dL_db rounded to 5 decimals)

        dL_db = np.round(delta, 5)
        return (np.array(dL_dw) , dL_db)

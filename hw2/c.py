import pandas as pd
import matplotlib.pyplot as plt
import numpy as np

def gradient_descent(A, b, step, stop_cond, max_iterations=100):
    a = np.zeros(A.shape[1], 1)
    for i in range(max_iterations):
        grad = 2 * A.T @ (A @ a - b)
        
        grad_norm = np.linalg.norm(grad)
        if grad_norm < stop_cond:
            break
        
        a = a - step * grad
    
    return a.flatten(), np.linalg.norm(A @ a - b)**2, i + 1

data = pd.read_csv('HW2_ellipse.csv', names=['x', 'y'])
print(data.columns)
x = data['x'].values
y = data['y'].values

plt.figure(figsize=(8, 6))
plt.scatter(x, y)

plt.title('Scatter Plot of Ellipse Data')
plt.show()
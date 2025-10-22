import pandas as pd
import matplotlib.pyplot as plt
import numpy as np

def gradient_descent(A, b, step, stop_cond, max_iterations=10000):
    a = np.zeros(A.shape[1])
    for i in range(max_iterations):
        grad = 2 * A.T @ (A @ a - b)
        
        grad_norm = np.linalg.norm(grad)
        if grad_norm < stop_cond:
            break
        
        a = a - step * grad
    
    return a.flatten()

data = pd.read_csv('HW2_ellipse.csv', names=['x', 'y'])
print(data.columns)
x = data['x'].values
y = data['y'].values
N = len(x)
A = np.stack([x**2, y**2], axis=1)
b = np.ones(N)

ATA = A.T @ A
L = np.linalg.norm(ATA, 2)
step = 1.0 / (2.0 * L)

solution_a = gradient_descent(A, b, step, 1e-6)
print(solution_a)

f_a = np.linalg.norm(A @ solution_a - b)**2

plt.figure()
plt.scatter(x, y)

a1, a2 = solution_a

if a1 > 0 and a2 > 0:
    x_intercept = 1 / np.sqrt(a1)
    x_ellipse = np.linspace(-x_intercept, x_intercept, 200)
    
    y_ellipse_pos = np.sqrt((1 - a1 * x_ellipse**2) / a2)
    y_ellipse_neg = -y_ellipse_pos
    
    plt.plot(x_ellipse, y_ellipse_pos, 'r')
    plt.plot(x_ellipse, y_ellipse_neg, 'r')

plt.show()
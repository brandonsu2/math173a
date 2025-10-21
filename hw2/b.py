import pandas as pd
import matplotlib.pyplot as plt
import numpy as np

data = pd.read_csv('HW2_ellipse.csv', names=['x', 'y'])
print(data.columns)
x = data['x'].values
y = data['y'].values

plt.figure(figsize=(8, 6))
plt.scatter(x, y)

plt.title('Scatter Plot of Ellipse Data')
plt.show()

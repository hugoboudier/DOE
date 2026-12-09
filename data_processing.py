import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

import statsmodels.api as sm
import statsmodels.formula.api as smf

excel_file_path = "/Users/hugo/Library/CloudStorage/OneDrive-epfl.ch/Cours/MA1/DOE/Project/Mesures.xlsx"

raw_data = pd.read_excel(excel_file_path, sheet_name="mesures", header=0)

a_0_values = raw_data["a_0"].values 
a_1_values = raw_data["a_1"].values
a_2_values = raw_data["a_2"].values
a_12_values = raw_data["a_12"].values
t_means = raw_data["mean"].values

data = pd.DataFrame({
    "a_1": a_1_values,
    "a_2": a_2_values,
    "a_12": a_12_values,
    "t_means": t_means})

# Create a 3d plot (a_1, a_2, t_means) using matplotlib
plt.figure(figsize=(10, 8))
ax = plt.axes(projection='3d')
ax.scatter(a_1_values, a_2_values, t_means, c='r', marker='o')
ax.set_xlabel('a_1')
ax.set_ylabel('a_2')
ax.set_zlabel('t_means')
plt.title('3D Scatter Plot of a_1, a_2, and t_means')
plt.show()


# Interaction model
model_interactions = smf.ols('t_means ~ a_1 + a_2 + a_12', data=data).fit()
print(sm.stats.anova_lm(model_interactions))
# Plot the interaction model
plt.figure(figsize=(10, 8))
# Create a grid of values for a_1 and a_2
a_1_range = np.linspace(data['a_1'].min(), data['a_2'].max(), 10)
a_2_range = np.linspace(data['a_2'].min(), data['a_2'].max(), 10)
a_1_grid, a_2_grid = np.meshgrid(a_1_range, a_2_range)
# Predict t_means using the interaction model
t_means_pred = model_interactions.predict(pd.DataFrame({
    'a_1': a_1_grid.ravel(),
    'a_2': a_2_grid.ravel(),
    'a_12': a_1_grid.ravel() * a_2_grid.ravel()
}))
# Reshape the predictions to match the grid shape
t_means_pred = t_means_pred.values.reshape(a_1_grid.shape)
# Plot the surface
ax = plt.axes(projection='3d')
ax.plot_surface(a_1_grid, a_2_grid, t_means_pred, alpha=0.5, rstride=100, cstride=100, color='b')
ax.scatter(a_1_values, a_2_values, t_means, c='r', marker='o')
ax.set_xlabel('a_1')
ax.set_ylabel('a_2')
ax.set_zlabel('t_means')
plt.title('3D Surface Plot of Interaction Model')
plt.show()

# Linear model without interaction
model_linear = smf.ols('t_means ~ a_1 + a_2', data=data).fit()
print(sm.stats.anova_lm(model_linear))
# Plot the linear model
plt.figure(figsize=(10, 8))
# Predict t_means using the linear model
t_means_pred_linear = model_linear.predict(pd.DataFrame({
    'a_1': a_1_grid.ravel(),
    'a_2': a_2_grid.ravel()
}))
# Reshape the predictions to match the grid shape
t_means_pred_linear = t_means_pred_linear.values.reshape(a_1_grid.shape)
# Plot the surface
ax = plt.axes(projection='3d')
ax.plot_surface(a_1_grid, a_2_grid, t_means_pred_linear, alpha=0.5, rstride=100, cstride=100, color='g')
ax.scatter(a_1_values, a_2_values, t_means, c='r', marker='o')
ax.set_xlabel('a_1')
ax.set_ylabel('a_2')
ax.set_zlabel('t_means')
plt.title('3D Surface Plot of Linear Model')

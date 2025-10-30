

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

df = pd.read_csv("salary_data-checkpoint.csv")
print(df.head())

#  Tracer un histogramme
sns.histplot(data=df, x='YearsExperience',y="Salary")
plt.xlabel('Years of Experience')
plt.ylabel('Salary')
plt.title('Distribution Salary vs Years of Experience')
plt.show()

#  Tracer un scatter plot
sns.scatterplot(data=df, x='YearsExperience', y='Salary')
plt.xlabel('Years of Experience')
plt.ylabel('Salary')
plt.title('Salary vs Years of Experience')
plt.show()

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.preprocessing import StandardScaler

"""# Nouvelle section"""

x=df[['YearsExperience']]
y=df['Salary']

x_train,x_test,y_train,y_test=train_test_split(x,y,test_size=0.2,random_state=42)

scaler=StandardScaler()
x_train_scaled=scaler.fit_transform(x_train)
x_test_scaled=scaler.transform(x_test)

model=LinearRegression()
model.fit(x_train_scaled,y_train)

y_pred=model.predict(x_test_scaled)

y_pred

R2=r2_score(y_test,y_pred)
print("R2 score:",R2)

AME=mean_squared_error(y_test,y_pred)
print("Eerreur abosolue moyenne:",AME)

import numpy as np

MRSE=np.sqrt(mean_squared_error(y_test,y_pred))
print("Erreur quadratique moyenne:",MRSE)

import pickle
# ---- Sauvegarde du modèle ----
with open('mydjobo.pkl', 'wb') as f:
    pickle.dump(model, f)

# ---- (Optionnel) Sauvegarde du scaler aussi ----
with open('scaler.pkl', 'wb') as f:
    pickle.dump(scaler, f)

print(" Modèle enregistré sous le nom mydjobo.pkl")
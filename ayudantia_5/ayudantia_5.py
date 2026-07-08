#!/usr/bin/env python
# coding: utf-8

# # Ayudantía 5: Máquinas de Sorporte Vectorial
# 
# **Ayudante:** Mirko Ibarra Troncoso <br>
# 
# *Data Mining (2024-1)*<br>
# *Miércoles 17 de Abril de 2024*

# ## Librerías

# In[1]:


import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
from sklearn import datasets
import seaborn as sns


# ## Máquinas de Sorporte Vectorial (SVM)

# SVM es un algoritmo de aprendizaje supervisado que es usado para resolver problemas de clasificación, regresión y detección de valores atipicos. Una propiedad importante de las máquinas de vectores soporte es que la determinación de los parámetros del modelo corresponde a un problema de optimización convexa, por lo que cualquier solución local es también un óptimo global.
# 
# Las SVM pueden utilizarse para problemas de clasificación lineal y no lineal.
# 
# <img src="svm_classification_regression.png" width="1000">

# ### Definiciones:
# 1. **Hiperplano:** Límite de decisión que separa un conjunto dado de puntos de datos con diferentes etiquetas de clase.
# 
# 2. **Vectores de Soporte:** Son los puntos de datos de muestra más próximos al hiperplano. Estos puntos definirán el mejor hiperplano mediante el cálculo de margenes.
# 
# 3. **Margen:** Distancia entre los dos vectores de soporte.
# 
# El clasificador SVM separa los puntos de datos utilizando un hiperplano con el máximo margen.

# #### ¿Que ocurre con datos que no son linealmente separables?
# Para este caso utilizamos el **Kernel Trick**, el cual nos permite mapear implícitamente las entradas del espacio de entrada a un espacio de mayor dimesión en el cual podremos encontrar un hiperplano de decisión que divida claramente entre diferentes clases.
# 
# <img src="kernel_trick.webp" width="800">
# 
# Algunos Kernels más comunes:
# 1. **Polynomial:** $k(x_{i},x_{j}) = \big(x_{i}\cdot x_{j} + r\big)^{d}$
# 2. **Gaussian radial basis function (RBF):** $k(x_{i},x_{j}) = \exp\big(-\gamma\Vert x_{i}-x_{j}\Vert^{2}\big)$ para $\gamma > 0$, usualmente se parametriza con $\gamma = 1/(2\sigma^{2})$
# 3. **Sigmoid function (Hyperbolic tangent):** $k(x_{i},x_{j}) = \tanh\big( -\kappa x_{j}\cdot x_{j} + c\big)$ para algún $\kappa >0$ y $c<0$.

# ### Problema 1: Cancer Dataset
# Este dataset tienen dos tipos de clases de cáncer: malignant (dañino) y benign (no dañino). Construiremos un modelo para clasificar el tipo de Cáncer

# In[2]:


cancer_dict = datasets.load_breast_cancer(as_frame=True)
cancer_dict.keys()


# In[3]:


print(cancer_dict.DESCR)


# In[4]:


cancer_dict.target_names


# In[5]:


cancer_df = cancer_dict.frame
cancer_df.sample(5)


# In[6]:


cancer_df.shape


# In[7]:


col_names = cancer_df.columns
col_names


# Observamos el porcentaje de distribución para la columna 'target' 

# In[8]:


cancer_df['target'].value_counts()/(len(cancer_df))


# In[9]:


cancer_df['target'].value_counts()


# Vemos un resumen del dataframe 

# In[10]:


cancer_df.info()


# Observamos que no hay valores faltantes y que todas las variables son numéricas.

# In[11]:


cancer_df.isnull().sum()


# Resumen estadístico de las variables numéricas

# In[12]:


round(cancer_df.describe(),2)


# Los SVM no son invariantes a escala, por lo que **debemos** estandandarizar los datos. Pero primero, separaremos nuestro conjunto de datos en un vector de características y un vector de variable objetivo

# In[13]:


X = cancer_df.drop(['target'], axis=1)
y = cancer_df['target']


# In[14]:


X.iloc[0]


# Estandarizamos la matriz de características

# In[15]:


from sklearn.preprocessing import StandardScaler


# In[16]:


std_scaler = StandardScaler()
X_scaled = std_scaler.fit_transform(X)


# In[17]:


X_scaled[0]


# Dividir nuestro conjunto de datos en entrenamiento y testeo

# In[18]:


from sklearn.model_selection import train_test_split


# In[19]:


X_train, X_test, y_train, y_test = train_test_split(X_scaled, y, test_size = 0.3, random_state = 0)


# Observamos el tamaño de los conjuntos creados

# In[20]:


X_train.shape, X_test.shape


# Scikit-Learn proporciona [librerias útiles para implementar el SVM](https://scikit-learn.org/stable/modules/svm.html)
# - [LinearSVC()](https://scikit-learn.org/stable/modules/generated/sklearn.svm.LinearSVC.html#sklearn.svm.LinearSVC)
# - [SVC()](https://scikit-learn.org/stable/modules/generated/sklearn.svm.SVC.html#sklearn.svm.SVC) 
# - [NuSVC()](https://scikit-learn.org/stable/modules/generated/sklearn.svm.NuSVC.html#sklearn.svm.NuSVC)

# Utilizaremos SVC()

# In[21]:


from sklearn.svm import SVC


# Cargamos los clasificadores con diferentes kernel

# In[26]:


svc_lin = SVC(kernel = 'linear')
svc_rbf = SVC(kernel = 'rbf')
svc_poly = SVC(kernel = 'poly')


# In[27]:


svc_rbf


# Entrenamos el modelo con los datos de **entrenamiento**

# In[28]:


svc_lin.fit(X_train, y_train)
svc_rbf.fit(X_train, y_train)
svc_poly.fit(X_train, y_train)


# Hacemos predicciones con los modelos entrenados para los datos de **testeo**

# In[29]:


y_pred_lin = svc_lin.predict(X_test)
y_pred_rbf = svc_rbf.predict(X_test)
y_pred_poly = svc_poly.predict(X_test)


# In[30]:


y_pred_lin


# Importamos [accuracy_score](https://scikit-learn.org/stable/modules/model_evaluation.html) para calcular la precisión

# In[31]:


from sklearn.metrics import accuracy_score


# In[32]:


print('Precisión del modelo con Kernel Lineal : {0:0.4f}'. format(accuracy_score(y_test, y_pred_lin)))
print('Precisión del modelo con Kernel RBF : {0:0.4f}'. format(accuracy_score(y_test, y_pred_rbf)))
print('Precisión del modelo con Kernel Polynomial : {0:0.4f}'. format(accuracy_score(y_test, y_pred_poly)))


# ### Matriz de Confusión

# Nos da una imagen clara del rendimiento del modelo de clasificación y de los tipos de errores producidos por el modelo. Resume las predicciones correctas e incorrectas desglosadas por cada categoría y se representa en forma de tabla.
# - **Verdadero Positivo (TP):** Casos en los que la clase positiva fue predicha correctamente,
# - **Verdadero Negativo (TN):** Casos en los que la clase negativa fue predicha correctamente,
# - **Falso Positivo (FP):** Casos en los que la clase positiva fue predicha incorrectamente,
# - **Falso Negativo (FN):** Casos en los que la clase negativa fue predicha incorrectamente.
#   
# Con estas definiciones se pueden calcular las métricas de la siguiente manera:
# 
# -  **Precisión Global:** Es la proporción de predicciones correctas, tanto positivas como negativas. Se calcula como: <br> $\text{Precisión Global} = \frac{TP + TN}{TP + TN + FP + FN}$
# -  **Precisión Positiva (Sensibilidad o Recall):** Es la proporción de verdaderos positivos que fueron identificados correctamente. Se calcula como: <br> $\text{Precisión Positiva} = \frac{TP}{TP + FN}$
# -  **Precisión Negativa (Especificidad):** Es la proporción de verdaderos negativos que fueron identificados correctamente. Se calcula como: <br>
# $\text{Precisión Negativa} = \frac{TN}{TN + FP}$

# In[33]:


from sklearn.metrics import confusion_matrix


# #### Kernel Lineal

# In[34]:


cm_lin = confusion_matrix(y_test, y_pred_lin)


# In[35]:


cm_lin


# In[36]:


sns.heatmap(cm_lin, annot=True, fmt='d', cmap="crest", xticklabels=cancer_dict.target_names, yticklabels=cancer_dict.target_names)
plt.xlabel('Predicted')
plt.ylabel('Truth')
plt.show()


# In[37]:


print('\nTrue Positives(TP) = ', cm_lin[0,0])

print('\nTrue Negatives(TN) = ', cm_lin[1,1])

print('\nFalse Positives(FP) = ', cm_lin[1,0])

print('\nFalse Negatives(FN) = ', cm_lin[0,1])


# In[38]:


TP = cm_lin[0,0]
TN = cm_lin[1,1]
FP = cm_lin[1,0]
FN = cm_lin[0,1]


# In[39]:


precision_lin = (TP + TN)/(TP + TN + FP + FN)
print('Precisión : {0:0.4f}'.format(precision_lin))


# In[40]:


precisión_positiva = (TP)/(TP + FN)
print('Precisión Positiva: {0:0.4f}'.format(precisión_positiva))


# In[41]:


precisión_negativa = (TN)/(TN + FP)
print('Precisión Negativa: {0:0.4f}'.format(precisión_negativa))


# - **Falsos Positivos (FP):** es la proporción de casos negativos que fueron clasificados incorrectamente como positivos,
# - **Falsos Negativos (FN):** es la proporción de casos positivos que fueron clasificados incorrectamente como negativos,
# - **Asertividad Positiva (AP):** indica la proporción de buena predicción para los positivos,
# - **Asertividad Negativa (AN):** indica la proporción de buena predicción para los negativos, 

# In[42]:


falsos_positivos = (FP)/(FP + TN)
print('Falsos Positivos: {0:0.4f}'.format(falsos_positivos))


# In[43]:


falsos_negativos = (FN)/(FN + TP)
print('Falsos Negativos: {0:0.4f}'.format(falsos_negativos))


# In[44]:


asertividad_positiva = (TP)/(TP + FP)
print('Asertividad Positiva: {0:0.4f}'.format(asertividad_positiva))


# In[45]:


asertividad_negativa = (TN)/(TN + FN)
print('Asertividad Negativa: {0:0.4f}'.format(asertividad_negativa))


# - **Especificidad (SPC):** Representa la proporción de verdaderos negativos que fueron correctamente identificados por el modelo.

# In[46]:


especificidad = (TN)/(TN + FP)
print('Especificidad: {0:0.4f}'.format(especificidad))


# #### Curva ROC (Receiver Operating Charasteristic)
# Es una representación gráfica de la sensibilidad frente a la especificidad para un sistema clasificador binario. [Libreria](https://scikit-learn.org/stable/modules/generated/sklearn.metrics.roc_curve.html)

# In[47]:


from sklearn.metrics import roc_curve


# In[48]:


fpr, tpr, thresholds = roc_curve(y_test, y_pred_lin)


# In[49]:


plt.figure(figsize=(6,4))
plt.plot(fpr, tpr, linewidth=2)
plt.plot([0,1], [0,1], 'k--' )
plt.title('ROC curve for linear kernel')
plt.xlabel('False Positive Rate (1 - Specificity)')
plt.ylabel('True Positive Rate (Sensitivity)')
plt.show()


# - **False Positive Rate (FPR):** Este eje representa la proporción de observaciones negativas (verdaderas) que fueron incorrectamente clasificadas como positivas por el modelo. Un valor de FPR de 0 es ideal, lo que significa que no hay falsos positivos.
# - **True Positive Rate (TPR):** Este eje representa la proporción de observaciones positivas (verdaderas) que fueron correctamente clasificadas como positivas por el modelo. Un valor de TPR de 1 es ideal, lo que significa que todos los verdaderos positivos fueron identificados correctamente.
# 
# La curva muestra cómo se comporta el modelo de clasificación a diferentes umbrales de clasificación. Un modelo perfecto tendrá una curva que pasa por la esquina superior izquierda del gráfico, lo que significa una TPR de 1 y una FPR de 0. En general, cuanto más cerca esté la curva de la esquina superior izquierda, mejor será el modelo.

# ### Kernel RBF

# Matriz de confusión

# In[50]:


cm_rbf = confusion_matrix(y_test, y_pred_rbf)


# In[51]:


sns.heatmap(cm_rbf, annot=True, fmt='d', cmap="crest", xticklabels=cancer_dict.target_names, yticklabels=cancer_dict.target_names)
plt.xlabel('Predicted')
plt.ylabel('Truth')
plt.show()


# In[52]:


TP = cm_rbf[0,0]
TN = cm_rbf[1,1]
FP = cm_rbf[1,0]
FN = cm_rbf[0,1]

precision_lin = (TP + TN)/(TP + TN + FP + FN)
precisión_positiva = (TP)/(TP + FN)
precisión_negativa = (TN)/(TN + FP)
falsos_positivos = (FP)/(FP + TN)
falsos_negativos = (FN)/(FN + TP)
asertividad_positiva = (TP)/(TP + FP)
asertividad_negativa = (TN)/(TN + FN)
especificidad = (TN)/(TN + FP)

print('Precisión : {0:0.4f}'.format(precision_lin))
print('\nPrecisión Positiva: {0:0.4f}'.format(precisión_positiva))
print('\nPrecisión Negativa: {0:0.4f}'.format(precisión_negativa))
print('\nFalsos Positivos: {0:0.4f}'.format(falsos_positivos))
print('\nFalsos Negativos: {0:0.4f}'.format(falsos_negativos))
print('\nAsertividad Positiva: {0:0.4f}'.format(asertividad_positiva))
print('\nAsertividad Negativa: {0:0.4f}'.format(asertividad_negativa))
print('\nEspecificidad: {0:0.4f}'.format(especificidad))


# ### Kernel Polynomial

# In[53]:


cm_poly = confusion_matrix(y_test, y_pred_poly)


# In[54]:


sns.heatmap(cm_poly, annot=True, fmt='d', cmap="crest", xticklabels=cancer_dict.target_names, yticklabels=cancer_dict.target_names)
plt.xlabel('Predicted')
plt.ylabel('Truth')
plt.show()


# In[55]:


TP = cm_poly[0,0]
TN = cm_poly[1,1]
FP = cm_poly[1,0]
FN = cm_poly[0,1]

precision_lin = (TP + TN)/(TP + TN + FP + FN)
precisión_positiva = (TP)/(TP + FN)
precisión_negativa = (TN)/(TN + FP)
falsos_positivos = (FP)/(FP + TN)
falsos_negativos = (FN)/(FN + TP)
asertividad_positiva = (TP)/(TP + FP)
asertividad_negativa = (TN)/(TN + FN)
especificidad = (TN)/(TN + FP)

print('Precisión : {0:0.4f}'.format(precision_lin))
print('\nPrecisión Positiva: {0:0.4f}'.format(precisión_positiva))
print('\nPrecisión Negativa: {0:0.4f}'.format(precisión_negativa))
print('\nFalsos Positivos: {0:0.4f}'.format(falsos_positivos))
print('\nFalsos Negativos: {0:0.4f}'.format(falsos_negativos))
print('\nAsertividad Positiva: {0:0.4f}'.format(asertividad_positiva))
print('\nAsertividad Negativa: {0:0.4f}'.format(asertividad_negativa))
print('\nEspecificidad: {0:0.4f}'.format(especificidad))


# #### Curva ROC para los 3 modelos

# In[56]:


fpr_lin, tpr_lin, thresholds_lin = roc_curve(y_test, y_pred_lin)
fpr_rbf, tpr_rbf, thresholds_rbf = roc_curve(y_test, y_pred_rbf)
fpr_poly, tpr_poly, thresholds_poly = roc_curve(y_test, y_pred_poly)

plt.figure(figsize=(6,4))
plt.plot(fpr_lin, tpr_lin, linewidth=2, label='Linear kernel')
plt.plot(fpr_rbf, tpr_rbf, linewidth=2, label='RBF kernel')
plt.plot(fpr_poly, tpr_poly, linewidth=2, label='Polynomial kernel')
plt.plot([0,1], [0,1], 'k--')

plt.title('ROC curves')
plt.xlabel('False Positive Rate (1 - Specificity)')
plt.ylabel('True Positive Rate (Sensitivity)')
plt.legend()
plt.show()


# In[ ]:





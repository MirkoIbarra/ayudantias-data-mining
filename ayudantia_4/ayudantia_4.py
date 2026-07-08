#!/usr/bin/env python
# coding: utf-8

# # Práctica 4: Arboles de Decisión
# 
# **Ayudante:** Mirko Ibarra Troncoso <br>
# 
# *Data Mining (2024-1)*<br>
# *Miércoles 10 de Abril de 2024*

# # Librerías

# In[1]:


import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
from sklearn import datasets


# ## Formulación del problema de clasificación
# Dada una tabla de datos $D = \{t_{1},t_{2},\dots,t_{n}\}$ de tuplas o registros (individuos) y un conjunto de clases $C = \{ C_{1},C_{2},\dots,C_{l}\}$, el **Problema de Clasificación** consiste en encontrar una función $f:D\rightarrow C$ tal que a cada $t_{i}$ se le asigna una clase $C_{i}$. 

# ## Arboles de Decisión
# Es método de *aprendizaje supervisado* utilizado para clasificación y regresión. El objetivo es crear un modelo que prediga el valor de una variable objetivo mediante el aprendizaje de reglas de decisión sencillas inferidas a partir de las características de los datos. Un árbol puede verse como una aproximación constante a trozos.
# 
# <img src="https://media.geeksforgeeks.org/wp-content/uploads/20230424141727/Decision-Tree.webp" alt="drawing" width="1000">
# 
# <img src="https://miro.medium.com/v2/resize:fit:640/format:webp/1*zgeToKkVqDTnqRo0N5oKJg.gif" alt="drawing" width="1000">
# 
# Durante el entrenamiento, el algoritmo del árbol de decisión selecciona el mejor atributo para dividir los datos basándose en una métrica: como la entropía o el indice de Gini, que mide el nivel de impureza o aleatoriedad en los subconjuntos. El objetivo es encontrar el atributo que maximice la ganancia de información o la reducción de impurezas tras la división.

# ### Criterios de impureza
# 1. Error de clasificación: <br>
#     $\text{Error}(t) = 1 - \max_{j}\Big[p(j\vert t)\Big]$
#    
# 3. Indice de Gini: es una puntuación que evalúa la precisión de una división entre los grupos clasificados. Queremos tener un índice de Gini lo más bajo posible. <br>
#     $\text{GINI}(t) = 1 - \sum_{j}\Big[p(j\vert t)\Big]^{2}$
#    
# 4. Entropía: medida del grado de aleatoriedad o incertidumbre del conjunto de datos. La entropía es 0 cuando el conjunto de datos es completamente homogéneo, lo que significa que cada instancia pertenece a la misma clase. <br>
#     $\text{Entropía}(t) = -\sum_{j}p(j \vert t)\log_{2}p(j \vert t)$
# 
# **Obs:** $p(j \vert t) =$ Probabilidad de pertenecer a la clase $j$ estando en el nodo $t$. 

# ## Ejemplo 1: Predicción de Cancer

# Utilizaremos uno de los [Toy Dataset](https://scikit-learn.org/stable/modules/generated/sklearn.datasets.load_breast_cancer.html#sklearn.datasets.load_breast_cancer) incluidos en SKLearn, el cual está contstruido para una clasificación Binaria.

# In[2]:


ej1_dict = datasets.load_breast_cancer(as_frame=True)
ej1_dict.keys()


# Separaremos las características y las etiquetas del dataset 

# In[3]:


X_ej1 = ej1_dict.data
y_ej1 = ej1_dict.target


# In[4]:


X_ej1


# In[5]:


y_ej1


# Dividiremos el conjunto en entrenamiento y prueba, comúnmente utilizamos 70% de los datos para tabla de aprendizaje y un 30% para la tabla de prueba.

# In[6]:


from sklearn.model_selection import train_test_split  


# In[8]:


X_train, X_test, y_train, y_test = train_test_split(X_ej1, y_ej1, test_size=0.3, random_state=42)


# In[20]:


X_train


# Creamos el modelo de Arbol de Decisión con la función [DecisionTreeClassifier](https://scikit-learn.org/stable/modules/generated/sklearn.tree.DecisionTreeClassifier.html)

# In[13]:


from sklearn.tree import DecisionTreeClassifier 


# In[14]:


ej1_model = DecisionTreeClassifier(criterion='gini', max_depth=6, random_state=42)


# Entrenamos el modelo con los datos de aprendizaje

# In[15]:


ej1_model.fit(X_train, y_train)


# Graficaremos el arbol obtenido con la función [plot_tree](https://scikit-learn.org/stable/modules/generated/sklearn.tree.plot_tree.html)

# In[16]:


from sklearn.tree import plot_tree


# In[17]:


ej1_dict.target_names


# In[18]:


plt.figure(figsize=(40,30))
plot_tree(ej1_model, filled=True, feature_names=ej1_dict.feature_names, class_names=ej1_dict.target_names)
plt.savefig('ej1_tree.png')
plt.show()


# Realizaremos predicciones con el conjunto de prueba

# In[21]:


y_pred = ej1_model.predict(X_test)
y_pred


# Verificaremos la precisión de nuestra predicción con el criterio elegido, utilizaremos [accuracy_score](https://scikit-learn.org/stable/modules/generated/sklearn.metrics.accuracy_score.html) de Sklearn

# In[22]:


from sklearn.metrics import accuracy_score


# In[23]:


print('Puntuación de la precisión del modelo: {}'. format(accuracy_score(y_test, y_pred)))


# Aunque el *accuracy_score* puede ser una medida útil de rendimiento, no siempre proporciona una imagen completa, especialmente en casos donde las clases están desbalanceadas. Para ello utilizamos la [**matriz de confusión**](https://scikit-learn.org/stable/modules/generated/sklearn.metrics.confusion_matrix.html)

# In[24]:


from sklearn.metrics import confusion_matrix


# In[25]:


cm_ej1 = confusion_matrix(y_test, y_pred)
cm_ej1


# In[26]:


import seaborn as sns


# In[27]:


sns.heatmap(cm_ej1, annot=True, fmt='d', cmap="crest", xticklabels=ej1_dict.target_names, yticklabels=ej1_dict.target_names)
plt.xlabel('Predicted')
plt.ylabel('Truth')
plt.show()


# Donde:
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

# A partir de dicha matriz podemos calcular las diferentes precisiones

# In[28]:


true_positive = cm_ej1[0,0]
true_negative = cm_ej1[1,1]
false_negative = cm_ej1[0,1]
false_positive = cm_ej1[1,0]

precision_global = (true_negative + true_positive) / sum(sum(cm_ej1))
precision_positiva = true_positive / (true_positive + false_positive)
precision_negativa = true_negative / (true_negative + false_negative)
print(" Precición Global:",round(precision_global*100,1),'%\n',
      "Precición Positiva:",round(precision_positiva*100,2),'%\n',
      "Precición Negativa:",round(precision_negativa*100,2),'%')


# Utilizando la función [classification_report](https://scikit-learn.org/stable/modules/generated/sklearn.metrics.classification_report.html) podemos observar las principales métricas de nuestro problema

# In[29]:


from sklearn.metrics import classification_report


# In[30]:


reporte_clasificacion =  classification_report(y_test, y_pred)
print('Estadisticas de Clasificacion: \n\n', reporte_clasificacion) 


# In[31]:


ej1_dict.target_names


# ### Ejemplo 2: Car Evaluation
# Buscamos clasificar autos (unacceptable, acceptable, good, very good) de acuerdo a la siguientes características:
# 1. *Buying:* precio de compra como categorías (v-high, high, med, low),
# 2. *Maint:* precio de mantenimiento como categorias (v-high, high, med, low),
# 3. *Doors:* Número de puertas (2, 3, 4, 5-more),
# 4. *Persons:* Capacidad de transporte de personas (2, 4, more),
# 5. *Lug_Boot:* Tamaño del maletero (small, med, big),
# 6. *Safety:* Seguridad estimada del vehiculo (low, med, high).

# In[32]:


cars_data = pd.read_csv('car_data.csv', header=None)
cars_data.shape


# In[33]:


cars_data.sample(10)


# Como nuestro conjunto de datos no contiene el nombre de las columnas, los asignaremos manualmente

# In[34]:


cars_data.columns = ['Buying', 'Maint', 'Doors','Persons','Lug_Boot','Safety','Evaluation']
cars_data.sample(10)


# In[35]:


cars_data.info()


# Observamos la distribución para cada categoría de la evaluación (unacceptable, acceptable, good, very good)

# In[36]:


cars_data['Evaluation'].value_counts()


# Codificaremos las variables de nuestro dataframe 

# In[37]:


import category_encoders as ce


# In[38]:


encoder = ce.OrdinalEncoder(cols=['Buying', 'Maint', 'Doors','Persons','Lug_Boot','Safety'])
cars_data = encoder.fit_transform(cars_data)
cars_data


# In[39]:


encoder.category_mapping


# Dividiremos nuestro dataset en una matriz de características y variable objetivo

# In[40]:


X_cars = cars_data.drop(['Evaluation'], axis=1)
y_cars = cars_data['Evaluation']


# In[41]:


X_cars


# In[42]:


y_cars


# Utilizaremos Árboles de Decisión para generar un modelo predictivo para la tabla anterior usando 70% de los datos para tabla de aprendizaje y un 30% para la tabla de prueba.

# In[43]:


X_train, X_test, y_train, y_test = train_test_split(X_cars, y_cars, test_size=0.3, random_state=0)


# In[44]:


X_train


# Creamos el clasificador para nuestro problema

# In[54]:


cars_classifier = DecisionTreeClassifier(criterion='entropy', random_state=0)  


# Ajustamos el modelo a nuestro conjunto de datos de prueba

# In[55]:


cars_classifier.fit(X_train, y_train)


# In[56]:


cars_classifier.classes_


# Graficaremos el arbol obtenido

# In[58]:


plt.figure(figsize=(20,15), dpi=400)
plot_tree(cars_classifier, filled=True, feature_names=X_train.columns, class_names=cars_classifier.classes_)
plt.savefig('ej2_tree.png')
plt.show()


# Predicción de los datos de testeo

# In[49]:


y_pred = cars_classifier.predict(X_test)


# Verificaremos la precisión de nuestra predicción con el critegio elegido

# In[50]:


print('Puntuación de la precisión del modelo: {}'. format(accuracy_score(y_test, y_pred)))


# Utilizando la matriz de confusión para un mejor análisis de los resultados

# In[51]:


cars_cm = confusion_matrix(y_test, y_pred)
cars_cm


# Función que nos ayudará a observar de mejor manera dicha matriz

# In[52]:


sns.heatmap(cars_cm, annot=True, fmt='d', cmap="crest",xticklabels=cars_classifier.classes_, yticklabels=cars_classifier.classes_)
plt.xlabel('Predicted')
plt.ylabel('Truth')
plt.show()


# In[53]:


reporte_clasificacion =  classification_report(y_test, y_pred)
print('Estadisticas de Clasificacion: \n\n', reporte_clasificacion) 


# [Como elegir métricas de rendimiento](https://towardsdatascience.com/choosing-performance-metrics-61b40819eae1)

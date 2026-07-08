#!/usr/bin/env python
# coding: utf-8

# # Ayudantía 6: Métodos de Consenso y Potenciación
# 
# **Ayudante:** Mirko Ibarra Troncoso <br>
# 
# *Data Mining (2024-1)*<br>
# *Miércoles 24 de Abril de 2024*

# ### Librerías

# In[1]:


import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler 
from sklearn.model_selection import train_test_split
from sklearn.metrics import confusion_matrix, accuracy_score, precision_score, recall_score, f1_score, roc_curve


# ### Ejemplo 1

# In[2]:


ckd_data = pd.read_csv('kidney_disease.csv')
ckd_data


# In[3]:


ckd_data.drop('id', axis=1, inplace=True)
ckd_data.columns = ['age', 'blood_pressure', 'specific_gravity', 'albumin', 'sugar', 'red_blood_cells', 'pus_cell',
              'pus_cell_clumps', 'bacteria', 'blood_glucose_random', 'blood_urea', 'serum_creatinine', 'sodium',
              'potassium', 'haemoglobin', 'packed_cell_volume', 'white_blood_cell_count', 'red_blood_cell_count',
              'hypertension', 'diabetes_mellitus', 'coronary_artery_disease', 'appetite', 'peda_edema',
              'aanemia', 'class']


# In[4]:


ckd_data.sample(10)


# In[5]:


ckd_data.info()


# Algunas columnas están consideradas como 'object', pero son numéricas, cambiaremos el tipo de datos de dichas columnas con la función [to_numeric](https://pandas.pydata.org/docs/reference/api/pandas.to_numeric.html) de Pandas

# In[6]:


ckd_data['packed_cell_volume'] = pd.to_numeric(ckd_data['packed_cell_volume'], errors='coerce')
ckd_data['white_blood_cell_count'] = pd.to_numeric(ckd_data['white_blood_cell_count'], errors='coerce')
ckd_data['red_blood_cell_count'] = pd.to_numeric(ckd_data['red_blood_cell_count'], errors='coerce')


# In[7]:


ckd_data.info()


# In[8]:


ckd_data['class'].value_counts()


# Separaremos nuestras columnas según el tipo de datos, discriminando segun si son variables categóricas o numéricas

# In[9]:


cat_cols = [col for col in ckd_data.columns if ckd_data[col].dtype == 'object']
cat_cols


# In[10]:


num_cols = [col for col in ckd_data.columns if ckd_data[col].dtype != 'object']
num_cols


# Observaremos las categorías para cada una de las columnas categoricas

# In[11]:


for col in cat_cols:
    print(f'\n{col} : {ckd_data[col].unique()}')


# Tenemos categorias errones en dos columnas 'diabetes_mellitus' y 'coronary_artery_disease', por lo que debemos corregirlos. Utilizaremos [replace](https://pandas.pydata.org/pandas-docs/stable/reference/api/pandas.DataFrame.replace.html)

# In[12]:


ckd_data['diabetes_mellitus'] = ckd_data['diabetes_mellitus'].replace({'\tno':'no', '\tyes':'yes', ' yes':'yes'})
ckd_data['coronary_artery_disease'] = ckd_data['coronary_artery_disease'].replace('\tno', 'no')
ckd_data['class'] = ckd_data['class'].map({'ckd': 1, 'notckd': 0})


# In[13]:


for col in cat_cols:
    print(f'\n{col} : {ckd_data[col].unique()}')


# In[14]:


ckd_data[num_cols].isnull().sum()


# In[15]:


ckd_data[cat_cols].isnull().sum()


# Se observan valores faltantes en varias columnas. [¿Cómo lidiamos con ellos?](https://www.geeksforgeeks.org/working-with-missing-data-in-pandas/) 

# In[16]:


ckd_data.dropna(inplace=True)
ckd_data


# Eliminando los las filas con al menos un valor nulo ([dropna](https://pandas.pydata.org/docs/reference/api/pandas.DataFrame.dropna.html)) nuestro dataframe se redujo más de la mitad.

# Existen métodos de [imputación](https://es.wikipedia.org/wiki/Imputaci%C3%B3n_(estad%C3%ADstica)) para no reducir tanto nuestro dataframe, pero es **importante considerar detenidamente el método a utilizar, así como las posibles limitaciones, antes de aplicar esta técnica a los datos ya que podemos inducir un sesgo poco realista a los datos.** ([When to Use Mean, Median, and Mode for Imputing Missing Values](https://medium.com/@chandrikasai9997/imputing-missing-values-is-another-technique-used-to-handle-missing-data-in-a-dataset-824957ce71b4))

# Ahora debemos convertir nuestras variables categoricas a numéricas. Para ello podemos utilizar [One Hot Encoding](https://www.geeksforgeeks.org/ml-one-hot-encoding/) de la librería Sci-kit Learn o [Get_Dummies](https://www.geeksforgeeks.org/python-pandas-get_dummies-method/) de la librería Pandas

# In[21]:


cat_cols = ['red_blood_cells', 'pus_cell', 'pus_cell_clumps', 'bacteria', 'hypertension', 
            'diabetes_mellitus', 'coronary_artery_disease', 'appetite', 'peda_edema', 'aanemia']
one_hot_encoded_data = pd.get_dummies(ckd_data, columns = cat_cols, dtype=int)
one_hot_encoded_data


# In[22]:


one_hot_encoded_data.columns


# In[23]:


one_hot_encoded_data['class'].value_counts()


# ## Modelos

# In[24]:


num_cols = ['age', 'blood_pressure', 'specific_gravity', 'albumin', 'sugar', 'blood_glucose_random', 'blood_urea', 'serum_creatinine',
             'sodium', 'potassium', 'haemoglobin', 'packed_cell_volume', 'white_blood_cell_count', 'red_blood_cell_count']


# In[25]:


round(one_hot_encoded_data[num_cols].describe(),2).T


# Antes de aplicar cualquier algoritmo vamos a estandarizar los datos

# In[26]:


scaler = StandardScaler()
for col in num_cols:
    one_hot_encoded_data[col] = scaler.fit_transform(one_hot_encoded_data[[col]])
round(one_hot_encoded_data[num_cols].describe(),2).T


# In[27]:


one_hot_encoded_data


# Separamos nuestro conjunto de datos en entrenamiento y testeo

# In[28]:


y = one_hot_encoded_data['class']
X = one_hot_encoded_data.drop(['class'], axis=1)


# In[29]:


X_train, X_test, y_train, y_test = train_test_split(X, y, test_size = 0.3, random_state = 0)


# In[30]:


def metrics(TP, TN, FP, FN):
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


# #### K Nearest Neighbours (KNN)
# El algoritmo los siguientes pasos:
# 1. Elegir el número de $k$ y una métrica de distancia.
# 2. Encontrar los $k$ vecinos más cercanos del del registro de datos que queremos clasificar.
# 3. Asignar la etiqueta de clase por mayoría simple.
# 
# <img src="KNN_example.png" width="300">
# 
# **Empates:** En este caso, la implementación de SKlearn preferirá los vecinos con una distancia más cercana al dato a clasificar. Si los vecinos tienen una distancia similar, entonces el algoritmo elegirá la etiqueta que aparezca en primer lugar en el conjunto de datos de entrenamiento.
# 
# [Documentación](https://scikit-learn.org/stable/modules/generated/sklearn.neighbors.KNeighborsClassifier.html)

# In[31]:


from sklearn.neighbors import KNeighborsClassifier


# In[32]:


knn_model = KNeighborsClassifier(n_neighbors=5, p=2, metric='minkowski')
knn_model.fit(X_train, y_train)
y_pred_knn = knn_model.predict(X_test)


# In[33]:


cm_knn = confusion_matrix(y_test, y_pred_knn)
sns.heatmap(cm_knn, annot=True, fmt='d', cmap="crest")
plt.xlabel('Predicted')
plt.ylabel('Truth')
plt.show()


# In[34]:


TP = cm_knn[1,1]
TN = cm_knn[0,0]
FP = cm_knn[0,1]
FN = cm_knn[1,0]
metrics(TP,TN,FP,FN)


# #### Naive Bayes
# El modelo probabilísitco de estos clasificadores se basa en el Teorema de Bayes, y se **supone que las variables predictoras son independientes entre sí**, es decir, la presencia de una determinada característica no tiene relación con la presencia de otra característica. En la práctica esta suposición de independencia por lo general no se cumple.
# 
# [Documentación](https://scikit-learn.org/stable/modules/generated/sklearn.naive_bayes.GaussianNB.html)

# In[35]:


from sklearn.naive_bayes import GaussianNB


# In[36]:


nb_model = GaussianNB()
nb_model.fit(X_train, y_train)
y_pred_nb = nb_model.predict(X_test)


# In[37]:


cm_nb = confusion_matrix(y_test, y_pred_nb)
sns.heatmap(cm_nb, annot=True, fmt='d', cmap="crest")
plt.xlabel('Predicted')
plt.ylabel('Truth')
plt.show()


# In[38]:


TP = cm_nb[1,1]
TN = cm_nb[0,0]
FP = cm_nb[0,1]
FN = cm_nb[1,0]
metrics(TP,TN,FP,FN)


# #### Decision Tree
# Selecciona el mejor atributo para dividir los datos basándose en una métrica: como la entropía o el indice de Gini, que mide el nivel de impureza o aleatoriedad en los subconjuntos. El objetivo es encontrar el atributo que maximice la ganancia de información o la reducción de impurezas tras la división.
# 
# [Documentación](https://scikit-learn.org/stable/modules/generated/sklearn.tree.DecisionTreeClassifier.html)

# In[39]:


from sklearn.tree import DecisionTreeClassifier


# In[40]:


tree_model = DecisionTreeClassifier()
tree_model.fit(X_train, y_train)
y_pred_tree = tree_model.predict(X_test)


# In[41]:


cm_tree = confusion_matrix(y_test, y_pred_tree)
sns.heatmap(cm_tree, annot=True, fmt='d', cmap="crest")
plt.xlabel('Predicted')
plt.ylabel('Truth')
plt.show()


# In[42]:


TP = cm_tree[1,1]
TN = cm_tree[0,0]
FP = cm_tree[0,1]
FN = cm_tree[1,0]
metrics(TP,TN,FP,FN)


# #### Random Forest
# La decisión media de un grupo suele ser mejor que la decisión de un solo individuo. Esta es la misma linea de pensamiento que sustenta este algoritmo, el cual combina los resultados de múltiples árboles de decision para realizar sus predicciones. 
# 
# En primer lugar, cada árbol de decisión se entrena en un subconjunto diferente de datos. Para obtener este subconjunto se realiza un muestreo con reemplazo de los datos originales.
# 
# <img src="RF_explanation.png" width="600">
# 
# El algoritmo selecciona un subconjunto aleatorio de la lista de características (variables predictoras) en cada división de cada arbol de decisión.
# 
# <img src="RF_explanation1.png" width="600">
# 
# [Documentación](https://scikit-learn.org/stable/modules/generated/sklearn.ensemble.RandomForestClassifier.html)

# In[43]:


from sklearn.ensemble import RandomForestClassifier


# In[44]:


rfc_model = RandomForestClassifier(n_estimators=100, max_features='sqrt')
rfc_model.fit(X_train, y_train)
y_pred_rfc = rfc_model.predict(X_test)


# In[45]:


cm_rfc = confusion_matrix(y_test, y_pred_rfc)
sns.heatmap(cm_rfc, annot=True, fmt='d', cmap="crest")
plt.xlabel('Predicted')
plt.ylabel('Truth')
plt.show()


# In[46]:


TP = cm_rfc[1,1]
TN = cm_rfc[0,0]
FP = cm_rfc[0,1]
FN = cm_rfc[1,0]
metrics(TP,TN,FP,FN)


# #### AdaBoost
# 
# <img src="ABC_idea.webp" width="600">
# 
# [Documentación](https://scikit-learn.org/stable/modules/generated/sklearn.ensemble.AdaBoostClassifier.html)

# In[47]:


from sklearn.ensemble import AdaBoostClassifier


# In[54]:


abc_model = AdaBoostClassifier(n_estimators=100, algorithm='SAMME')
abc_model.fit(X_train, y_train)
y_pred_abc = abc_model.predict(X_test)


# In[55]:


cm_abc = confusion_matrix(y_test, y_pred_abc)
sns.heatmap(cm_abc, annot=True, fmt='d', cmap="crest")
plt.xlabel('Predicted')
plt.ylabel('Truth')
plt.show()


# In[ ]:


TP = cm_abc[1,1]
TN = cm_abc[0,0]
FP = cm_abc[0,1]
FN = cm_abc[1,0]

metrics(TP, TN, FP, FN)


# #### Curva ROC

# In[56]:


fpr_knn, tpr_knn, thresholds_knn = roc_curve(y_test, y_pred_knn)
fpr_nb, tpr_nb, thresholds_nb = roc_curve(y_test, y_pred_nb)
fpr_tree, tpr_tree, thresholds_tree = roc_curve(y_test, y_pred_tree)
fpr_rfc, tpr_rfc, thresholds_rfc = roc_curve(y_test, y_pred_rfc)
fpr_abc, tpr_abc, thresholds_abc = roc_curve(y_test, y_pred_abc)

plt.figure(figsize=(6,4))
plt.plot(fpr_knn, tpr_knn, linewidth=2, label='KNN')
plt.plot(fpr_nb, tpr_nb, linewidth=2, label='NB')
plt.plot(fpr_tree, tpr_tree, linewidth=2, label='Tree')
plt.plot(fpr_rfc, tpr_rfc, linewidth=2, label='RF')
plt.plot(fpr_abc, tpr_abc, linewidth=2, label='AB')
plt.plot([0,1], [0,1], 'k--')

plt.title('ROC curves')
plt.xlabel('False Positive Rate (1 - Specificity)')
plt.ylabel('True Positive Rate (Sensitivity)')
plt.legend()
plt.show()


# In[ ]:





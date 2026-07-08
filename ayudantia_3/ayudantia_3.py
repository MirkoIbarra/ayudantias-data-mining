#!/usr/bin/env python
# coding: utf-8

# # Práctica 3: Algoritmos de recomendación
# 
# **Ayudante:** Mirko Ibarra Troncoso <br>
# 
# *Data Mining (2024-1)*<br>
# *Miércoles 03 de Abril de 2024*

# ## Librerías

# In[3]:


import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler


# ## Clustering

# En machine learning, *clustering* es una técnica de **aprendizaje no supervisado** que agrupa los datos basándose en la similitud entre el conjunto de datos.

# ### 1. Clústering Jerárquico

# **¿Qué es el Clustering Jerárquico?** <br>
# Es un método de análisis de conglomerados (clusters) en Data Mining que crea una representación jerárquica de los clusters en un conjunto de datos. <br>
# El método comienza tratando cada punto de los datos como un cluster independiente y, a continuación, combina iterativamente los clusters más cercanos hasta que se alcanza un criterio de detención. El resultado de la agrupación jerárquica es una estructura en forma de árbol, denominada *dendograma*, que ilustra las relaciones jerárquicas entre los conglomerados. 

# #### Ejemplo 1

# Dada la siguiente matriz de distancias entre cinco individuos $A1, A2, A3, A4$ y $A5$, construya un clustering jerárquico utilizando la agregación del salto maximo o la agregación del salto mínimo.

# In[4]:


ej1_dist_matrix = [[0.0, 3.5, 4.0, 2.8, 1.0],
                   [3.5, 0.0, 1.2, 6.0, 2.0],
                   [4.0, 1.2, 0.0, 6.4, 3.0],
                   [2.8, 6.0, 6.4, 0.0, 4.2],
                   [1.0, 2.0, 3.0, 4.2, 0.0]]


# In[5]:


ej1_table = pd.DataFrame(data=ej1_dist_matrix, index=['A1','A2','A3','A4','A5'], columns=['A1','A2','A3','A4','A5'])
ej1_table


# Existen diferentes índices de disimilitud: Distancia Euclidianda, Distancia Euclidiana de las varianzas, Distancia de Minkowski, etc. <br>
# Ahora, **¿cómo se construye el árbol?** <br>
# Para ello debemos considerar un **Indice de Agregación** el cual es una función que permite cuantificar la *similitud* entre grupos de objetos del conjunto a clasificar.  Existen diferentes tipos de agregaciones:
# Ward, Salto Mínimo, Salto Máximo, del Promedio de las Disimilitudes, etc. 

# Para nuestro ejemplo utilizaremos la Agregación del Salto Mínimo.

# In[6]:


ej1_min_dist_matrix = [[0.0, 2.0, 3.0, 2.8],
                       [2.0, 0.0, 1.2, 6.0],
                       [3.0, 6.0, 0.0, 6.4],
                       [2.8, 6.0, 6.4, 0.0]]


# In[7]:


ej1_table = pd.DataFrame(data=ej1_min_dist_matrix, index=['{A1,A5}','A2','A3','A4'], columns=['{A1,A5}','A2','A3','A4'])
ej1_table


# In[8]:


ej1_min_dist_matrix_1 = [[0.0, 2.0, 2.8],
                         [2.0, 0.0, 6.0],
                         [2.8, 6.0, 0.0]]


# In[9]:


ej1_tabla = pd.DataFrame(data=ej1_min_dist_matrix_1, index=['{A1,A5}','{A2,A3}','A4'], columns=['{A1,A5}','{A2,A3}','A4'])
ej1_tabla


# In[10]:


ej1_min_dist_matrix_2 =[[0.0, 2.8],
                        [2.8, 0.0]]


# In[11]:


ej1_tabla = pd.DataFrame(data=ej1_min_dist_matrix_2, index=['{A1,A2,A3,A5}','A4'], columns=['{A1,A2,A3,A5}','A4'])
ej1_tabla


# Ahora, revisaremos la librería encargada de realizar todo estos cálculos por nosotros: *[scipy.cluster.hierarchy](https://docs.scipy.org/doc/scipy/reference/cluster.hierarchy.html)*

# In[12]:


import scipy.cluster.hierarchy as shc


# En primera instancia ocuparemos la función: *[linkage](https://docs.scipy.org/doc/scipy/reference/generated/scipy.cluster.hierarchy.linkage.html#scipy.cluster.hierarchy.linkage)* la cual realiza un clustering jerárquico. 

# In[14]:


from scipy.spatial.distance import squareform 


# In[15]:


ej1_condensed = squareform(ej1_dist_matrix)
ej1_condensed


# In[16]:


ej1_cj = shc.linkage(ej1_condensed, method='single')
ej1_cj


# Luego, para observar el *dendograma* para nuestro ejemplo utilizamos la función: *[dendogram](https://docs.scipy.org/doc/scipy/reference/generated/scipy.cluster.hierarchy.dendrogram.html)*  

# In[17]:


ej1_dend = shc.dendrogram(ej1_cj)


# Realizaremos el mismo ejercicio pero considerando la agregación del salto máximo:

# In[18]:


ej1_table = pd.DataFrame(data=ej1_dist_matrix, index=['A1','A2','A3','A4','A5'], columns=['A1','A2','A3','A4','A5'])
ej1_table


# In[19]:


ej1_max_dist_matrix = [[0.0, 3.5, 4.0, 4.2],
                       [3.5, 0.0, 1.2, 6.0],
                       [4.0, 1.2, 0.0, 6.4],
                       [4.2, 6.0, 6.4, 0.0]]


# In[20]:


ej1_table = pd.DataFrame(data=ej1_max_dist_matrix, index=['{A1,A5}','A2','A3','A4'], columns=['{A1,A5}','A2','A3','A4'])
ej1_table


# In[21]:


ej1_max_dist_matrix_1 = [[0.0, 4.0, 4.2],
                         [4.0, 0.0, 6.4],
                         [4.2, 6.4, 0.0]]


# In[22]:


ej1_table = pd.DataFrame(data=ej1_max_dist_matrix_1, index=['{A1,A5}','{A2,A3}','A4'], columns=['{A1,A5}','{A2,A3}','A4'])
ej1_table


# In[23]:


ej1_max_dist_matrix_2 = [[0.0, 6.4],
                         [6.4, 0.0]]
ej1_table = pd.DataFrame(data=ej1_max_dist_matrix_2, index=['{A1,A2,A3,A5}','A4'], columns=['{A1,A2,A3,A5}','A4'])
ej1_table


# In[26]:


ej1_dend_max = shc.dendrogram(shc.linkage(squareform(ej1_dist_matrix), method='median'))


# #### Ejemplo 2: Iris Dataset 
# <img src="https://www.embedded-robotics.com/wp-content/uploads/2022/01/Iris-Dataset-Classification.png" alt="drawing" width="1000">

# In[27]:


iris_url = "https://archive.ics.uci.edu/ml/machine-learning-databases/iris/iris.data"
iris_df = pd.read_csv(iris_url, names=['Sepal length (cm)','Sepal width (cm)','Petal length (cm)','Petal width (cm)','Species']) 
iris_df


# Trabajaremos solo con las variables numéricas de nuestro dataset

# In[28]:


features = ['Sepal length (cm)','Sepal width (cm)','Petal length (cm)','Petal width (cm)']
iris_data = iris_df.loc[:, features].values
iris_data_std = StandardScaler().fit_transform(iris_data)
iris_data_std


# In[29]:


plt.figure(figsize=(20, 14))
plt.title("Iris Dendogram")
iris_dend = shc.dendrogram(shc.linkage(iris_data_std, method='ward'))


# **¿Cuánto es el número de clústers óptimo?** <br>
# Esto no es una tarea sencilla y depende en gran medida de los datos y del contexto del problema. Sin embargo, existen varios métodos que pueden ayudar a estimar un buen número de clústers. 

# In[30]:


def plot_gap(data):
    # Calculate distances between points or groups of points
    Z = shc.linkage(data, metric='euclidean', method='ward')

    #Obtain the last 10 distances between points
    last = Z[-10:, 2]
    num_clusters = np.arange(1, len(last) + 1)

    # Calculate Gap
    gap = np.diff(last, n=2) #second derivative
    plt.plot(num_clusters[:-2] + 1, gap[::-1], 'ro-', markersize=8, lw=2)
    plt.show()


# Compara la dispersión dentro del cluster con su esperanza bajo una distribución de referencia nula apropiada.

# In[31]:


plot_gap(iris_data_std)


# In[33]:


from sklearn.cluster import AgglomerativeClustering
cluster = AgglomerativeClustering(n_clusters=2, linkage='ward')
cluster.fit_predict(iris_data_std)
plt.figure(figsize=(10,7))
plt.scatter(iris_data_std[:,1], iris_data_std[:,2], c=cluster.labels_, cmap='rainbow')


# ### 2. K-Means Clustering

# Este procedimiento asigna a cada punto de los datos uno de los $K$ clústers dependiendo de la distancia de dicho a punto al centro de los clústers. <br>
# 
# **Algoritmo:**
# 1. Establecemos el número de clusters y se asigna aleatoriamente el centroide de cada cluster en el espacio,
# 2. Cada punto de los datos se le asigna un cluster en función de su distancia al centroide del cluster,
# 3. Luego de asignar cada punto a uno de los clusters se recalculan los centroides de cada cluster.
# 
# Repetimos estos pasos hasta que encontremos los "mejores" clusters.

# <img src="https://miro.medium.com/v2/resize:fit:640/format:webp/1*BAaNLpVupzkS_JXb933VYA.gif" alt="drawing" width="400">

# #### Ejemplo 3:
# Utilizaremos la libreria de sklearn: [make_blobs](https://scikit-learn.org/stable/modules/generated/sklearn.datasets.make_blobs.html). La cual genera un conjunto de datos sintéticos especialmente util para simular situaciones de clustering. 

# In[34]:


from sklearn.datasets import make_blobs


# In[38]:


X,y = make_blobs(n_samples = 500,
                 n_features = 4,
                 centers = 4,
                 cluster_std = 2.5,
                 random_state = 23)
 
plt.grid(True)
plt.scatter(X[:,0],X[:,1], marker='o', s=20)
plt.show()


# In[43]:


X


# Utilizaremos la función: [KMeans](https://scikit-learn.org/stable/modules/generated/sklearn.cluster.KMeans.html) de scikit_learn para predecir los clusters de nuestros datos

# In[41]:


from sklearn.cluster import KMeans


# In[73]:


km = KMeans(n_clusters=6,  #numero clusters
            init='random',  #random de los centroides
            n_init=10, # cuantas veces repito el algoritmo entero
            max_iter=300, # 
            tol=1e-04, #tolerancia relativa con respecto a la norma de Frobenius
            random_state=0)


# In[74]:


y_km = km.fit_predict(X)


# In[75]:


y_km


# In[76]:


plt.scatter(X[:,2],
           X[:,3],
           c=y_km,
           marker='o',
           s=20)
plt.grid(),plt.show()


# **¿Numero óptimo de clusters?**

# Para estimar el número óptimo de clusters en K-Means utilizamos el **Criterio de la Inercia** el cual busca:
# 1. Minimizar la distancia Intra-Cluster, y
# 2. Maximizar la distancia Inter-Clusters.

# 1. **Elbow Method:** Este método implica ejecutar el clustering jerárquico para un rango de números de clusters y para cada número, calcular la suma de las distancias al cuadrado desde cada punto hasta su centroide asignado,
# 2. **Silhouette Method:** Este método mide cuán cerca está cada muestra de los clusters vecinos. Los valores de coeficiente de silueta oscilan entre -1 y 1. Un valor alto indica que la muestra está bien emparejada con su propio cluster y mal emparejada con los clusters vecinos.

# In[55]:


import plotly.express as px
from sklearn.metrics import silhouette_score


# In[80]:


def inertia(data, clusters):
    sse = []
    K = np.arange(1,clusters+1)
    for k in K:
        km = KMeans(n_clusters=k, random_state=2)
        km.fit(data)
        sse.append(km.inertia_)
    # Gráfico para la inercia
    df_inertia = pd.DataFrame({'Clusters': K, 'Inertia':sse})
    fig_inertia = px.line(df_inertia, x="Clusters", y="Inertia", title="Elbow Method")
    fig_inertia.show()


# In[58]:


def silhouette(data, clusters):
    score= []
    K = np.arange(2,clusters+1)
    for k in K:
        km = KMeans(n_clusters=k, random_state=2)
        km.fit(data)
        score.append(silhouette_score(data, km.labels_))
    # Gráfico para el score
    df_score = pd.DataFrame({'Clusters': K, 'Score':score})
    fig_score = px.line(df_score, x="Clusters", y="Score", title="Silhouette Score")
    fig_score.show()


# In[59]:


inertia(X,20)


# In[60]:


silhouette(X,20)


# #### Ejemplo 4: Iris-Dataset con K-Means

# In[77]:


iris_url = "https://archive.ics.uci.edu/ml/machine-learning-databases/iris/iris.data"
iris_df = pd.read_csv(iris_url, names=['Sepal length (cm)','Sepal width (cm)','Petal length (cm)','Petal width (cm)','Species']) 
features = ['Sepal length (cm)','Sepal width (cm)','Petal length (cm)','Petal width (cm)']
iris_data = iris_df.loc[:, features].values
iris_data_std = StandardScaler().fit_transform(iris_data)


# In[81]:


inertia(iris_data_std, 5)


# In[79]:


silhouette(iris_data_std, 5)


# In[82]:


iris_km = KMeans(n_clusters=2,  #numero clusters
            init='random',  #random de los centroides
            n_init=10, # cuantas veces repito el algoritmo entero
            max_iter=300, # 
            tol=1e-04, #tolerancia relativa con respecto a la norma de Frobenius
            random_state=0)
y_km = iris_km.fit_predict(iris_data_std)


# In[84]:


plt.figure(figsize=(10, 7))
plt.scatter(iris_data_std[:,1], iris_data_std[:,2], c=y_km, cmap='rainbow')


# #### Ejemplo 5: Imagen

# In[85]:


from sklearn.datasets import load_sample_image


# In[86]:


image = load_sample_image("flower.jpg")
w, h, d = original_shape = tuple(image.shape)
print (w, h, d)
#ax = plt.axes([0, 0, 1, 1])
plt.axis('off')
plt.imshow(image)


# In[87]:


image_array = np.reshape(image, (w * h, d))
image_array


# In[90]:


inertia(image_array,5)


# In[107]:


n_colors = 6
image_km = KMeans(n_clusters=n_colors, random_state=0)
image_labels = image_km.fit_predict(image_array)


# In[105]:


def recreate_image(codebook, labels, w, h):
    d = codebook.shape[1]
    image = np.zeros((w, h, d))
    label_idx = 0
    for i in range(w):
        for j in range(h):
            image[i][j] = codebook[labels[label_idx]]
            label_idx += 1
    return image


# In[108]:


plt.clf()
ax = plt.axes([0, 0, 1, 1])
plt.axis('off')
plt.imshow(recreate_image(image_km.cluster_centers_, image_labels, w, h).astype("B"))


# #### Ejercicio

# In[110]:


Archivo= 'shopping-data.csv'
customer_data = pd.read_csv(Archivo)
print(customer_data.shape)
customer_data


# In[ ]:





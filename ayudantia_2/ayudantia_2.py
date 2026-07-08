#!/usr/bin/env python
# coding: utf-8

# # Práctica 2: Análisis de Componentes Principales (PCA)
# 
# **Ayudante:** Mirko Ibarra Troncoso <br>
# 
# *Data Mining (2024-1)*<br>
# *Miércoles 20 de Marzo de 2024*

# ## Librerías 

# In[1]:


from sklearn import datasets
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
import pandas as pd
import matplotlib.pyplot as plt
import numpy as np


# ## ¿Qué es el PCA? 
# 
# El análisis de componentes principales, o PCA, es una técnica muy utilizada para aplicaciones como la reducción de la dimensionalidad, la compresión de datos con pérdidas, la extracción de características y la visualización de datos. <br>
# 
# Hay dos definiciones de PCA comúnmente utilizadas que dan lugar al mismo algoritmo:
# 
# 1. Se puede definir como la proyección ortogonal de los datos en un espacio lineal de menor dimensión, conocido como *subespacio principal*, de modo que se maximiza la varianza de los datos proyectados. (Hotelling, 1993).
#    
# 2. De manera equivalente, se puede definir como la proyección lineal que minimiza el costo promedio de proyección, definido como la distancia media cuadrática entre los puntos de datos y sus proyecciones. (Pearson, 1901).
# 
# <img src="PCA_orthogonal_projection.png" alt="drawing" width="400">

# ## Algoritmo 
# 1. **Estandarizar los datos:** para evitar que las características con mayor varianza dominen el análisis. 
# 2. **Construir la matriz de covarianza:** captura la variación conjunta de las características del conjunto de datos.
# 3. **Descomponer la matriz de covarianza de acuerdo a sus valores y vectores propios:** Los vectores propios representan las direcciones de máximo cambio en los datos, y los valores propios representan la magnitud de este cambio en cada dirección.
# 4. **Ordenar los vectores propios en función de los valores propios en orden descendente:** esto se hace porque queremos mantener las direcciones de máximo cambio en los datos.
# 5. **Construir la matriz de proyección:** Esta matriz se construye con los vectores propios seleccionados. Luego, se utiliza esta matriz para transformar los datos originales a un espacio de menor dimensión. Estas nuevas características son las que llamamos *componentes principales*.

# ### Ejemplo 1: Iris Dataset 
# <img src="https://www.embedded-robotics.com/wp-content/uploads/2022/01/Iris-Dataset-Classification.png" alt="drawing" width="1000">

# Utilizaremos un [Toy Dataset](https://scikit-learn.org/stable/datasets/toy_dataset.html) incluido en Scikit-Learn. Consta de 150 observaciones de flores de iris, incluida la longitud y anchura de los sépalos y pétalos de cada flor, así como la especie de la flor.

# In[2]:


iris_url = "https://archive.ics.uci.edu/ml/machine-learning-databases/iris/iris.data"
iris_df = pd.read_csv(iris_url, names=['Sepal length (cm)','Sepal width (cm)','Petal length (cm)','Petal width (cm)','Species']) 
iris_df.head()


# In[3]:


print('Se tienen {} clases de flores: {}'.format(iris_df.Species.nunique(),iris_df.Species.unique()))


# In[4]:


iris_df.info()


# In[5]:


iris_df.describe()


# Pre-procesamos el dataset ya que las características están todas en diferentes escalas. Para llevarlas a una escala común utlizamos [*StandardScaler*](https://scikit-learn.org/stable/modules/generated/sklearn.preprocessing.StandardScaler.html) que transforma las características para que tengan media cero y varianza uno.

# In[7]:


std_scaler = StandardScaler()
iris_df_scaled = std_scaler.fit_transform(iris_df.drop('Species',axis=1))
len(iris_df_scaled)


# Realizamos [PCA](https://scikit-learn.org/stable/modules/generated/sklearn.decomposition.PCA.html#sklearn.decomposition.PCA.fit_transform) en el conjunto de datos preprocesados 

# In[8]:


n_components = 2
pca = PCA(n_components)
pc_iris = pca.fit_transform(iris_df_scaled)
pc_iris_df = pd.DataFrame({'PC 1': pc_iris[:,0], 'PC 2': pc_iris[:,1]})
final_iris_df = pd.concat([pc_iris_df , iris_df[['Species']]], axis = 1) 
final_iris_df


# El siguiente código devuelve los vectores propios de la matriz de covarianza de los datos, que son las *componentes principales*. Cada vector propio representa una dirección en el espacio de características original a lo largo de la cual los datos varían más.

# In[9]:


pca.components_


# Ploteamos nuestra nube de puntos en el plano de las componentes principales

# In[10]:


dict = {"Iris-setosa":"0", "Iris-versicolor":"1", "Iris-virginica":"2"}
plt.figure(figsize=(10,10))
plt.scatter(pc_iris[:,0], pc_iris[:,1], c=final_iris_df["Species"].map(dict).astype(int), cmap='plasma')
plt.xlabel('PC1')
plt.ylabel('PC2')
plt.grid()


# Para poder visualizar de manera interactiva el gráfico utlizaremos la librería [plotly.express](https://plotly.com/python-api-reference/generated/plotly.express.scatter.html)

# In[11]:


import plotly.express as px
fig = px.scatter(final_iris_df, x='PC 1', y='PC 2', color=final_iris_df['Species'], title='PCA by two components')
fig.show()


# **¿Cómo medir qué parte de la varianza total se recoge en el número de componentes principales que acabamos de elegir?** <br>
# El atributo *explained_variance_Ratio_* captura la proporción de la varianza total que recoje cada componente principal

# In[12]:


pca.explained_variance_ratio_


# In[13]:


print('La varianza explicada por la primera y segunda componente principal es {} y {}, respectivamente.'.format(pca.explained_variance_ratio_[0], pca.explained_variance_ratio_[1]))


# In[14]:


print('La varianza total explicada con {} componentes principales es: {}'.format(len(pca.components_), sum(pca.explained_variance_ratio_)))


# **Círculo de correlación** <br>

# In[15]:


(fig, ax) = plt.subplots(figsize=(12, 12))
for i in range(0, 4):
    ax.arrow(0,
             0,  #coordenadas de donde se inicia la flecha
             pca.components_[0, i],  
             pca.components_[1, i], 
             head_width=0.02,
             head_length=0.02)

    plt.text(pca.components_[0, i] + 0.01, #con esto agregamos el texto de cada flecha correspondiente  a cada feature
         pca.components_[1, i] + 0.01,
         iris_df.columns.values[i])

an = np.linspace(0, 2 * np.pi, 100)
plt.plot(np.cos(an), np.sin(an))  # Agregamos el círculo unitario como referencia de escala
plt.axis('equal')
ax.set_title('Círculo de correlación')
plt.show()


# Para interpretar el gráfico anterior debemos observar el ángulo entre pares de flechas:
# 1. ángulo << 90°: variables correlacionadas positivamente,
# 2. ángulo $\approx$ 90°: las variables no están correlacionas, y
# 3. ángulo $\approx$ 180°: correlación negativa entre las variables.
# 
# El largo de cada flecha muestra el "pocentaje de explicación" de cada variable en el plano de la Componente Principal 1 y 2.

# **¿Que ocurre con la varianza si aumentamos el número de componentes principales?**

# In[16]:


nums = np.arange(4)
var_ratio = []
for num in nums:
  pca = PCA(n_components=num)
  pca.fit(iris_df_scaled)
  var_ratio.append(np.sum(pca.explained_variance_ratio_))


# In[17]:


plt.figure(figsize=(8,4),dpi=100)
plt.grid()
plt.plot(nums,var_ratio,marker='o')
plt.xlabel('n_componentes')
plt.ylabel('Varianza Explicada')
plt.title('n_componentes vs. Varianza Explicada')


# ### Ejemplo 2: Digits Dataset
# 

# En este programa trabajaremos con un conjunto de dígitos escritos a mano. Cada dato en este conjunto corresponde a una imagen de 8x8, representada por un vector de largo 64.

# In[18]:


digits_dict = datasets.load_digits(as_frame=True) 
digits_dict.keys()


# A continuación observaremos el tamaño de  nuestro conjunto de datos

# In[19]:


digits_dict.data.shape


# In[20]:


digits_dict.data


# In[21]:


digits_dict.target


# In[22]:


digits_df = digits_dict.frame
digits_df


# In[23]:


digits_df.target.unique()


# Observamos el tamaño de cada imagen

# In[24]:


digits_dict.images.shape


# Graficaremos algunos números:

# In[25]:


fig = plt.figure(figsize=(4,4)) 
fig.subplots_adjust(left=0, right=1, bottom=0, top=1, hspace=0.05, wspace=0.05) 
for i in range(64): 
    ax = fig.add_subplot(8, 8, i+1, xticks=[], yticks=[]) 
    ax.imshow(digits_dict.images[i], cmap=plt.cm.bone, interpolation='nearest') 
plt.show()


# Las variables categóricas se encuentran almacenadas en la columna: *target*, renombraremos dicha columna para una fácil interpretación

# In[26]:


digits_df.rename(columns={'target':'number'}, inplace = True)
digits_df.head()


# In[27]:


digits_df.describe()


# Aplicaremos componentes principales y veremos cuántas componentes son necesarias para explicar un 95% de la varianza. 

# In[30]:


std_scaler = StandardScaler()
digits_df_scaled = std_scaler.fit_transform(digits_dict.data)


# In[31]:


pca_digits_std = PCA()
pca_digits_std.fit_transform(digits_df_scaled)
np.cumsum(pca_digits_std.explained_variance_ratio_)


# In[28]:


pca_digits = PCA()
pca_digits.fit_transform(digits_dict.data)
np.cumsum(pca_digits.explained_variance_ratio_)


# Varianza acumulada para datos no estandarizados

# In[29]:


exp_var_cumul_ns = np.cumsum(pca_digits.explained_variance_ratio_)
px.area(
    x=range(1, exp_var_cumul_ns.shape[0] + 1),
    y=exp_var_cumul_ns,
    labels={"x": "# Components", "y": "Explained Variance"}
)


# Varianza acumulada para datos estandarizados

# In[32]:


exp_var_cumul_std = np.cumsum(pca_digits_std.explained_variance_ratio_)
px.area(
    x=range(1, exp_var_cumul_std.shape[0] + 1),
    y=exp_var_cumul_std,
    labels={"x": "# Components", "y": "Explained Variance"}
)


# En la función PCA podemos ingresar el porcentaje de la varianza deseada a representar en vez del número de componentes principales

# In[33]:


variance = 0.95
pca_digits = PCA(variance) 
X_proj = pca_digits.fit_transform(digits_df_scaled) 
exp_var_cumul = np.cumsum(pca_digits.explained_variance_ratio_)
exp_var_cumul


# In[34]:


print('La dimensión de nuestros datos originalmente es {}, en cambio si quisiéramos explicar {} de la varianza necesitamos {} componentes.'.format(digits_dict.data.shape[1], variance, X_proj.shape[1]))


# Podríamos de todas formas intentar graficar nuestro dataset

# In[35]:


plt.scatter(X_proj[:,0], X_proj[:,1], c = digits_dict.target)
plt.colorbar()
plt.show()


# Por lo tanto, acá no podemos aplicar correctamente PCA.

# ### Ejemplo 3: Olivetti faces
# El data-set [Olivetti faces](https://scikit-learn.org/stable/modules/generated/sklearn.datasets.fetch_olivetti_faces.html) contiene 400 imágenes de tamaño 64x64. Nuestro objetivo será comprobar si es posible comprimir imágenes utilizando Componentes Principales y observar cuánta información logramos capturar. 

# In[36]:


from sklearn.datasets import fetch_olivetti_faces
oliv_dict = fetch_olivetti_faces()
print(oliv_dict.keys())


# In[39]:


print(oliv_dict.DESCR)


# In[40]:


print('Donde nuestro conjunto de datos tiene dimensión: {}'.format(oliv_dict.data.shape))


# Graficaremos algunas imágenes:

# In[41]:


get_ipython().run_line_magic('matplotlib', 'inline')
fig = plt.figure(figsize=(6,6)) 
fig.subplots_adjust(left=0, right=1, bottom=0, top=1, hspace=0.05, wspace=0.05) 

for i in range(36): 
    ax = fig.add_subplot(6, 6, i+1, xticks=[], yticks=[]) 
    ax.imshow(oliv_dict.images[i], cmap=plt.cm.bone, interpolation='nearest') 
plt.show()


# Aplicaremos PCA para reducir la dimensión de cada imagen a 8x8 pixeles

# In[42]:


std_scaler = StandardScaler()
oliv_df_scaled = std_scaler.fit_transform(oliv_dict.data)


# In[47]:


n_components = 64
pca_oliv = PCA(n_components) 
X_proj = pca_oliv.fit_transform(oliv_dict.data) 
print(X_proj.shape)


# In[48]:


print('Con {} componentes principales logramos explicar {} de la varianza.'.format(n_components, np.sum(pca_oliv.explained_variance_ratio_)))


# Graficaremos las imágenes generadas a partir de PCA 

# In[49]:


fig = plt.figure(figsize=(8,8)) 
fig.subplots_adjust(left=0, right=1, bottom=0, top=1, hspace=0.05, wspace=0.05)

for i in range(10): 
    ax = fig.add_subplot(5, 5, i+1, xticks=[], yticks=[]) 
    ax.imshow(np.reshape(pca_oliv.components_[i,:], (64,64)), cmap=plt.cm.bone, interpolation='nearest')


# Para notar gráficamente que tan buena fué la compresión podemos aplicar PCA inverso

# In[50]:


X_inv_proj = pca_oliv.inverse_transform(X_proj)

X_proj_img = np.reshape(X_inv_proj,(400,64,64)) 

fig = plt.figure(figsize=(6,6)) 
fig.subplots_adjust(left=0, right=1, bottom=0, top=1, hspace=0.05, wspace=0.05) 

for i in range(36): 
    ax = fig.add_subplot(6, 6, i+1, xticks=[], yticks=[]) 
    ax.imshow(X_proj_img[i], cmap=plt.cm.bone, interpolation='nearest')


# ### Ejemplo 4: Imagen a color
# En este ejemplo utilizaremos una imagen más "compleja", ya que posee colores. 

# In[51]:


import matplotlib.image as mpimg 
img = mpimg.imread('Pajaro.png') 
plt.axis('off')
plt.imshow(img)


# In[52]:


print('La  dimensión de la imagen es {}'.format(img.shape))


# <img src="https://www.researchgate.net/profile/Bhupendra-Pratap-Singh/publication/282798184/figure/fig15/AS:283989639221249@1444719814399/Color-image-representation-and-RGB-matrix.png" alt="drawing" width="1000">

# Convertiremos nuestra imagen que originalmente está representada como un "tensor", a una matriz estándar

# In[53]:


img_r = np.reshape(img, (252, 340*4)) 
print(img_r.shape)
ipca = PCA(33).fit(img_r) 
img_c = ipca.transform(img_r) 
print(img_c.shape) 
print(np.sum(ipca.explained_variance_ratio_))


# Nuestra imagen comprimida con PCA se vería de la siguiente manera 

# In[54]:


plt.axis('off') 
plt.imshow(np.reshape(img_c, (252, 11 ,3)))


# Luego, si aplicamos PCA inverso obtendríamos

# In[55]:


temp = ipca.inverse_transform(img_c) 
print(temp.shape)
temp = np.reshape(temp, (252,340,4)) 
print(temp.shape)


# In[56]:


plt.axis('off') 
plt.imshow(temp)


# ### Ejemplo 5: Wine Dataset
# Utilizaremos un [Toy Dataset](https://scikit-learn.org/stable/datasets/toy_dataset.html) incluido en Scikit-Learn. El cual posee 13 atributos numéricos que representan diferentes características químicas de los vinos como: el contenido de alcohol, la cantidad de ácido málico, la intensidad del color, etc. Además posee una variable categórica que indica la clase del vino.

# In[57]:


wine_dict = datasets.load_wine(as_frame=True)
wine_dict.keys()


# In[58]:


wine_df = wine_dict.frame
wine_df.head()


# Las variables categóricas están almacenadas en la columna: *target*, renonbraremos dicha columna para una facil interpretación

# In[59]:


wine_df.rename(columns={'target':'wine_class'}, inplace = True)
wine_df.head()


# In[ ]:





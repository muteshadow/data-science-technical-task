---
jupyter:
  kernelspec:
    display_name: Python 3 (ipykernel)
    language: python
    name: python3
  language_info:
    codemirror_mode:
      name: ipython
      version: 3
    file_extension: .py
    mimetype: text/x-python
    name: python
    nbconvert_exporter: python
    pygments_lexer: ipython3
    version: 3.14.0
  nbformat: 4
  nbformat_minor: 5
---

::: {#209483d9-525b-4cd8-92b6-a6164d1b372d .cell .code execution_count="1"}
``` python
import numpy as np 
import matplotlib.pyplot as plt 

from sklearn.datasets import make_blobs
from sklearn.cluster import KMeans, AgglomerativeClustering, DBSCAN
```
:::

::: {#46af9d3f-b9bd-4d0f-8095-ed271e3dc941 .cell .code execution_count="2"}
``` python
X, y = make_blobs(
    n_samples=500,
    n_features=2,
    centers=5,
    cluster_std=0.6,
    random_state=0
)

colors = np.array([
    plt.cm.Spectral(val)
    for val in np.linspace(0, 1, len(set(y)))
])

plt.figure(figsize=(8,6))
plt.scatter(X[:,0], X[:,1], c=colors[y], s=20)
plt.title("Original data")
plt.show()
```

::: {.output .display_data}
![](0a52a85b88b006375e202f99745531930fd4fdcc.png)
:::
:::

::: {#d4e21808-cb5e-4925-9022-b2d2a76752d4 .cell .code execution_count="3"}
``` python
agg_complete = AgglomerativeClustering(
    n_clusters=5,
    linkage='complete'
)

pred_complete = agg_complete.fit_predict(X)

plt.figure(figsize=(8,6))
plt.scatter(X[:,0], X[:,1], c=colors[pred_complete], s=20)
plt.title("Agglomerative Clustering - Complete Linkage")
plt.show()
```

::: {.output .display_data}
![](022a8a50b9dea80057ce6c5dcf2ba45f613d6c61.png)
:::
:::

::: {#abe2c1a8-5ead-4a25-8b44-39abddd23bd5 .cell .code execution_count="4"}
``` python
agg_single = AgglomerativeClustering(
    n_clusters=5,
    linkage='single'
)

pred_single = agg_single.fit_predict(X)

plt.figure(figsize=(8,6))
plt.scatter(X[:,0], X[:,1], c=colors[pred_single], s=20)
plt.title("Agglomerative Clustering - Single Linkage")
plt.show()
```

::: {.output .display_data}
![](37158137c0c9e03a30c07f39e46d974aa8ee2ba7.png)
:::
:::

::: {#085ab233-5591-45cb-a8a3-aa1273e4d1ce .cell .code execution_count="5"}
``` python
dbscan = DBSCAN(eps=0.3, min_samples=5)
pred_db = dbscan.fit_predict(X)

# обробка noise (-1)
unique_labels = np.unique(pred_db)
db_colors = np.array([
    plt.cm.Spectral(i / len(unique_labels))
    for i in range(len(unique_labels))
])

label_to_color = {label: db_colors[i] for i, label in enumerate(unique_labels)}

plt.figure(figsize=(8,6))
plt.scatter(
    X[:,0],
    X[:,1],
    c=[label_to_color[l] for l in pred_db],
    s=20
)
plt.title("DBSCAN Clustering")
plt.show()
```

::: {.output .display_data}
![](fe1e1081fb4be1a9e31af19f3771f03d836b2718.png)
:::
:::

::: {#f8b1cbd1-ca02-4cfe-9fac-ff17d0e8832e .cell .code execution_count="6"}
``` python
inertias = []
K_range = range(1, 11)

for k in K_range:
    kmeans = KMeans(n_clusters=k, random_state=0, n_init=10)
    kmeans.fit(X)
    inertias.append(kmeans.inertia_)

plt.figure(figsize=(8,6))
plt.plot(K_range, inertias, marker='o')
plt.title("Elbow Method for KMeans")
plt.xlabel("Number of clusters (k)")
plt.ylabel("Inertia")
plt.show()
```

::: {.output .display_data}
![](703602156dcc7ef47bc0b659a89184ce4db76d55.png)
:::
:::

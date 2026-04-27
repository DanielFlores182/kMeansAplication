import json
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.cm as cm
import seaborn as sns
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.metrics import silhouette_score
import warnings
warnings.filterwarnings('ignore')

plt.rcParams['figure.figsize'] = (10, 6)
plt.rcParams['font.size'] = 12
sns.set_style("whitegrid")


def cargar_datos(ruta_archivo):
    print("Cargando dataset desde JSON...")
    with open(ruta_archivo, 'r', encoding='utf-8') as archivo:
        contenido = json.load(archivo)

    datos = pd.DataFrame(contenido)
    print(f"  Dataset cargado: {datos.shape[0]} libros, {datos.shape[1]} columnas")
    print(f"  Columnas: {list(datos.columns)}\n")
    return datos



def explorar_datos(datos):
    print("Exploracion inicial:")
    print("-" * 50)
    print(f"Total de libros: {len(datos)}")
    print(f"\nPrimeros 3 libros:\n{datos.head(3).to_string()}")
    print(f"\nValores nulos por columna:\n{datos.isnull().sum()}")
    print(f"\nGeneros principales unicos: {datos['genre_1'].nunique()}")
    print(f"Generos secundarios unicos: {datos['genre_2'].nunique()}")
    print(f"\nDistribucion de rating:\n{datos['rating'].describe().round(2)}\n")


def limpiar_y_preparar(datos):
    print("Preparando caracteristicas para KMeans...")
    df = datos.copy()

    df['genre_1'] = df['genre_1'].fillna('Unknown')
    df['genre_2'] = df['genre_2'].fillna('Unknown')

    antes = len(df)
    df.dropna(subset=['rating'], inplace=True)
    print(f"  Filas eliminadas por rating nulo: {antes - len(df)}")

    cod_genre1 = LabelEncoder()
    cod_genre2 = LabelEncoder()

    df['genre_1_cod'] = cod_genre1.fit_transform(df['genre_1'])
    df['genre_2_cod'] = cod_genre2.fit_transform(df['genre_2'])

    print("\n  Mapeo genre_1 (texto → numero):")
    for numero, texto in enumerate(cod_genre1.classes_):
        print(f"    {numero:2d} → {texto}")

    print("\n  Mapeo genre_2 (texto → numero):")
    for numero, texto in enumerate(cod_genre2.classes_):
        print(f"    {numero:2d} → {texto}")

    columnas_kmeans = ['rating', 'genre_1_cod', 'genre_2_cod']
    datos_limpios = df[columnas_kmeans].reset_index(drop=True)
    datos_completos = df.reset_index(drop=True)

    print(f"\n  Datos listos: {len(datos_limpios)} libros con {len(columnas_kmeans)} caracteristicas\n")
    return datos_limpios, datos_completos, cod_genre1, cod_genre2


def normalizar_datos(datos_limpios):
    print("Normalizando datos con StandardScaler...")
    escalador = StandardScaler()
    datos_normalizados = escalador.fit_transform(datos_limpios)
    print("  Normalizacion completa\n")
    return datos_normalizados, escalador


def encontrar_k_optimo(datos_normalizados, k_minimo=2, k_maximo=10):
    print("Buscando K optimo con el Metodo del Codo...")
    lista_inercias = []
    lista_k = range(k_minimo, k_maximo + 1)

    for k in lista_k:
        modelo_temp = KMeans(n_clusters=k, random_state=42, n_init=10)
        modelo_temp.fit(datos_normalizados)
        lista_inercias.append(modelo_temp.inertia_)

    plt.figure()
    plt.plot(lista_k, lista_inercias, marker='o', color='steelblue', linewidth=2)
    plt.xlabel('Numero de Clusters (K)')
    plt.ylabel('Inercia')
    plt.title('Metodo del Codo — Cuantos grupos usar?')
    plt.xticks(lista_k)
    plt.tight_layout()
    plt.savefig('grafica_codo.png', dpi=150)
    plt.show()
    print("  Grafica guardada: grafica_codo.png\n")
    return list(lista_inercias)


def evaluar_silhouette(datos_normalizados, k_minimo=2, k_maximo=10):
    print("Calculando puntuaciones Silhouette...")
    lista_k = range(k_minimo, k_maximo + 1)
    puntuaciones = []

    for k in lista_k:
        modelo_temp = KMeans(n_clusters=k, random_state=42, n_init=10)
        etiquetas_temp = modelo_temp.fit_predict(datos_normalizados)
        puntuacion = silhouette_score(datos_normalizados, etiquetas_temp)
        puntuaciones.append(puntuacion)

    mejor_k = list(lista_k)[puntuaciones.index(max(puntuaciones))]

    plt.figure()
    plt.bar(lista_k, puntuaciones, color='coral', edgecolor='black')
    plt.xlabel('Numero de Clusters (K)')
    plt.ylabel('Puntuacion Silhouette')
    plt.title('Puntuacion Silhouette por numero de clusters')
    plt.xticks(lista_k)
    plt.tight_layout()
    plt.savefig('grafica_silhouette.png', dpi=150)
    plt.show()
    print(f"  Mejor K segun Silhouette: {mejor_k}")
    print("  Grafica guardada: grafica_silhouette.png\n")
    return mejor_k



def entrenar_kmeans(datos_normalizados, numero_clusters):
    print(f"Entrenando KMeans con K={numero_clusters}...")
    modelo_kmeans = KMeans(
        n_clusters=numero_clusters,
        random_state=42,
        n_init=10,
        max_iter=300
    )
    etiquetas_cluster = modelo_kmeans.fit_predict(datos_normalizados)
    print(f"  Modelo entrenado. Inercia final: {modelo_kmeans.inertia_:.2f}\n")
    return modelo_kmeans, etiquetas_cluster



def visualizar_clusters(datos_limpios, etiquetas_cluster, numero_clusters, cod_genre1):
    print("Generando visualizaciones de clusters...")
    df_visual = datos_limpios.copy()
    df_visual['cluster'] = etiquetas_cluster
    colores = cm.get_cmap('tab10', numero_clusters)

    fig, ejes = plt.subplots(1, 2, figsize=(16, 6))

    for cluster_id in range(numero_clusters):
        subconjunto = df_visual[df_visual['cluster'] == cluster_id]
        ejes[0].scatter(
            subconjunto['genre_1_cod'],
            subconjunto['rating'],
            label=f'Cluster {cluster_id}',
            alpha=0.7, s=40,
            color=colores(cluster_id)
        )
    etiquetas_genero = cod_genre1.classes_
    ejes[0].set_xticks(range(len(etiquetas_genero)))
    ejes[0].set_xticklabels(etiquetas_genero, rotation=45, ha='right', fontsize=8)
    ejes[0].set_ylabel('Rating')
    ejes[0].set_title('Clusters: Rating vs Genero Principal')
    ejes[0].legend()

    # Grafica 2: Violin plot de rating por cluster
    datos_violin = [
        df_visual[df_visual['cluster'] == c]['rating'].values
        for c in range(numero_clusters)
    ]
    partes = ejes[1].violinplot(datos_violin, positions=range(numero_clusters), showmedians=True)
    for i, pc in enumerate(partes['bodies']):
        pc.set_facecolor(colores(i))
        pc.set_alpha(0.7)
    ejes[1].set_xlabel('Cluster')
    ejes[1].set_ylabel('Rating')
    ejes[1].set_title('Distribucion de Rating por Cluster')
    ejes[1].set_xticks(range(numero_clusters))
    ejes[1].set_xticklabels([f'Cluster {c}' for c in range(numero_clusters)])

    plt.suptitle(f'Agrupamiento KMeans — {numero_clusters} Clusters', fontsize=14, y=1.02)
    plt.tight_layout()
    plt.savefig('grafica_clusters.png', dpi=150, bbox_inches='tight')
    plt.show()
    print("  Grafica guardada: grafica_clusters.png\n")


def visualizar_generos_por_cluster(datos_completos, etiquetas_cluster, numero_clusters):
    print("Generando grafica de generos por cluster...")
    df = datos_completos.copy()
    df['cluster'] = etiquetas_cluster

    fig, ejes = plt.subplots(1, numero_clusters, figsize=(5 * numero_clusters, 5), sharey=False)
    if numero_clusters == 1:
        ejes = [ejes]

    for cluster_id in range(numero_clusters):
        subconjunto = df[df['cluster'] == cluster_id]
        conteo_generos = subconjunto['genre_1'].value_counts().head(5)
        ejes[cluster_id].barh(conteo_generos.index, conteo_generos.values, color='steelblue')
        ejes[cluster_id].set_title(f'Cluster {cluster_id}\n({len(subconjunto)} libros)')
        ejes[cluster_id].set_xlabel('Cantidad de libros')

    plt.suptitle('Top 5 Generos por Cluster', fontsize=13)
    plt.tight_layout()
    plt.savefig('grafica_generos_cluster.png', dpi=150, bbox_inches='tight')
    plt.show()
    print("  Grafica guardada: grafica_generos_cluster.png\n")



def resumir_clusters(datos_completos, etiquetas_cluster):
    print("Resumen de cada cluster:")
    print("=" * 60)

    df = datos_completos.copy()
    df['cluster'] = etiquetas_cluster

    resumen = df.groupby('cluster').agg(
        cantidad_libros=('rating', 'count'),
        rating_promedio=('rating', 'mean'),
        rating_minimo=('rating', 'min'),
        rating_maximo=('rating', 'max'),
    ).round(2)

    print(resumen)
    print()

    print("Detalle por cluster:")
    for cluster_id in range(df['cluster'].nunique()):
        subconjunto = df[df['cluster'] == cluster_id]
        genero_top = subconjunto['genre_1'].value_counts().index[0]
        cantidad_genero_top = subconjunto['genre_1'].value_counts().iloc[0]
        print(f"\n  Cluster {cluster_id} ({len(subconjunto)} libros):")
        print(f"    Rating promedio : {subconjunto['rating'].mean():.2f}")
        print(f"    Genero principal: {genero_top} ({cantidad_genero_top} libros)")
        print(f"    Top 3 generos   : {', '.join(subconjunto['genre_1'].value_counts().head(3).index.tolist())}")

    return resumen



def guardar_resultados(datos_completos, etiquetas_cluster, archivo_salida='libros_con_clusters.csv'):
    df_final = datos_completos.copy()
    df_final['cluster_asignado'] = etiquetas_cluster
    columnas_salida = ['name', 'writer', 'genre_1', 'genre_2', 'rating', 'cluster_asignado']
    columnas_salida = [c for c in columnas_salida if c in df_final.columns]
    df_final[columnas_salida].to_csv(archivo_salida, index=False)
    print(f"Resultados guardados en: {archivo_salida}")



def main():
    RUTA_DATASET = "Book.json"

    print("=" * 60)
    print("   AGRUPAMIENTO DE LIBROS CON KMEANS")
    print("=" * 60 + "\n")

    datos_originales = cargar_datos(RUTA_DATASET)
    explorar_datos(datos_originales)

    datos_limpios, datos_completos, cod_genre1, cod_genre2 = limpiar_y_preparar(datos_originales)

    datos_normalizados, escalador = normalizar_datos(datos_limpios)

    encontrar_k_optimo(datos_normalizados, k_minimo=2, k_maximo=10)
    mejor_k = evaluar_silhouette(datos_normalizados, k_minimo=2, k_maximo=10)

    modelo_kmeans, etiquetas_cluster = entrenar_kmeans(datos_normalizados, mejor_k)

    visualizar_clusters(datos_limpios, etiquetas_cluster, mejor_k, cod_genre1)
    visualizar_generos_por_cluster(datos_completos, etiquetas_cluster, mejor_k)
    resumir_clusters(datos_completos, etiquetas_cluster)

    guardar_resultados(datos_completos, etiquetas_cluster)

    print("\nProyecto completado!")


if __name__ == "__main__":
    main()

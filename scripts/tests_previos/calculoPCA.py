"""
Descripcion:
    Aplica el Análisis de Componentes Principales (PCA) a las estadísticas
    de bandas (R_Mean, G_Mean, B_Mean) de un archivo CSV para generar:
    1. Una visualización 2D estática (PNG) coloreada por 'code_ue'.
    2. Una visualización 3D interactiva (HTML) coloreada por 'code_ue'.
    3. Un archivo CSV con los pesos (loadings) para interpretar los componentes.
"""

import pandas as pd
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
import matplotlib.pyplot as plt
import plotly.express as px
import os
import glob
import numpy as np

# === 1 CONFIGURACIÓN GLOBAL DE ENTRADA DE DATOS ===

# Ruta del archivo CSV de entrada (ajusta si es necesario)
CSV_INPUT_PATH = 'D:/DANIELGONZ/Proyecto_SCP/resultados/estadisticas_combinadas_por_poligono_0.csv'

# Directorio donde se guardará la imagen de salida
OUTPUT_DIR = 'D:/DANIELGONZ/Proyecto_SCP/resultados'

# Campos de identificación y las variables a analizar
ID_FIELD = 'id_pol'
CODE_FIELD = 'code_ue' 
FEATURES_TO_ANALYZE = ['R_Mean', 'G_Mean', 'B_Mean'] 
N_COMPONENTS = 3 # Calculamos 3 componentes para el análisis 3D


# === 2 FUNCIONES AUXILIARES ===

#2.1

def get_unique_filename(base_name, directory, extension='.png'):
    """
Función de gestión de archivos que garantiza que no se sobrescriban resultados previos.

Propósito:
    Generar un nombre de archivo único en el directorio indicado. 
    Si el archivo generado inicialmente existe (por ejemplo 'imagen.png'),
    se añaden sufijos incrementales (_1, _2, _3...) hasta encontrar un nombre libre.

Args:
    base_name (str): Nombre base del archivo sin extensión.
    directory (str): Carpeta donde se guardará el archivo.
    extension (str): Extensión del archivo (por defecto '.png' o '.html').

Return:
    str: Ruta completa del archivo garantizado como único.
"""
    file_name = f"{base_name}{extension}"
    full_path = os.path.join(directory, file_name)
    counter = 1
    while os.path.exists(full_path):
        file_name = f"{base_name}_{counter}{extension}"
        full_path = os.path.join(directory, file_name)
        counter += 1
    return full_path


#2.2

def load_and_prepare_data():
    """
Función de lectura, limpieza y escalamiento de los datos de entrada.
Propósito:
    - Cargar el archivo CSV de entrada.
    - Eliminar filas con valores nulos (NaN) en las variables RGB Mean.
    - Aplicar el escalamiento estándar (StandardScaler) a las variables
      RGB Mean para asegurar que todas contribuyan por igual al PCA.
Args:
    Ninguno (usa las variables globales CSV_INPUT_PATH y FEATURES_TO_ANALYZE).
Return:
    tupla: coleccion ordenada e inmutable de elementos
        - numpy.ndarray: Datos RGB escalados y listos para PCA (X_scaled).
        - pandas.DataFrame: DataFrame original limpio, usado para metadatos (df_clean).
"""
    print("1. Cargando y preparando datos...")
    try:
        df = pd.read_csv(CSV_INPUT_PATH)
    except FileNotFoundError:
        raise FileNotFoundError(f"Archivo no encontrado en la ruta: {CSV_INPUT_PATH}")
    
    if not all(feature in df.columns for feature in FEATURES_TO_ANALYZE):
        raise ValueError("El CSV de entrada debe contener las columnas: R_Mean, G_Mean, B_Mean.")
        
    df_clean = df.dropna(subset=FEATURES_TO_ANALYZE).copy()
    X = df_clean[FEATURES_TO_ANALYZE].values
    
    # Escalamiento: ¡CRUCIAL en PCA!
    X_scaled = StandardScaler().fit_transform(X)
    
    print(f"  -> {len(df_clean)} muestras preparadas para PCA.")
    
    return X_scaled, df_clean 


#2.3

def apply_pca_and_analyze(X_scaled):
    """
    Función para aplicar el Análisis de Componentes Principales (PCA).
    Propósito:
    - Entrenar el modelo PCA con 3 componentes.
    - Transformar los datos escalados a las nuevas dimensiones (PC1, PC2, PC3).
    - Calcular la varianza explicada por cada componente.
    - Calcular los pesos (loadings) de las variables originales sobre cada componente.
    Args:
    X_scaled (numpy.ndarray): Datos RGB escalados.
    Return:
    tuple:
        - pandas.DataFrame: Resultados de las coordenadas PCA (PC1, PC2, PC3) para cada muestra.
        - list: Varianza explicada en porcentaje por cada componente.
        - pandas.DataFrame: Tabla de pesos (loadings) para interpretación.
    """

    print("2. Aplicando PCA con 3 Componentes...")
    
    pca = PCA(n_components=N_COMPONENTS)
    principal_components = pca.fit_transform(X_scaled)
    
    # 2.3.1 - Resultados de las coordenadas
    column_names = [f'PC{i+1}' for i in range(N_COMPONENTS)]
    df_pca = pd.DataFrame(data = principal_components, columns = column_names)
                          
    # 2.3.2 - Varianza Explicada
    explained_variance = pca.explained_variance_ratio_
    var_list = [v * 100 for v in explained_variance] 

    # 2.3.3 - Pesos (Loadings) para interpretación
    loadings_matrix = pca.components_.T # Transpuesta para tener 3 filas (R, G, B) y 3 columnas (PC1, PC2, PC3)
    loadings_df = pd.DataFrame(
        loadings_matrix,
        columns=[f'PC{i+1}' for i in range(N_COMPONENTS)],
        index=FEATURES_TO_ANALYZE
    )
    
    print(f"   -> Varianza total explicada (PC1+PC2+PC3): {sum(var_list):.2f}%")
    for i, var in enumerate(var_list):
        print(f"   -> Varianza explicada por PC{i+1}: {var:.2f}%")
    
    return df_pca, var_list, loadings_df


#2.4

def export_pca_loadings(loadings_df):
    """
Función para exportar los pesos (loadings) a un archivo CSV.
Propósito:
    - Guardar los pesos calculados por PCA para permitir la interpretación 
      del significado físico de PC1, PC2 y PC3 en términos de R_Mean, G_Mean y B_Mean.
Args:
    loadings_df (pandas.DataFrame): Tabla con los pesos de cada variable original 
                                    sobre los componentes principales.
Return:
    str: Ruta absoluta del archivo CSV creado.
"""
   
    output_path = get_unique_filename('pca_loadings', OUTPUT_DIR, extension='.csv')
    loadings_df.to_csv(output_path, index=True)
    print(f"   ✅ Pesos (Loadings) PCA guardados en: {output_path}")
    return output_path


#2.5

def plot_pca_3d_interactive(df_pca, df_original, var_list):
    """
Función para generar una visualización 3D interactiva de los resultados de PCA.
Propósito:
    - Usar Plotly para crear un gráfico 3D interactivo con PC1, PC2 y PC3 como ejes.
    - **Colorear los puntos por el campo 'code_ue'** para evaluar la agrupación.
    - Exportar el gráfico como un archivo HTML para su visualización en el navegador.
Args:
    df_pca (pandas.DataFrame): DataFrame con las coordenadas PC1, PC2, PC3.
    df_original (pandas.DataFrame): DataFrame original limpio (contiene ID y CODE_FIELD).
    var_list (list): Lista de porcentajes de varianza explicada por cada componente.
Return:
    str: Ruta absoluta del archivo HTML creado.
"""
    print("3.1 Generando visualización 3D interactiva (HTML)...")
    
    # Unir resultados PCA con las variables categóricas (ID, CODE)
    df_pca = df_pca.set_index(df_original.index)
    df_pca[ID_FIELD] = df_original[ID_FIELD]
    df_pca[CODE_FIELD] = df_original[CODE_FIELD].astype(str)
    
    # Añadir valores RGB originales para el hover
    for feature in FEATURES_TO_ANALYZE:
        df_pca[feature] = df_original[feature]
    
    # Crear el gráfico 3D interactivo
    fig = px.scatter_3d(
        df_pca, 
        x='PC1', 
        y='PC2', 
        z='PC3',
        color=CODE_FIELD,        # Colorear por code_ue (categoría)
        opacity=0.8,
        title=f'PCA 3D - Coloración por {CODE_FIELD} ({sum(var_list):.2f}% Varianza)',
        labels={
            'PC1': f'Componente Principal 1 ({var_list[0]:.2f}%)',
            'PC2': f'Componente Principal 2 ({var_list[1]:.2f}%)',
            'PC3': f'Componente Principal 3 ({var_list[2]:.2f}%)',
            CODE_FIELD: f'{CODE_FIELD} (Categoría)'
        },
        hover_data={
            ID_FIELD: True,
            CODE_FIELD: True,
            'R_Mean': ':.0f', # Mostrar solo el entero
            'G_Mean': ':.0f',
            'B_Mean': ':.0f',
            'PC1': ':.2f',
            'PC2': ':.2f',
            'PC3': ':.2f'
        }
    )

    fig.update_layout(margin=dict(l=0, r=0, b=0, t=40))

    # Guardar la imagen interactiva en HTML
    output_path = get_unique_filename('pca_dispersion_3d_interactivo', OUTPUT_DIR, extension='.html')
    fig.write_html(output_path)
    
    print(f"   ✅ Visualización 3D Interactiva guardada en: {output_path}")
    return output_path


#2.6

def plot_pca_2d_static(df_pca, df_original, var_list):
    """
Función para generar una visualización 2D estática de los resultados de PCA.

Propósito:
    - Crear un gráfico de dispersión estático (PNG) usando PC1 y PC2.
    - **Colorear los puntos por el campo 'code_ue'** para una inspección rápida.
    - Exportar el gráfico a un archivo PNG.

Args:
    df_pca (pandas.DataFrame): DataFrame con las coordenadas PC1, PC2, PC3.
    df_original (pandas.DataFrame): DataFrame original limpio (contiene ID y CODE_FIELD).
    var_list (list): Lista de porcentajes de varianza explicada por cada componente.

Return:
    str: Ruta absoluta del archivo PNG creado.
"""

    print("3.2 Generando visualización 2D estática (PNG)...")

    df_pca_2d = df_pca.copy()
    df_pca_2d[CODE_FIELD] = df_original[CODE_FIELD].astype(str)
    
    plt.figure(figsize=(12, 10))
    
    # Se usa 'cat.codes' para convertir las categorías (code_ue) a números enteros 
    # y así poder usar un mapa de color ('cmap')
    scatter = plt.scatter(
        df_pca_2d['PC1'], 
        df_pca_2d['PC2'], 
        c=df_pca_2d[CODE_FIELD].astype('category').cat.codes, 
        cmap='Spectral', 
        s=80, 
        alpha=0.7,
        edgecolors='black', 
        linewidths=0.5
    )
    
    plt.xlabel(f'Componente Principal 1 ({var_list[0]:.2f}%)', fontsize=14)
    plt.ylabel(f'Componente Principal 2 ({var_list[1]:.2f}%)', fontsize=14)
    plt.title(f'PCA 2D - Coloración por {CODE_FIELD}', fontsize=16)

    # Añadir leyenda de code_ue
    legend1 = plt.legend(*scatter.legend_elements(), 
                         title=CODE_FIELD, 
                         loc="best", 
                         bbox_to_anchor=(1.05, 1))
    plt.gca().add_artist(legend1)
    
    plt.grid(True, linestyle='--', alpha=0.6)
    
    # Guardar la imagen PNG
    output_path = get_unique_filename('pca_dispersion_2d_code_ue', OUTPUT_DIR, extension='.png')
    plt.savefig(output_path, bbox_inches='tight') 
    plt.close()

    print(f"   ✅ Visualización 2D Estática guardada en: {output_path}")
    return output_path


# FINAL DE METODOS
#=============================================================================================================


# === 3 PRINCIPAL (MAIN) ===

def main():
    """
Función principal que orquesta el flujo de trabajo del Análisis de Componentes Principales.

Propósito:
    - Crear el directorio de salida si no existe.
    - Llamar a las funciones de carga de datos, aplicación de PCA y generación de visualizaciones.
    - Capturar los resultados de PCA, incluida la tabla de pesos (loadings).
    - Llamar a la función de exportación de pesos para la interpretación.

Args:
    Ninguno (usa las variables globales de configuración).

Return:
    None. Imprime el resultado final y las rutas de los archivos.
"""

    print("=== INICIO DEL PROCESO PCA (ANÁLISIS COLORIMÉTRICO) ===")

    try:
        os.makedirs(OUTPUT_DIR, exist_ok=True)
        
        # 1. Cargar y preparar
        X_scaled, df_original = load_and_prepare_data()

        # 2. Aplicar PCA (Calculando 3 componentes, varianza y loadings)
        df_pca, var_list, loadings_df = apply_pca_and_analyze(X_scaled)
        
        # 2.1 Exportar Loadings para interpretación
        loadings_path = export_pca_loadings(loadings_df)

        # 3. Generar Visualizaciones
        html_path = plot_pca_3d_interactive(df_pca, df_original, var_list)
        png_path = plot_pca_2d_static(df_pca, df_original, var_list)
        
        print("\n=== PROCESO COMPLETADO EXITOSAMENTE ===")
        print(f"Rutas de salida:")
        print(f" - Pesos de Componentes (CSV): {loadings_path}")
        print(f" - Gráfico 3D Interactivo: {html_path}")
        print(f" - Gráfico 2D Estático: {png_path}")

    except Exception as e:
        print(f"\n ERROR CRÍTICO: {e}")
        

# === 4 EJECUCIÓN DEL SCRIPT: AUTOLLAMADA DEL SCRIPT ===
if __name__ == "__main__":
    main()
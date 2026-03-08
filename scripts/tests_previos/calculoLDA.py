"""
Descripcion:
    Aplica el Análisis Discriminante Lineal (LDA) para encontrar las dimensiones 
    que maximizan la separación entre los grupos de 'code_ue' (HIC).

    Genera:
    1. Una matriz de distancias (CSV) entre los centros de los grupos.
    2. Un gráfico de separación 2D (PNG) con la leyenda corregida (LD1 vs LD2).
    3. Un gráfico de separación 2D interactivo (HTML) usando Plotly (LD1 vs LD2).
"""

import pandas as pd
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis as LDA
from sklearn.preprocessing import StandardScaler
import matplotlib.pyplot as plt
import plotly.express as px
import os
import numpy as np
from scipy.spatial.distance import cdist 

# === 1 CONFIGURACIÓN GLOBAL DE ENTRADA DE DATOS ===

# Ruta del archivo CSV de entrada (ajusta si es necesario)
CSV_INPUT_PATH = 'D:/DANIELGONZ/Proyecto_SCP/resultados/estadisticas_combinadas_por_poligono_10.csv'
OUTPUT_DIR = 'D:/DANIELGONZ/Proyecto_SCP/resultados'
ID_FIELD = 'id_pol'
CODE_FIELD = 'code_ue' 
FEATURES_TO_ANALYZE = ['R_Mean', 'G_Mean', 'B_Mean'] 
N_LDA_COMPONENTS = 2 # Máximo de componentes posible para 3 variables.


# === 2 FUNCIONES PRINCIPALES ===

#2.1
"""
Función de gestión de archivos que garantiza que no se sobrescriban resultados previos.
Propósito: Generar un nombre de archivo único.
"""
def get_unique_filename(base_name, directory, extension='.png'):
    file_name = f"{base_name}{extension}"
    full_path = os.path.join(directory, file_name)
    counter = 1
    while os.path.exists(full_path):
        file_name = f"{base_name}_{counter}{extension}"
        full_path = os.path.join(directory, file_name)
        counter += 1
    return full_path

#2.2
"""
Función de lectura, limpieza y escalamiento de los datos de entrada para LDA.
Propósito: Cargar datos, limpiar NaNs, asegurar formato de etiquetas y escalar.
"""
def load_and_prepare_data_for_lda():
    print("1. Cargando y preparando datos para LDA...")
    try:
        df = pd.read_csv(CSV_INPUT_PATH)
    except FileNotFoundError:
        raise FileNotFoundError(f"Archivo no encontrado en la ruta: {CSV_INPUT_PATH}")
    
    df_clean = df.dropna(subset=FEATURES_TO_ANALYZE + [CODE_FIELD]).copy()
    
    # Asegurar que CODE_FIELD es string para el mapeo
    df_clean[CODE_FIELD] = df_clean[CODE_FIELD].astype(str)

    X = df_clean[FEATURES_TO_ANALYZE].values
    y = df_clean[CODE_FIELD].values
    
    X_scaled = StandardScaler().fit_transform(X)
    
    print(f"   -> {len(df_clean)} muestras preparadas para LDA ({len(np.unique(y))} clases).")
    
    return X_scaled, y, df_clean 


#2.3
"""
Función para aplicar el Análisis Discriminante Lineal (LDA).
Propósito: Entrenar el modelo LDA, transformar los datos y calcular las medias de grupo.
Args:
    X_scaled (numpy.ndarray): Datos escalados.
    y (numpy.ndarray): Etiquetas de clase (code_ue).
Return:
    tuple: df_lda (DataFrame de resultados LD1, LD2), df_group_means (Matriz de medias).
"""
def apply_lda_and_analyze(X_scaled, y):
    print("2. Aplicando LDA...")
    
    lda = LDA(n_components=N_LDA_COMPONENTS)
    lda_components = lda.fit_transform(X_scaled, y)
    
    column_names = [f'LD{i+1}' for i in range(N_LDA_COMPONENTS)]
    df_lda = pd.DataFrame(data = lda_components, columns = column_names)
    
    group_means_lda = lda.transform(lda.means_)
    df_group_means = pd.DataFrame(
        group_means_lda, 
        index=lda.classes_,
        columns=column_names
    )
                          
    print(f"   -> Varianza explicada acumulada: {sum(lda.explained_variance_ratio_)*100:.2f}%")
    
    return df_lda, df_group_means


#2.4
"""
Función para calcular la matriz de distancias Euclidianas entre los centros de los grupos.
Propósito: Calcular la distancia entre cada par de 'code_ue' en el espacio LDA y exportar a CSV.
Args:
    df_group_means (pandas.DataFrame): Matriz de centros de grupo en el espacio LDA.
Return:
    str: Ruta absoluta del archivo CSV de distancias.
"""
def calculate_and_export_distances(df_group_means):
    print("3. Calculando la matriz de distancias entre grupos...")
    
    distance_matrix = cdist(df_group_means.values, df_group_means.values, metric='euclidean')
    
    df_distance = pd.DataFrame(
        distance_matrix,
        index=df_group_means.index,
        columns=df_group_means.index
    )
    
    output_path = get_unique_filename('lda_distance_matrix', OUTPUT_DIR, extension='.csv')
    df_distance.to_csv(output_path, index=True)
    
    print(f"   ✅ Matriz de distancias entre grupos guardada en: {output_path}")
    return output_path


#2.5
"""
Función para generar una visualización 2D INTERACTIVA de la separación de grupos.
Propósito:
    - Crear un gráfico de dispersión usando LD1 y LD2 con Plotly.
    - Colorear los puntos por el campo 'code_ue' y permitir el hover (inspección de datos).
Args:
    df_lda (pandas.DataFrame): DataFrame con las coordenadas LD1 y LD2.
    df_original (pandas.DataFrame): DataFrame original limpio (contiene ID y CODE_FIELD).
Return:
    str: Ruta absoluta del archivo HTML creado.
"""
def plot_lda_2d_interactive(df_lda, df_original):
    print("4.1 Generando visualización 2D INTERACTIVA (HTML)...")

    # Combinar los resultados de LDA con los metadatos (ID y CODE)
    df_plot = df_lda.copy()
    df_plot[ID_FIELD] = df_original[ID_FIELD].values
    df_plot[CODE_FIELD] = df_original[CODE_FIELD].values
    
    # Añadir valores RGB originales para el hover
    for feature in FEATURES_TO_ANALYZE:
        df_plot[feature] = df_original[feature].values

    fig = px.scatter(
        df_plot, 
        x='LD1', 
        y='LD2',
        color=CODE_FIELD,        # Colorear por code_ue (categoría)
        opacity=0.8,
        title=f'Separación LDA 2D Interactiva (LD1 vs LD2) - Coloreada por {CODE_FIELD}',
        labels={
            'LD1': 'Componente Discriminante Lineal 1 (LD1)',
            'LD2': 'Componente Discriminante Lineal 2 (LD2)',
            CODE_FIELD: f'{CODE_FIELD} (HIC)'
        },
        hover_data={
            ID_FIELD: True,
            CODE_FIELD: True,
            'R_Mean': ':.0f', 
            'G_Mean': ':.0f',
            'B_Mean': ':.0f',
            'LD1': ':.2f',
            'LD2': ':.2f'
        }
    )

    fig.update_layout(margin=dict(l=0, r=0, b=0, t=40))

    output_path = get_unique_filename('lda_dispersion_2d_interactivo', OUTPUT_DIR, extension='.html')
    fig.write_html(output_path)
    
    print(f"   ✅ Visualización 2D LDA Interactiva guardada en: {output_path}")
    return output_path


#2.6
"""
Función para generar una visualización 2D ESTÁTICA de la separación de grupos.
Propósito:
    - Crear un gráfico de dispersión usando LD1 y LD2 con Matplotlib.
    - **Corregir la leyenda** para mostrar los code_ue reales (PNG estático).
Args:
    df_lda (pandas.DataFrame): DataFrame con las coordenadas LD1 y LD2.
    y (numpy.ndarray): Etiquetas de clase (code_ue).
Return:
    str: Ruta absoluta del archivo PNG creado.
"""
def plot_lda_separation(df_lda, y):
    print("4.2 Generando visualización de separación 2D ESTÁTICA (PNG)...")

    df_lda[CODE_FIELD] = y
    
    # Crear el mapeo numérico interno
    categories = df_lda[CODE_FIELD].astype('category')
    numeric_codes = categories.cat.codes
    unique_codes = categories.cat.categories.tolist() # Obtener los code_ue reales
    
    plt.figure(figsize=(12, 10))
    
    scatter = plt.scatter(
        df_lda['LD1'], 
        df_lda['LD2'], 
        c=numeric_codes, 
        cmap='nipy_spectral', 
        s=80, 
        alpha=0.7,
        edgecolors='black', 
        linewidths=0.5
    )
    
    plt.xlabel('Componente Discriminante Lineal 1 (LD1)', fontsize=14)
    plt.ylabel('Componente Discriminante Lineal 2 (LD2)', fontsize=14)
    plt.title(f'Análisis Discriminante Lineal (LDA) - Separación de {CODE_FIELD}', fontsize=16)

    # CÓDIGO CLAVE PARA CORREGIR LA LEYENDA
    if len(unique_codes) < 40:
        legend_handles, _ = scatter.legend_elements()
        plt.legend(legend_handles, unique_codes,
                           title=CODE_FIELD, 
                           loc="best", 
                           bbox_to_anchor=(1.05, 1))

    plt.grid(True, linestyle='--', alpha=0.6)
    
    output_path = get_unique_filename('lda_group_separation', OUTPUT_DIR, extension='.png')
    plt.savefig(output_path, bbox_inches='tight') 
    plt.close()

    print(f"   ✅ Gráfico de separación LDA 2D estático guardado en: {output_path}")
    return output_path


# FINAL DE METODOS
#=============================================================================================================


# === 5 PRINCIPAL (MAIN) ===
def main():
    print("=== INICIO DEL ESTUDIO DE DISTANCIA DE POBLACIONES (LDA) ===")

    try:
        os.makedirs(OUTPUT_DIR, exist_ok=True)
        
        # 1. Cargar y preparar
        X_scaled, y, df_original = load_and_prepare_data_for_lda()

        # 2. Aplicar LDA y obtener los centros de grupo
        df_lda, df_group_means = apply_lda_and_analyze(X_scaled, y)
        
        # 3. Calcular y exportar las distancias entre centros
        distance_path = calculate_and_export_distances(df_group_means)

        # 4. Generar Visualizaciones (ambas usan LD1 y LD2)
        html_path = plot_lda_2d_interactive(df_lda, df_original) # HTML interactivo
        png_path = plot_lda_separation(df_lda, y) # PNG estático
        
        print("\n=== PROCESO COMPLETADO EXITOSAMENTE ===")
        print(f"Rutas de salida:")
        print(f" - Matriz de Distancias (CSV): {distance_path}")
        print(f" - Gráfico 2D Interactivo (LDA): {html_path}")
        print(f" - Gráfico 2D Estático (LDA): {png_path}")

    except Exception as e:
        print(f"\n ERROR CRÍTICO: {e}")
        

# === 6 EJECUCIÓN DEL SCRIPT ===
if __name__ == "__main__":
    main()
"""
================================================================================
ESTUDIO AVANZADO DE CARACTERIZACIÓN POR ÍNDICES ESPECTRALES (PCA y LDA)
================================================================================
Propósito:
    1. Calcular tres índices espectrales clave (Exceso de Verde, Saturación y Brillo).
    2. Aplicar PCA (3 componentes) a estos índices para descorrelacionarlos.
    3. Mostrar la contribución de cada índice a los Componentes Principales (Loadings).
    4. Aplicar LDA a las 3 Componentes Principales (CPs) para maximizar la separación.
    5. Generar visualizaciones 3D (PCA) y 2D (LDA).

Requisitos:
    pip install pandas scikit-learn matplotlib plotly numpy
"""

import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis as LDA
import matplotlib.pyplot as plt
import plotly.express as px
import os
import numpy as np

# === 1 CONFIGURACIÓN GLOBAL DE ENTRADA DE DATOS ===

# 🚨 AJUSTA LA RUTA DE TU ARCHIVO CSV
CSV_INPUT_PATH = 'D:/DANIELGONZ/Proyecto_SCP/resultados/estadisticas_combinadas_por_poligono_0.csv'
OUTPUT_DIR = 'D:/DANIELGONZ/Proyecto_SCP/resultados'
ID_FIELD = 'id_pol'
CODE_FIELD = 'code_ue' 

FEATURES_INPUT = ['R_Mean', 'G_Mean', 'B_Mean'] 
INDICES_TO_ANALYZE = ['ExG', 'Saturation', 'Brightness']

N_PCA_COMPONENTS = 3 
N_LDA_COMPONENTS = 2


# === 2 FUNCIONES AUXILIARES DE CÁLCULO Y ANÁLISIS ===

#2.1 Función para generar un nombre de archivo único

def get_unique_filename(base_name, directory, extension='.png'):
    """
    Función para generar un nombre de archivo único.
    Propósito:
        - Evitar sobrescribir resultados anteriores al guardar archivos.
        - Añade un sufijo numérico (ej: '_1', '_2') si el archivo ya existe.
    Args:
        base_name (str): Nombre base del archivo (ej: 'lda_report').
        directory (str): Ruta donde se guardará el archivo.
        extension (str): Extensión del archivo (ej: '.png', '.csv').
    Return:
        str: Ruta absoluta única del archivo lista para ser utilizada.
    """
    
    file_name = f"{base_name}{extension}"
    full_path = os.path.join(directory, file_name)
    counter = 1
    while os.path.exists(full_path):
        file_name = f"{base_name}_{counter}{extension}"
        full_path = os.path.join(directory, file_name)
        counter += 1
    return full_path

#2.2 Función para calcular los tres índices espectrales

def calculate_indices(df):
    """
    Función para calcular los tres índices espectrales clave.
    Propósito:
        - Generar características más discriminatorias (índices) a partir de las bandas R, G, B.
        - Calcula el Exceso de Verde (ExG), Saturación y Brillo (Brightness).
    Args:
        df (pandas.DataFrame): DataFrame de entrada que contiene las columnas 'R_Mean', 'G_Mean', 'B_Mean'.
    Return:
        pandas.DataFrame: El DataFrame de entrada con las tres nuevas columnas de índices añadidas.
    """
    df_calc = df.copy()
    R = df_calc['R_Mean']
    G = df_calc['G_Mean']
    B = df_calc['B_Mean']
    
    # 1. Índice de Exceso de Verde (ExG)
    df_calc['ExG'] = 2 * G - R - B
    # 2. Índice de Saturación (simplificada para RGB)
    sum_rgb = R + G + B
    df_calc['Saturation'] = np.where(sum_rgb != 0, 1 - (3 * np.minimum.reduce([R, G, B]) / sum_rgb), 0)
    # 3. Índice de Brillo
    df_calc['Brightness'] = (R + G + B) / 3
    
    return df_calc

#2.3 Función de lectura, limpieza, cálculo de índices y escalamiento

def load_and_prepare_data():
    """
    Función para cargar, limpiar, calcular índices y escalar los datos.
    Propósito:
        - Orquestar la preparación de los datos para los algoritmos PCA y LDA.
        - Asegurar que todas las clases tengan al menos 2 muestras para la estabilidad del análisis.
    Pasos:
        - Limpieza de NaN y cálculo de los 3 índices.
        - Filtrado de clases con menos de 2 muestras.
        - Escalamiento (StandardScaler) de los 3 índices resultantes.
    Return:
        tuple: X_scaled (índices escalados), y (etiquetas de clase), df_filtered (DataFrame limpio).
    """
    print("1. Cargando y preparando datos para PCA/LDA (Índices)...")
    try:
        df = pd.read_csv(CSV_INPUT_PATH)
    except FileNotFoundError:
        raise FileNotFoundError(f"Archivo no encontrado en la ruta: {CSV_INPUT_PATH}")
    
    df_clean = df.dropna(subset=FEATURES_INPUT + [CODE_FIELD]).copy()
    df_clean[CODE_FIELD] = df_clean[CODE_FIELD].astype(str)

    # Cálculo de Índices
    df_indices = calculate_indices(df_clean)
    
    # Filtrado de clases con menos de 2 muestras
    counts = df_indices[CODE_FIELD].value_counts()
    codes_to_keep = counts[counts >= 2].index
    df_filtered = df_indices[df_indices[CODE_FIELD].isin(codes_to_keep)].reset_index(drop=True)
    
    # Separar X (índices) e y (etiquetas)
    X = df_filtered[INDICES_TO_ANALYZE].values
    y = df_filtered[CODE_FIELD].values
    
    # Escalamiento: Crucial para PCA y LDA
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    print(f"  -> {len(X_scaled)} muestras válidas con {len(np.unique(y))} clases.")
    
    return X_scaled, y, df_filtered

#2.4 Función para aplicar PCA (3D)

def apply_pca_3d(X_scaled):
    """
    Función para aplicar el Análisis de Componentes Principales (PCA).
    Propósito:
        - Descorrelacionar los 3 índices escalados y transformarlos en 3 Componentes Principales (CP1, CP2, CP3).
        - Las CPs se utilizarán como entrada para el LDA, mejorando el poder discriminante.
    Args:
        X_scaled (numpy.ndarray): Los 3 índices espectrales escalados.
    Return:
        tuple: pca (modelo entrenado), X_pca (coordenadas CP transformadas), y df_pca (DataFrame de CPs).
    """
    print("2. Aplicando PCA (3 Componentes) a los Índices...")
    
    pca = PCA(n_components=N_PCA_COMPONENTS)
    X_pca = pca.fit_transform(X_scaled)
    
    column_names = [f'CP{i+1}' for i in range(N_PCA_COMPONENTS)]
    df_pca = pd.DataFrame(data = X_pca, columns = column_names)
    
    variance = pca.explained_variance_ratio_
    print(f"   -> Varianza explicada acumulada: {sum(variance)*100:.2f}%")
    
    return pca, X_pca, df_pca

#2.5 Función para aplicar LDA sobre el resultado del PCA
    

def apply_lda_on_pca(X_pca, y):
    """
    Función para aplicar el Análisis Discriminante Lineal (LDA) sobre los CPs.
    Propósito:
        - Encontrar las 2 Dimensiones Lineales (LD1, LD2) que maximizan la separación entre las clases de HIC (code_ue).
        - Utiliza los 3 CPs como variables de entrada.
    Args:
        X_pca (numpy.ndarray): Las 3 Componentes Principales (salida del PCA).
        y (numpy.ndarray): Las etiquetas de clase (code_ue).
    Return:
        tuple: lda (modelo entrenado), y df_lda (DataFrame con las coordenadas LD1 y LD2).
    """
    print("3. Aplicando LDA (2 Componentes) sobre los 3 CPs...")
    
    lda = LDA(n_components=N_LDA_COMPONENTS)
    lda.fit(X_pca, y)
    X_lda = lda.transform(X_pca)
    
    column_names = [f'LD{i+1}' for i in range(N_LDA_COMPONENTS)]
    df_lda = pd.DataFrame(data = X_lda, columns = column_names)
    
    variance = lda.explained_variance_ratio_
    print(f"   -> Varianza explicada acumulada por LD1 y LD2: {sum(variance)*100:.2f}%")
    
    return lda, df_lda

# === 3 FUNCIONES DE VISUALIZACIÓN ===

#2.6 Función para generar una visualización 3D INTERACTIVA de PCA
def plot_pca_3d_interactive(df_pca, df_original):
    """
    Función para generar una visualización 3D INTERACTIVA de PCA.
    Propósito:
        - Crear un gráfico de dispersión 3D (CP1, CP2, CP3) con Plotly.
        - Permite la interacción (rotación, zoom) y muestra los valores de los índices originales y las etiquetas de clase en el 'hover'.
    Args:
        df_pca (pandas.DataFrame): Coordenadas CP1, CP2, CP3.
        df_original (pandas.DataFrame): DataFrame original con ID, índices y etiquetas.
    Return:
        str: Ruta absoluta del archivo HTML interactivo guardado.
    """
    print("4.1 Generando visualización 3D INTERACTIVA (PCA)...")

    # CREAR df_plot A PARTIR DE df_pca
    df_plot = df_pca.copy()
    
    # 🚨 SOLUCIÓN: AÑADIR LAS COLUMNAS DE ÍNDICES DESDE df_original A df_plot
    df_plot[CODE_FIELD] = df_original[CODE_FIELD]
    for indice in INDICES_TO_ANALYZE:
        df_plot[indice] = df_original[indice]

    # Ahora 'df_plot' contiene CP1, CP2, CP3, code_ue, ExG, Saturation, Brightness.
    fig = px.scatter_3d(
        df_plot, 
        x='CP1', 
        y='CP2', 
        z='CP3',
        color=CODE_FIELD,
        title='PCA 3D de Índices Espectrales (CP1, CP2, CP3)',
        hover_data=[CODE_FIELD] + INDICES_TO_ANALYZE
    )
    
    output_path = get_unique_filename('pca_indices_3d_interactivo', OUTPUT_DIR, extension='.html')
    fig.write_html(output_path)
    
    print(f"  Visualización 3D PCA Interactiva guardada en: {output_path}")
    return output_path

#2.7 Función para generar una visualización 2D ESTÁTICA de LDA (sobre CPs)
def plot_lda_separation_2d(df_lda, y, lda):
    """
    Función para generar una visualización 2D ESTÁTICA de LDA.
    Propósito:
        - Crear un gráfico de dispersión 2D (LD1 vs LD2) para representar la máxima separación de clases lograda por el LDA.
        - Muestra la varianza explicada por cada Dimensión Lineal y las leyendas de clase.
    Args:
        df_lda (pandas.DataFrame): Coordenadas LD1 y LD2.
        y (numpy.ndarray): Etiquetas de clase (code_ue).
        lda (modelo LDA): Modelo entrenado (para obtener la varianza explicada).
    Return:
        str: Ruta absoluta del archivo PNG estático guardado.
    """
    print("4.2 Generando visualización 2D ESTÁTICA (LDA sobre PCA)...")

    df_plot = df_lda[['LD1', 'LD2']].copy()
    df_plot[CODE_FIELD] = y
    
    categories = df_plot[CODE_FIELD].astype('category')
    numeric_codes = categories.cat.codes
    unique_codes = categories.cat.categories.tolist()
    
    variance = lda.explained_variance_ratio_

    plt.figure(figsize=(12, 10))
    
    scatter = plt.scatter(
        df_plot['LD1'], 
        df_plot['LD2'], 
        c=numeric_codes, 
        cmap='nipy_spectral', 
        s=80, 
        alpha=0.7,
        edgecolors='black', 
        linewidths=0.5
    )
    
    plt.xlabel(f'Dimensión Lineal 1 (LD1) - {variance[0]*100:.2f}%', fontsize=14)
    plt.ylabel(f'Dimensión Lineal 2 (LD2) - {variance[1]*100:.2f}%', fontsize=14)
    plt.title(f'Análisis Discriminante Lineal (LDA) sobre PCA - Separación de {CODE_FIELD}', fontsize=16)

    if len(unique_codes) < 40:
        legend_handles, _ = scatter.legend_elements()
        plt.legend(legend_handles, unique_codes,
                           title=CODE_FIELD, 
                           loc="best", 
                           bbox_to_anchor=(1.05, 1))

    plt.grid(True, linestyle='--', alpha=0.6)
    
    output_path = get_unique_filename('lda_on_pca_group_separation', OUTPUT_DIR, extension='.png')
    plt.savefig(output_path, bbox_inches='tight') 
    plt.close()

    print(f"   Gráfico de separación LDA 2D estático guardado en: {output_path}")
    return output_path

#2.8 NUEVO MÉTODO: Generar Informe Completo de Interpretación (Indices -> PCA -> LDA)
def generate_comprehensive_report(pca, lda, df_with_indices, report_base_name):
    """
    Genera un informe de texto explicando la cadena de transformaciones:
    Índices -> PCA -> LDA.
    """
    print("5. Generando Informe de Interpretación Completo...")
    
    output_path = get_unique_filename(report_base_name, OUTPUT_DIR, extension='.txt')
    
    # 1. Preparar Loadings de PCA (Indices -> CPs)
    pca_loadings = pd.DataFrame(
        pca.components_.T, 
        columns=[f'CP{i+1}' for i in range(pca.n_components_)], 
        index=INDICES_TO_ANALYZE
    )
    
    # 2. Preparar Loadings de LDA (CPs -> LDs)
    # Usamos shape dinámica para evitar errores si LDA calcula menos dimensiones
    n_features_lda, n_components_lda = lda.scalings_.shape
    lda_loadings = pd.DataFrame(
        lda.scalings_,
        columns=[f'LD{i+1}' for i in range(n_components_lda)],
        index=[f'CP{i+1}' for i in range(pca.n_components_)]
    )
    
    # 3. Calcular Medias de los Índices por Clase (Code_UE)
    # Esto nos dice "cómo es" físicamente cada habitat (muy verde, muy brillante, etc.)
    group_means = df_with_indices.groupby(CODE_FIELD)[INDICES_TO_ANALYZE].mean()

    with open(output_path, 'w') as f:
        f.write("=== REPORTE DE CARACTERIZACIÓN POR ÍNDICES + PCA + LDA ===\n\n")
        
        f.write("1. ANÁLISIS DE COMPONENTES PRINCIPALES (PCA)\n")
        f.write("Propósito: Ver cómo se agrupan los índices espectrales (ExG, Sat, Bright).\n")
        f.write("-" * 60 + "\n")
        f.write(f"Varianza Explicada por CP:\n")
        for i, var in enumerate(pca.explained_variance_ratio_):
            f.write(f"  CP{i+1}: {var*100:.2f}%\n")
        f.write("\nLOADINGS PCA (¿Qué significa cada CP?):\n")
        f.write(pca_loadings.to_string(float_format="{:.4f}".format))
        f.write("\n\n")
        
        f.write("2. ANÁLISIS DISCRIMINANTE LINEAL (LDA sobre PCA)\n")
        f.write("Propósito: Ver qué Componentes (CPs) separan mejor las clases.\n")
        f.write("-" * 60 + "\n")
        f.write(f"Varianza Explicada por LD:\n")
        for i, var in enumerate(lda.explained_variance_ratio_):
            f.write(f"  LD{i+1}: {var*100:.2f}%\n")
        f.write("\nLOADINGS LDA (Pesos de los CPs en la separación):\n")
        f.write(lda_loadings.to_string(float_format="{:.4f}".format))
        f.write("\n\n")
        
        f.write("3. CARACTERIZACIÓN FÍSICA DE LOS HÁBITATS (MEDIAS)\n")
        f.write("Valores promedio de los índices calculados para cada clase.\n")
        f.write("ExG alto = Muy Verde | Brightness alto = Muy Claro | Sat alto = Color Puro\n")
        f.write("-" * 60 + "\n")
        f.write(group_means.to_string(float_format="{:.4f}".format))
        f.write("\n" + "="*80 + "\n")

    print(f"   Reporte guardado en: {output_path}")
    return output_path


# === 4 PRINCIPAL (MAIN) ===
def main():
    """
    Función principal que orquesta el flujo de análisis.
    """
    print("=== INICIO DEL ANÁLISIS COMBINADO (ÍNDICES -> PCA -> LDA) ===")

    try:
        os.makedirs(OUTPUT_DIR, exist_ok=True)
        
        # 1. Cargar, calcular índices y escalar
        # df_original contiene las columnas de índices sin escalar, útil para el reporte
        X_scaled, y, df_original = load_and_prepare_data()

        # 2. Aplicar PCA (3D)
        pca, X_pca, df_pca = apply_pca_3d(X_scaled)

        # 3. Aplicar LDA sobre el resultado del PCA (2D)
        lda, df_lda = apply_lda_on_pca(X_pca, y)
        
        # 4. Generar REPORTE DE TEXTO (Nuevo paso)
        report_path = generate_comprehensive_report(pca, lda, df_original, 'reporte_indices_pca_lda')

        # 5. Generar Visualizaciones
        html_3d_path = plot_pca_3d_interactive(df_pca, df_original) 
        png_2d_path = plot_lda_separation_2d(df_lda, y, lda)
        
        print("\n=== PROCESO COMPLETADO EXITOSAMENTE ===")
        print(f"Rutas de salida:")
        print(f" - Reporte de Interpretación (TXT): {report_path}")
        print(f" - Visualización PCA 3D (Índices) Interactiva: {html_3d_path}")
        print(f" - Gráfico LDA 2D (sobre PCA) Estático: {png_2d_path}")

    except Exception as e:
        print(f"\n  ERROR CRÍTICO NO CONTROLADO: {e}")

# === 5 EJECUCIÓN DEL SCRIPT ===
if __name__ == "__main__":
    main()
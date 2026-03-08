"""
================================================================================
BATÉRIA DE PRUEBAS PCA/LDA (9 CARACTERÍSTICAS: ESTADÍSTICAS + ÍNDICES)
================================================================================
Propósito:
    1. Utilizar un conjunto robusto de 9 características (Medias, Desviaciones e Índices) para caracterizar los HIC.
    2. Aplicar PCA (3 componentes) a las 9 características para descorrelacionarlas y reducir la dimensionalidad para visualización 3D.
    3. Mostrar la contribución de las 9 variables al PCA (Loadings).
    4. Aplicar LDA a las 3 Componentes Principales (CPs) para maximizar la separación de clases en 2D.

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

# VARIABLES ESTADÍSTICAS ORIGINALES
STATS_FEATURES = ['R_Mean', 'G_Mean', 'B_Mean', 'R_Std', 'G_Std', 'B_Std'] 
# ÍNDICES CALCULADOS
INDICES_TO_CALCULATE = ['ExG', 'Saturation', 'Brightness']

# Todas las 9 variables de entrada para PCA/LDA
ALL_FEATURES = STATS_FEATURES + INDICES_TO_CALCULATE 

# Componentes de salida
N_PCA_COMPONENTS = 3 # Reducir las 9 variables a 3 CPs para 3D
N_LDA_COMPONENTS = 2 # Máximo de 2 LDs para la visualización 2D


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
        - Generar características de ingeniería (ExG, Saturación, Brillo) a partir de las medias RGB.
        - Estas características son más discriminatorias que las bandas brutas para ciertos fenómenos (ej: ExG para vegetación).
    Args:
        df (pandas.DataFrame): DataFrame de entrada que contiene las columnas 'R_Mean', 'G_Mean', 'B_Mean'.
    Return:
        pandas.DataFrame: El DataFrame de entrada con las tres nuevas columnas de índices añadidas.
    """
    df_calc = df.copy()
    R = df_calc['R_Mean']
    G = df_calc['G_Mean']
    B = df_calc['B_Mean']
    
    # Índice de Exceso de Verde (ExG)
    df_calc['ExG'] = 2 * G - R - B
    # Índice de Saturación
    sum_rgb = R + G + B
    df_calc['Saturation'] = np.where(sum_rgb != 0, 1 - (3 * np.minimum.reduce([R, G, B]) / sum_rgb), 0)
    # Índice de Brillo
    df_calc['Brightness'] = (R + G + B) / 3
    
    return df_calc

#2.3 Función de lectura, limpieza, cálculo de índices y escalamiento
def load_and_prepare_data():
    """
    Función de orquestación para carga, limpieza, cálculo de índices y escalamiento.
    Propósito:
        - Cargar, combinar las 6 estadísticas originales con los 3 índices calculados, y preparar las 9 características para el análisis.
        - Asegurar que el modelo de LDA sea estable, filtrando clases con menos de 2 muestras.
        - **Escalar** los datos (StandardScaler) para garantizar que PCA y LDA traten a todas las 9 variables con la misma importancia, independientemente de su rango de valores.
    Return:
        tuple: X_scaled (las 9 características escaladas), y (etiquetas de clase), df_filtered (DataFrame limpio).
    """
    print("1. Cargando y preparando las 9 características (6 Stats + 3 Índices)...")
    try:
        df = pd.read_csv(CSV_INPUT_PATH)
    except FileNotFoundError:
        raise FileNotFoundError(f"Archivo no encontrado en la ruta: {CSV_INPUT_PATH}")
    
    # Aseguramos que las medias R, G, B existan para el cálculo de índices
    df_clean = df.dropna(subset=STATS_FEATURES + [CODE_FIELD]).copy()
    df_clean[CODE_FIELD] = df_clean[CODE_FIELD].astype(str)

    # 1. Cálculo de Índices y combinación con las 6 variables estadísticas
    df_combined = calculate_indices(df_clean)
    
    # 2. Filtrado de clases con menos de 2 muestras (para estabilidad)
    counts = df_combined[CODE_FIELD].value_counts()
    codes_to_keep = counts[counts >= 2].index
    df_filtered = df_combined[df_combined[CODE_FIELD].isin(codes_to_keep)].reset_index(drop=True)
    
    # 3. Separar X (las 9 características) e y (etiquetas)
    X = df_filtered[ALL_FEATURES].values
    y = df_filtered[CODE_FIELD].values
    
    # 4. Escalamiento: Crucial para PCA y LDA
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    print(f"   -> {len(X_scaled)} muestras válidas con {len(np.unique(y))} clases. (Entrada: 9 variables)")
    
    return X_scaled, y, df_filtered

#2.4 Función para aplicar PCA (3D) a las 9 variables
def apply_pca_3d(X_scaled):
    """
    Aplica PCA para reducir las 9 variables escaladas a 3 Componentes Principales (CPs).
    """
    print("2. Aplicando PCA (3 Componentes) a las 9 características...")
    
    pca = PCA(n_components=N_PCA_COMPONENTS)
    X_pca = pca.fit_transform(X_scaled)
    
    column_names = [f'CP{i+1}' for i in range(N_PCA_COMPONENTS)]
    df_pca = pd.DataFrame(data = X_pca, columns = column_names)
    
    variance = pca.explained_variance_ratio_
    print(f"   -> Varianza explicada acumulada por los 3 CPs: {sum(variance)*100:.2f}%")
    
    return pca, X_pca, df_pca

#2.5 Función para aplicar LDA sobre el resultado del PCA
def apply_lda_on_pca(X_pca, y):
    """
    Función para aplicar el Análisis de Componentes Principales (PCA).
    Propósito:
        - Realizar una **reducción de dimensionalidad no supervisada** (de 9 a 3 componentes).
        - Transformar las 9 variables de entrada (correlacionadas) en 3 Componentes Principales (CP1, CP2, CP3) **ortogonales** (descorrelacionadas) que capturan la máxima varianza.
        - Las 3 CPs se utilizan para la visualización 3D y como entrada al LDA.
    Args:
        X_scaled (numpy.ndarray): Las 9 características escaladas.
    Return:
        tuple: pca (modelo entrenado), X_pca (coordenadas CP transformadas), y df_pca (DataFrame de CPs).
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
        - Permite la interacción (rotación, zoom) y muestra los valores de las 9 características originales y las etiquetas de clase en el 'hover'.
    Args:
        df_pca (pandas.DataFrame): Coordenadas CP1, CP2, CP3.
        df_original (pandas.DataFrame): DataFrame original con ID, todas las 9 características y etiquetas.
    Return:
        str: Ruta absoluta del archivo HTML interactivo guardado.
    """
    print("4.1 Generando visualización 3D INTERACTIVA (PCA)...")

    # CREAR df_plot A PARTIR DE df_pca
    df_plot = df_pca.copy()
    
    # 🚨 SOLUCIÓN: AÑADIR LAS COLUMNAS DE LAS 9 CARACTERÍSTICAS DESDE df_original A df_plot
    df_plot[CODE_FIELD] = df_original[CODE_FIELD]
    # Usamos la lista global ALL_FEATURES que contiene las 9 variables
    for feature in ALL_FEATURES:
        df_plot[feature] = df_original[feature]

    # Ahora 'df_plot' contiene CP1, CP2, CP3, code_ue, y las 9 características para el hover.
    fig = px.scatter_3d(
        df_plot, 
        x='CP1', 
        y='CP2', 
        z='CP3',
        color=CODE_FIELD,
        title='PCA 3D de 9 Características (CP1, CP2, CP3)',
        hover_data=[CODE_FIELD] + ALL_FEATURES # Usamos ALL_FEATURES aquí
    )
    
    output_path = get_unique_filename('bateria_pca_3d_interactivo', OUTPUT_DIR, extension='.html')
    fig.write_html(output_path)
    
    print(f"  Visualización 3D PCA Interactiva guardada en: {output_path}")
    return output_path

#2.7 Función para generar una visualización 2D ESTÁTICA de LDA (sobre CPs)
def plot_lda_separation_2d(df_lda, y, lda):
    """
    Función para generar una visualización 2D ESTÁTICA de LDA.
    Propósito:
        - Crear un gráfico de dispersión 2D (LD1 vs LD2) para visualizar la **máxima separación de clases** lograda por el LDA.
        - Este gráfico es la mejor representación del potencial de clasificación de las 9 características.
        - Muestra la varianza explicada por cada Dimensión Lineal.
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
    
    output_path = get_unique_filename('bateria_lda_on_pca_separation', OUTPUT_DIR, extension='.png')
    plt.savefig(output_path, bbox_inches='tight') 
    plt.close()

    print(f"   ✅ Gráfico de separación LDA 2D estático guardado en: {output_path}")
    return output_path

#2.8 NUEVO MÉTODO: Generar Informe Completo (9 Variables -> PCA -> LDA)
def generate_comprehensive_report(pca, lda, df_with_all_features, report_base_name):
    """
    Genera un informe de texto explicando la jerarquía:
    9 Variables (Stats+Indices) -> PCA -> LDA.
    """
    print("5. Generando Informe de Interpretación Completo...")
    
    output_path = get_unique_filename(report_base_name, OUTPUT_DIR, extension='.txt')
    
    # 1. Loadings de PCA (9 Variables -> CPs)
    # Esto nos dirá si el PCA prefiere los Índices o las Bandas Crudas
    pca_loadings = pd.DataFrame(
        pca.components_.T, 
        columns=[f'CP{i+1}' for i in range(pca.n_components_)], 
        index=ALL_FEATURES
    )
    
    # 2. Loadings de LDA (CPs -> LDs)
    n_features_lda, n_components_lda = lda.scalings_.shape
    lda_loadings = pd.DataFrame(
        lda.scalings_,
        columns=[f'LD{i+1}' for i in range(n_components_lda)],
        index=[f'CP{i+1}' for i in range(pca.n_components_)]
    )
    
    # 3. Medias de las 9 Variables por Clase
    # Para entender la "firma espectral completa" de cada HIC
    group_means = df_with_all_features.groupby(CODE_FIELD)[ALL_FEATURES].mean()

    with open(output_path, 'w') as f:
        f.write("=== REPORTE BATÉRIA DE PRUEBAS (9 CARACTERÍSTICAS) ===\n\n")
        
        f.write("1. ANÁLISIS DE COMPONENTES PRINCIPALES (PCA)\n")
        f.write("Propósito: Reducir 9 variables (Color+Textura+Índices) a 3 ejes.\n")
        f.write("-" * 60 + "\n")
        f.write(f"Varianza Explicada por CP:\n")
        for i, var in enumerate(pca.explained_variance_ratio_):
            f.write(f"  CP{i+1}: {var*100:.2f}%\n")
        f.write("\nLOADINGS PCA (Pesos de las 9 variables en cada CP):\n")
        f.write(pca_loadings.to_string(float_format="{:.4f}".format))
        f.write("\n\n")
        
        f.write("2. ANÁLISIS DISCRIMINANTE LINEAL (LDA sobre PCA)\n")
        f.write("-" * 60 + "\n")
        f.write(f"Varianza Explicada por LD:\n")
        for i, var in enumerate(lda.explained_variance_ratio_):
            f.write(f"  LD{i+1}: {var*100:.2f}%\n")
        f.write("\nLOADINGS LDA (Pesos de los CPs en la separación):\n")
        f.write(lda_loadings.to_string(float_format="{:.4f}".format))
        f.write("\n\n")
        
        f.write("3. FIRMA ESPECTRAL PROMEDIO POR HÁBITAT\n")
        f.write("Medias de las 9 variables para cada clase.\n")
        f.write("-" * 60 + "\n")
        f.write(group_means.to_string(float_format="{:.4f}".format))
        f.write("\n" + "="*80 + "\n")

    print(f"   ✅ Reporte guardado en: {output_path}")
    return output_path



# === 4 PRINCIPAL (MAIN) ===
def main():
    """
    Función principal que ejecuta la batería de pruebas: 9 características -> PCA 3D -> LDA 2D.
    """
    print("=== INICIO DE LA BATÉRIA DE PRUEBAS (9 CARACTERÍSTICAS) ===")

    try:
        os.makedirs(OUTPUT_DIR, exist_ok=True)
        
        # 1. Cargar, calcular índices y escalar las 9 variables
        # df_original aquí ya contiene las 9 columnas gracias a load_and_prepare_data
        X_scaled, y, df_original = load_and_prepare_data()

        # 2. Aplicar PCA (3D)
        pca, X_pca, df_pca = apply_pca_3d(X_scaled)

        # 3. Aplicar LDA sobre el resultado del PCA (2D)
        lda, df_lda = apply_lda_on_pca(X_pca, y)
        
        # 4. Generar REPORTE (Nuevo paso)
        report_path = generate_comprehensive_report(pca, lda, df_original, 'bateria_reporte_completo_9vars')

        # 5. Generar Visualizaciones
        html_3d_path = plot_pca_3d_interactive(df_pca, df_original) 
        png_2d_path = plot_lda_separation_2d(df_lda, y, lda)
        
        print("\n=== PROCESO COMPLETADO EXITOSAMENTE ===")
        print(f"Rutas de salida:")
        print(f" - Reporte Completo (TXT): {report_path}")
        print(f" - Visualización PCA 3D Interactiva: {html_3d_path}")
        print(f" - Gráfico LDA 2D Estático: {png_2d_path}")

    except Exception as e:
        print(f"\n ❌ ERROR CRÍTICO NO CONTROLADO: {e}")

# === 5 EJECUCIÓN DEL SCRIPT ===
if __name__ == "__main__":
    main()
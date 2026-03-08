"""================================================================================
ESTUDIO AVANZADO DE CARACTERIZACIÓN Y DISTANCIA DE HIC (LDA y Mahalanobis)
================================================================================
Propósito:
    1. Utilizar 6 variables (R/G/B Mean y Std) para caracterizar los 20 HIC (code_ue).
    2. Aplicar Análisis Discriminante Lineal (LDA) para encontrar las 5 dimensiones 
       que maximizan la separación entre los grupos.
    3. Calcular la Matriz de Distancias de Mahalanobis entre los centros de los HIC.
    4. Validar el modelo con una Matriz de Confusión (Train/Test Split 70/30).
    5. Generar visualizaciones 2D (LD1 vs LD2) estática e interactiva.

Requisitos:
    pip install pandas scikit-learn matplotlib plotly scipy
"""

import pandas as pd
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis as LDA
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import confusion_matrix, classification_report
from scipy.spatial.distance import cdist 
import matplotlib.pyplot as plt
import plotly.express as px
import os
import numpy as np

# === 1 CONFIGURACIÓN GLOBAL DE ENTRADA DE DATOS ===

CSV_INPUT_PATH = 'D:/DANIELGONZ/Proyecto_SCP/resultados/estadisticas_combinadas_por_poligono_0.csv'
OUTPUT_DIR = 'D:/DANIELGONZ/Proyecto_SCP/resultados'
ID_FIELD = 'id_pol'
CODE_FIELD = 'code_ue' 

# 6 VARIABLES CLAVE PARA LA CARACTERIZACIÓN
FEATURES_TO_ANALYZE = [
    'R_Mean', 'G_Mean', 'B_Mean', 
    'R_Std', 'G_Std', 'B_Std'
] 

# Máximo de componentes: min(Variables - 1, Clases - 1).
N_LDA_COMPONENTS = 5 
TEST_SIZE_RATIO = 0.3 # 30% de los datos para la prueba (validación)


# === 2 FUNCIONES AUXILIARES ===

#2.1
"""
Función para generar un nombre de archivo único.
Propósito:
    - Evitar sobrescribir resultados anteriores.
    - Añade un sufijo numérico (ej: '_1', '_2') si el archivo ya existe.
Args:
    base_name (str): Nombre base del archivo (ej: 'lda_report').
    directory (str): Ruta donde se guardará el archivo.
    extension (str): Extensión del archivo (ej: '.png', '.csv').
Return:
    str: Ruta absoluta única del archivo.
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
Función de lectura, limpieza, escalamiento y división de datos.
Propósito:
    - Cargar el CSV y limpiar filas con NaN en las 6 variables o en el 'code_ue'.
    - **Contabilizar** el número de muestras por clase y reportarlo.
    - **Filtrar** las clases que tengan menos de 2 muestras para evitar errores de LDA y división.
    - Aplicar escalamiento (StandardScaler) a las variables (crucial para LDA).
    - Dividir los datos en conjuntos de Entrenamiento (70%) y Prueba (30%).
Args:
    No recibe argumentos (usa la ruta global CSV_INPUT_PATH).
Return:
    tuple: X_train, X_test, y_train, y_test (datos divididos), X_scaled (datos escalados completos), df_clean (DataFrame limpio).
"""
def load_and_prepare_data_for_lda():
    print("1. Cargando y preparando datos para LDA...")
    print(f"DEBUG: Intentando leer el archivo en: {CSV_INPUT_PATH}")
    try:
        df = pd.read_csv(CSV_INPUT_PATH)
    except FileNotFoundError:
        raise FileNotFoundError(f"Archivo no encontrado en la ruta: {CSV_INPUT_PATH}")
    
    # 1. Limpieza y preparación inicial
    df_clean = df.dropna(subset=FEATURES_TO_ANALYZE + [CODE_FIELD]).copy()
    df_clean[CODE_FIELD] = df_clean[CODE_FIELD].astype(str)

    # 1.1. CONTABILIZAR CLASES
    print("\n  Conteo de muestras por clase (code_ue) antes del filtrado:")
    counts = df_clean[CODE_FIELD].value_counts().sort_index()
    print(counts.to_string())

    # 1.2. FILTRO DE CLASES CON MENOS DE 2 MUESTRAS (SOLUCIÓN DEL ERROR)
    initial_classes = len(df_clean[CODE_FIELD].unique())
    
    codes_to_keep = counts[counts >= 2].index
    df_clean = df_clean[df_clean[CODE_FIELD].isin(codes_to_keep)]
    final_classes = len(df_clean[CODE_FIELD].unique())
    
    if initial_classes != final_classes:
        removed_codes = set(counts.index) - set(codes_to_keep)
        print(f"\n Se eliminaron {initial_classes - final_classes} clases ({initial_classes} -> {final_classes}) con menos de 2 muestras para el análisis LDA: {list(removed_codes)}")
    else:
        print("\n ✅ Todas las clases tienen al menos 2 muestras. No se requiere filtrado.")

    # 2. Separar X e y
    X = df_clean[FEATURES_TO_ANALYZE].values
    y = df_clean[CODE_FIELD].values
    
    # 3. Escalamiento: Crucial para LDA
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    
    # 4. División de datos (Entrenamiento y Prueba)
    X_train, X_test, y_train, y_test = train_test_split(
        X_scaled, y, test_size=TEST_SIZE_RATIO, stratify=y, random_state=42
    )

    print(f"\n Resumen final:")
    print(f"   -> {len(X_scaled)} muestras totales ({final_classes} clases finales).")
    print(f"   -> Entrenamiento: {len(X_train)} | Prueba: {len(X_test)}")
    
    return X_train, X_test, y_train, y_test, X_scaled, df_clean, scaler


#2.3
"""
Función para aplicar el Análisis Discriminante Lineal (LDA).
Propósito:
    - Entrenar el modelo LDA con los datos de Entrenamiento.
    - Transformar todos los datos a las 5 nuevas dimensiones (LD1-LD5).
    - Obtener los centros (medias) de cada HIC en el espacio de 6 variables escaladas.
Args:
    X_train (numpy.ndarray): Características para el entrenamiento.
    y_train (numpy.ndarray): Etiquetas para el entrenamiento.
    X_scaled (numpy.ndarray): Todas las características escaladas.
Return:
    tuple: lda (modelo entrenado), df_lda (coordenadas LD1-LD5), df_group_means (centros HIC).
"""
def apply_lda_and_analyze(X_train, y_train, X_scaled):
    print("2. Aplicando LDA con 6 variables (max 5 componentes)...")
    
    lda = LDA(n_components=N_LDA_COMPONENTS)
    lda.fit(X_train, y_train)
    
    lda_components = lda.transform(X_scaled)
    
    column_names = [f'LD{i+1}' for i in range(N_LDA_COMPONENTS)]
    df_lda = pd.DataFrame(data = lda_components, columns = column_names)
    
    group_means_scaled = lda.means_
    df_group_means = pd.DataFrame(
        group_means_scaled, 
        index=lda.classes_,
        columns=FEATURES_TO_ANALYZE
    )
                          
    print(f" -> Varianza explicada acumulada por los {N_LDA_COMPONENTS} LDs: {sum(lda.explained_variance_ratio_)*100:.2f}%")
    
    return lda, df_lda, df_group_means


#2.4
"""
Función para calcular la Matriz de Distancias de Mahalanobis.
Propósito:
    - Medir la distancia estadística real entre los centros de las 20 clases (HICs).
    - **Asegura la invertibilidad de la matriz de covarianza (Tikhonov Regularization) para evitar cuelgues.**
    - Ajustar la distancia por la correlación y la varianza de las 6 variables.
    - Exportar la matriz cuadrada de distancias a un archivo CSV.
Args:
    X_scaled (numpy.ndarray): Todas las características escaladas (para la covarianza).
    df_group_means (pandas.DataFrame): Centros de cada HIC en el espacio de 6 variables.
Return:
    str: Ruta absoluta del archivo CSV de distancias.
"""
def calculate_mahalanobis_distances(X_scaled, df_group_means):
    print("3. Calculando la Matriz de Distancias de Mahalanobis...")
    
    # 1. Calcular la matriz de covarianza de la población total (S)
    S_cov = np.cov(X_scaled, rowvar=False) 
    
    # FIX: Regularización de la matriz (añadir un pequeño epsilon a la diagonal)
    epsilon = 1e-6 
    S_cov_regularized = S_cov + epsilon * np.identity(S_cov.shape[0])
    
    # 2. Calcular la inversa de la matriz de covarianza regularizada (S_inv)
    try:
        S_inv = np.linalg.inv(S_cov_regularized)
    except np.linalg.LinAlgError:
        print("\n  ERROR CRÍTICO DE CÁLCULO: La matriz es singular incluso con regularización. Revisar la redundancia de las 6 variables.")
        return None
        
    # 3. Obtener los centros (medias) de los grupos
    centroids = df_group_means.values
    
    # 4. Calcular la distancia de Mahalanobis (vi = V^-1)
    distance_matrix = cdist(centroids, centroids, metric='mahalanobis', VI=S_inv)
    
    # 5. Convertir a DataFrame
    df_distance = pd.DataFrame(
        distance_matrix,
        index=df_group_means.index,
        columns=df_group_means.index
    )
    
    output_path = get_unique_filename('mahalanobis_distance_matrix', OUTPUT_DIR, extension='.csv')
    df_distance.to_csv(output_path, index=True)
    
    print(f"   Matriz de Distancias Mahalanobis guardada en: {output_path}")
    return output_path


#2.5
"""
Función para validar el modelo LDA y generar la Matriz de Confusión.
Propósito:
    - Predecir las etiquetas del conjunto de Prueba (X_test).
    - Comparar predicciones con etiquetas reales para evaluar el rendimiento.
    - Generar el Reporte de Clasificación (Accuracy, F1-Score) y la Matriz de Confusión.
Args:
    lda (modelo LDA): Modelo entrenado en el paso 2.3.
    X_test (numpy.ndarray): Características para la validación.
    y_test (numpy.ndarray): Etiquetas reales para la validación.
Return:
    str: Ruta absoluta del archivo TXT con el reporte y la matriz.
"""
def run_classification_and_report(lda, X_test, y_test):
    print("4. Validando el modelo con Matriz de Confusión...")
    
    y_pred = lda.predict(X_test)
    report = classification_report(y_test, y_pred, zero_division=0)
    cm = confusion_matrix(y_test, y_pred, labels=lda.classes_)
    df_cm = pd.DataFrame(cm, index=lda.classes_, columns=lda.classes_)
    
    output_path_report = get_unique_filename('lda_classification_report', OUTPUT_DIR, extension='.txt')
    with open(output_path_report, 'w') as f:
        f.write("=== REPORTE DE CLASIFICACIÓN LDA (VALIDACIÓN) ===\n")
        f.write(report)
        f.write("\n\n=== MATRIZ DE CONFUSIÓN (FILA=REAL, COLUMNA=PREDICCIÓN) ===\n")
        f.write(df_cm.to_string())
        
    print(f"   Reporte de Clasificación (Matriz de Confusión) guardado en: {output_path_report}")
    return output_path_report


#2.6 NUEVO MÉTODO: Generar Informe de Interpretación de Loadings
def generate_interpretation_report(lda, df_group_means, report_path):
    """
    Función para generar un informe de interpretación de las Dimensiones Lineales (LDs).
    Propósito:
        - Calcular y reportar los 'Loadings' (coeficientes de transformación) del LDA.
        - Estos loadings indican qué variable original (R_Mean, B_Std) contribuye más a la formación de cada LD (LD1, LD2...).
        - Añade esta información al archivo de reporte existente para consolidar resultados.
    Args:
        lda (modelo LDA): Modelo LDA entrenado.
        df_group_means (pandas.DataFrame): Centros de los HIC en el espacio escalado.
        report_path (str): Ruta del archivo TXT de reporte existente donde se adjuntará el informe.
    Return:
        str: Ruta absoluta del archivo TXT actualizado.
    """
    print("6. Generando Informe de Interpretación de Componentes LD...")

    # Coeficientes de Transformación (Loadings)
    # lda.scalings_ representa la matriz de transformación del espacio escalado al espacio LD.
    n_features, n_components_calculados = lda.scalings_.shape
    
    loadings = pd.DataFrame(
        lda.scalings_,
        columns=[f'LD{i+1}' for i in range(n_components_calculados)],
        index=FEATURES_TO_ANALYZE
    )

    with open(report_path, 'a') as f: 
        f.write("\n\n" + "="*80 + "\n")
        f.write("=== 6. INFORME DE INTERPRETACIÓN LDA (LOADINGS) ===\n")
        f.write("Los 'Loadings' indican la contribución de cada variable original a cada Dimensión Lineal (LD).\n")
        
        f.write("\n--- Varianza Explicada por cada LD ---\n")
        # Ajustamos también esto para evitar errores si las longitudes difieren
        variance_df = pd.DataFrame(
             {'LD': [f'LD{i+1}' for i in range(len(lda.explained_variance_ratio_))],
              'Varianza (%)': [v * 100 for v in lda.explained_variance_ratio_]}
        )
        f.write(variance_df.to_string(index=False, float_format="{:.2f}".format))
        
        f.write("\n\n--- Loadings (Pesos) de las 6 Características en las Dimensiones Calculadas ---\n")
        f.write(loadings.to_string(float_format="{:.4f}".format))
        
        f.write("\n\n--- Medias de los HIC en el Espacio Escaldo (Centros) ---\n")
        f.write(df_group_means.to_string(float_format="{:.4f}".format))
        f.write("\n" + "="*80 + "\n")
    
    print(f"   Informe de Interpretación de Loadings añadido a: {report_path}")
    return report_path



#2.7
"""
Función para generar una visualización 2D INTERACTIVA de la separación LDA.
Propósito:
    - Crear un gráfico de dispersión de LD1 vs LD2 usando Plotly.
    - Permitir la interacción (zoom, hover) para inspeccionar el 'id_pol' y las 6 variables originales.
Args:
    df_lda (pandas.DataFrame): Coordenadas LD1 y LD2 de todas las muestras.
    df_original (pandas.DataFrame): DataFrame original limpio (contiene ID y variables originales).
Return:
    str: Ruta absoluta del archivo HTML interactivo creado.
"""
def plot_lda_2d_interactive(df_lda, df_original):
    print("5.1 Generando visualización 2D INTERACTIVA (HTML)...")

    df_plot = df_lda[['LD1', 'LD2']].copy()
    
    df_plot[ID_FIELD] = df_original[ID_FIELD].values
    df_plot[CODE_FIELD] = df_original[CODE_FIELD].values
    for feature in FEATURES_TO_ANALYZE:
        df_plot[feature] = df_original[feature].values

    fig = px.scatter(
        df_plot, 
        x='LD1', 
        y='LD2',
        color=CODE_FIELD,
        title=f'Separación LDA 2D Interactiva (LD1 vs LD2) - Coloreada por {CODE_FIELD}',
        hover_data=[ID_FIELD, CODE_FIELD] + FEATURES_TO_ANALYZE + ['LD1', 'LD2']
    )

    output_path = get_unique_filename('lda_dispersion_2d_interactivo', OUTPUT_DIR, extension='.html')
    fig.write_html(output_path)
    
    print(f"   Visualización 2D LDA Interactiva guardada en: {output_path}")
    return output_path


#2.8
"""
Función para generar una visualización 2D ESTÁTICA de la separación LDA.
Propósito:
    - Crear un gráfico de dispersión de LD1 vs LD2 usando Matplotlib.
    - **Corregir la leyenda** para mostrar los 'code_ue' reales (ej: 6210, 9180) en lugar de códigos numéricos.
Args:
    df_lda (pandas.DataFrame): Coordenadas LD1 y LD2 de todas las muestras.
    y (numpy.ndarray): Etiquetas de clase (code_ue).
Return:
    str: Ruta absoluta del archivo PNG estático creado.
"""
def plot_lda_separation(df_lda, y):
    print("5.2 Generando visualización de separación 2D ESTÁTICA (PNG)...")

    df_plot = df_lda[['LD1', 'LD2']].copy()
    df_plot[CODE_FIELD] = y
    
    categories = df_plot[CODE_FIELD].astype('category')
    numeric_codes = categories.cat.codes
    unique_codes = categories.cat.categories.tolist()
    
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
    
    plt.xlabel('Componente Discriminante Lineal 1 (LD1)', fontsize=14)
    plt.ylabel('Componente Discriminante Lineal 2 (LD2)', fontsize=14)
    plt.title(f'Análisis Discriminante Lineal (LDA) - Separación de {CODE_FIELD}', fontsize=16)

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

    print(f"   Gráfico de separación LDA 2D estático guardado en: {output_path}")
    return output_path


# === 3 PRINCIPAL (MAIN) ===
"""
Función principal que orquesta el flujo de análisis.
Propósito:
    - Llama secuencialmente a todas las funciones de procesamiento, cálculo y visualización.
    - Muestra al usuario las rutas de salida de todos los resultados clave (Distancia, Reporte, Gráficos).
Args:
    No recibe argumentos.
Return:
    None.
"""
def main():
    """
    Función principal que orquesta el flujo de análisis.
    """
    print("=== INICIO DEL ANÁLISIS DE CARACTERIZACIÓN Y DISTANCIA DE HIC (LDA) ===")

    try:
        os.makedirs(OUTPUT_DIR, exist_ok=True)
        
        # 1. Cargar, preparar y dividir datos (70/30)
        X_train, X_test, y_train, y_test, X_scaled, df_original, scaler = load_and_prepare_data_for_lda()

        # 2. Aplicar LDA (entrenar el modelo y obtener las coordenadas)
        lda, df_lda, df_group_means = apply_lda_and_analyze(X_train, y_train, X_scaled)
        
        # 3. Calcular y exportar las Distancias de Mahalanobis
        distance_path = calculate_mahalanobis_distances(X_scaled, df_group_means)
        
        if distance_path is None:
            print("\n 🚫 El proceso se detuvo después de un error crítico de cálculo en la distancia de Mahalanobis.")
            return

        # 4. Validar el modelo y generar la Matriz de Confusión
        report_path = run_classification_and_report(lda, X_test, y_test)
        
        # 5. Generar el Informe de Interpretación de Componentes LD (NUEVO PASO)
        # Se adjunta al archivo de reporte generado en el paso 4
        report_path = generate_interpretation_report(lda, df_group_means, report_path)
        
        # 6. Generar Visualizaciones
        html_path = plot_lda_2d_interactive(df_lda, df_original) 
        png_path = plot_lda_separation(df_lda, df_original[CODE_FIELD].values)
        
        print("\n=== PROCESO COMPLETADO EXITOSAMENTE ===")
        print(f"Rutas de salida:")
        print(f" - Matriz de Distancias de Mahalanobis (CSV): {distance_path}")
        print(f" - Reporte de Clasificación e Interpretación (TXT): {report_path}")
        print(f" - Gráfico 2D Interactivo (LDA): {html_path}")
        print(f" - Gráfico 2D Estático (LDA): {png_path}")

    except Exception as e:
        print(f"\n   ERROR CRÍTICO NO CONTROLADO: {e}")
        

# === 4 EJECUCIÓN DEL SCRIPT ===
if __name__ == "__main__":
    main()
"""
================================================================================
MASTER SCRIPT: CARACTERIZACIÓN Y CLASIFICACIÓN DE HIC (12 VARIABLES)
================================================================================
Propósito:
    1. Integrar Color (RGB Mean), Textura (RGB Std) y Física (los 6 Índices) en un solo modelo.
    2. Entrenar un clasificador LDA con división Train/Test (70/30).
    3. Evaluar la mejora de precisión respecto a los modelos anteriores.
    4. Generar un reporte interpretativo y visualizaciones diagnósticas completas
       (Matriz de Confusión, PCA 3D y Separación LDA 2D).

Requisitos:
    pip install pandas scikit-learn matplotlib seaborn plotly numpy
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import plotly.express as px
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis as LDA
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
import os

# === 1. CONFIGURACIÓN ===
# 🚨 AJUSTA ESTA RUTA DE ARCHIVO si es necesario
CSV_INPUT_PATH = 'D:/DANIELGONZ/Proyecto_SCP/resultados/estadisticas_combinadas_por_poligono_0.csv'
OUTPUT_DIR = 'D:/DANIELGONZ/Proyecto_SCP/resultados/Master_Analysis_12Vars'
ID_FIELD = 'id_pol'
CODE_FIELD = 'code_ue'

# Definición de Variables
STATS_FEATURES = ['R_Mean', 'G_Mean', 'B_Mean', 'R_Std', 'G_Std', 'B_Std'] # 6 Variables
# TODOS los 6 índices espectrales
INDICES_TO_CALCULATE = ['ExG', 'Saturation', 'Brightness', 'ExGR', 'VARI', 'NDI'] # 6 Variables
# TOTAL DE CARACTERÍSTICAS: 6 (Estadísticas) + 6 (Índices) = 12
ALL_FEATURES = STATS_FEATURES + INDICES_TO_CALCULATE 

# === 2. FUNCIONES DE PROCESAMIENTO ===

def get_unique_filename(base_name, directory, extension='.txt'):
    """Función para generar un nombre de archivo único."""
    os.makedirs(directory, exist_ok=True)
    file_name = f"{base_name}{extension}"
    full_path = os.path.join(directory, file_name)
    counter = 1
    while os.path.exists(full_path):
        file_name = f"{base_name}_{counter}{extension}"
        full_path = os.path.join(directory, file_name)
        counter += 1
    return full_path

def calculate_indices(df):
    """Calcula los SEIS índices espectrales clave."""
    df_calc = df.copy()
    R = df_calc['R_Mean']
    G = df_calc['G_Mean']
    B = df_calc['B_Mean']
    sum_rgb = R + G + B
    
    # 1. ExG (Excess Green)
    df_calc['ExG'] = 2 * G - R - B
    # 2. Saturation
    df_calc['Saturation'] = np.where(sum_rgb != 0, 1 - (3 * np.minimum.reduce([R, G, B]) / sum_rgb), 0)
    # 3. Brightness
    df_calc['Brightness'] = sum_rgb / 3
    
    # 4. ExGR (Excess Green minus Excess Red)
    ex_red = 1.4 * R - G
    df_calc['ExGR'] = df_calc['ExG'] - ex_red
    
    # 5. VARI (Visible Atmospherically Resistant Index)
    df_calc['VARI'] = np.where((G + R - B) != 0, (G - R) / (G + R - B), 0)
    
    # 6. NDI (Normalized Difference Index - G/R)
    df_calc['NDI'] = np.where((G + R) != 0, (G - R) / (G + R), 0)
    
    return df_calc

def load_prepare_split_data():
    """Carga, limpia, calcula variables, escala y divide en Train/Test."""
    print("1. ⚙️ Preparando datos (Ingeniería de Características 12 variables + Split)...")
    
    # Carga
    df = pd.read_csv(CSV_INPUT_PATH)
    
    # Nos aseguramos de tener las columnas para estadísticos
    required_cols = STATS_FEATURES + [CODE_FIELD] 
    df_clean = df.dropna(subset=required_cols).copy()
    df_clean[CODE_FIELD] = df_clean[CODE_FIELD].astype(str)
    
    # Cálculo de los 6 Índices
    df_full = calculate_indices(df_clean)
    
    # Filtrado de clases minúsculas (<2 muestras, necesario para stratify y LDA)
    counts = df_full[CODE_FIELD].value_counts()
    valid_codes = counts[counts >= 2].index
    df_final = df_full[df_full[CODE_FIELD].isin(valid_codes)].copy()
    
    print(f"   -> Clases válidas para modelado: {len(valid_codes)}")
    
    # Definir X (12 variables) e y
    X = df_final[ALL_FEATURES].values
    y = df_final[CODE_FIELD].values
    
    # División Train/Test (70% Entrenamiento, 30% Test)
    X_train, X_test, y_train, y_test, idx_train, idx_test = train_test_split(
        X, y, df_final.index, test_size=0.3, stratify=y, random_state=42
    )
    
    # Escalamiento (Fit en Train, Transform en Test para evitar data leakage)
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    X_full_scaled = scaler.transform(X) # Para visualizaciones globales
    
    print(f"   -> Muestras Totales: {len(X)} | Train: {len(X_train)} | Test: {len(X_test)}")
    
    return (X_train_scaled, X_test_scaled, y_train, y_test, 
            X_full_scaled, y, df_final, scaler)

# === 3. ANÁLISIS Y REPORTE ===

def train_evaluate_lda(X_train, y_train, X_test, y_test):
    """Entrena LDA y evalúa en el set de prueba."""
    print("2. 🧠 Entrenando Modelo LDA con 12 Variables...")
    
    # El número de componentes de LDA es min(n_features, n_classes - 1)
    lda = LDA() 
    lda.fit(X_train, y_train)
    
    # Predicción
    y_pred = lda.predict(X_test)
    
    # Métricas
    acc = accuracy_score(y_test, y_pred)
    # Genera el reporte sin error si una clase no tiene muestras en test set (aunque stratify lo minimiza)
    report = classification_report(y_test, y_pred, zero_division=0) 
    cm = confusion_matrix(y_test, y_pred, labels=lda.classes_)
    
    print(f"   -> ✅ PRECISIÓN GLOBAL (ACCURACY): {acc*100:.2f}%")
    
    return lda, y_pred, acc, report, cm

def generate_master_report(lda, pca_model, acc, class_report, df_final, path):
    """Genera el archivo de texto interpretativo final."""
    print("5. Escribiendo Reporte de 12 Variables...")
    
    # Loadings de LDA (Importancia de variables para separar)
    # Se usan solo las primeras 3 LDs para la interpretación
    n_components_lda = lda.scalings_.shape[1]
    n_display_lds = min(3, n_components_lda)
    
    lda_scalings = pd.DataFrame(
        lda.scalings_[:, :n_display_lds], 
        index=ALL_FEATURES,
        columns=[f'LD{i+1}' for i in range(n_display_lds)]
    )
    
    # Loadings de PCA (Estructura de los datos)
    pca_loadings = pd.DataFrame(
        pca_model.components_.T,
        index=ALL_FEATURES,
        columns=['CP1', 'CP2', 'CP3']
    )
    
    # Medias por clase
    group_means = df_final.groupby(CODE_FIELD)[ALL_FEATURES].mean()
    
    with open(path, 'w', encoding='utf-8') as f:
        f.write("============================================================\n")
        f.write(f"  REPORTE DE CLASIFICACIÓN HIC (12 VARIABLES)\n")
        f.write("============================================================\n\n")
        
        f.write(f"1. RENDIMIENTO GLOBAL\n")
        f.write(f"  Precisión (Accuracy) en Test Set: {acc*100:.2f}%\n")
        f.write(f"  VARIABLES USADAS: Medias RGB (3) + Desv. Estándar RGB (3) + Índices (6) = 12\n\n")
        
        f.write("2. INTERPRETACIÓN DE VARIABLES (¿QUÉ IMPORTA MÁS?)\n")
        f.write("  A. Análisis de Componentes Principales (Estructura de Datos - Loadings):\n")
        f.write("  (Valores absolutos altos indican gran contribución a la CP)\n")
        f.write(pca_loadings.to_string(float_format="{:.4f}".format))
        f.write("\n\n")
        
        f.write("  B. Análisis Discriminante (Pesos de Separación - LDs):\n")
        f.write("  (Valores absolutos altos indican qué variable es MÁS CLAVE para la separación de clases)\n")
        f.write(lda_scalings.to_string(float_format="{:.4f}".format))
        f.write("\n\n")
        
        f.write("3. FIRMAS ESPECTRALES PROMEDIO (ADN DE CADA HIC)\n")
        f.write(group_means.to_string(float_format="{:.2f}".format))
        f.write("\n\n")
        
        f.write("4. DETALLE DE CLASIFICACIÓN POR CLASE (Precision, Recall, F1-Score)\n")
        f.write(class_report)
        
    return path

# === 4. VISUALIZACIONES ===

def plot_confusion_matrix_heatmap(cm, classes, acc):
    """Genera un mapa de calor para ver errores fácilmente."""
    print("3. 🎨 Generando Heatmap de Matriz de Confusión...")
    
    plt.figure(figsize=(14, 12))
    sns.heatmap(cm, annot=False, fmt='d', cmap='Blues', 
                xticklabels=classes, yticklabels=classes)
    
    plt.title(f'Matriz de Confusión (12 Vars) - Accuracy: {acc*100:.1f}%', fontsize=16)
    plt.ylabel('Clase Real', fontsize=12)
    plt.xlabel('Clase Predicha', fontsize=12)
    plt.xticks(rotation=45, ha='right')
    
    path = get_unique_filename('Master_12Vars_Confusion_Heatmap', OUTPUT_DIR, '.png')
    plt.savefig(path, bbox_inches='tight')
    plt.close()
    return path

def plot_pca_interactive(X_scaled, df_final):
    """Visualización 3D Interactiva de la estructura de las 12 variables."""
    print("4.1 Generando PCA 3D Interactivo...")
    
    # Reducción a 3D de las 12 variables
    pca = PCA(n_components=3)
    components = pca.fit_transform(X_scaled)
    
    df_plot = df_final.copy()
    df_plot['CP1'] = components[:, 0]
    df_plot['CP2'] = components[:, 1]
    df_plot['CP3'] = components[:, 2]
    
    fig = px.scatter_3d(
        df_plot, x='CP1', y='CP2', z='CP3', color=CODE_FIELD,
        title='Espacio 3D de Clasificación (PCA - 12 Variables)',
        hover_data=[CODE_FIELD] + ALL_FEATURES
    )
    
    path = get_unique_filename('Master_12Vars_PCA_3D', OUTPUT_DIR, '.html')
    fig.write_html(path)
    return pca, path

def plot_lda_2d(lda, X_scaled, y):
    """Gráfico estático de separación LDA."""
    print("4.2 Generando LDA 2D Estático...")
    
    # Transformación a las primeras 2 Dimensiones Lineales
    try:
        X_lda = lda.transform(X_scaled)
    except ValueError as e:
        print(f"   Advertencia: No se pudo transformar a LDA 2D. {e}")
        return None

    if X_lda.shape[1] < 2:
        print("   Advertencia: LDA generó menos de 2 dimensiones para la visualización. Saltando.")
        return None

    plt.figure(figsize=(12, 10))
    unique_y = np.unique(y)
    colors = plt.cm.nipy_spectral(np.linspace(0, 1, len(unique_y)))
    
    for color, label in zip(colors, unique_y):
        # Asegurarse de que X_lda[y == label, 1] exista
        if np.sum(y == label) > 0:
             plt.scatter(X_lda[y == label, 0], X_lda[y == label, 1], 
                         alpha=0.7, c=[color], label=label, s=30, edgecolors='k', linewidth=0.3)
        
    plt.legend(bbox_to_anchor=(1.05, 1), loc='upper left', title="Código HIC")
    plt.title('Mapa de Separación LDA (12 Variables)', fontsize=16)
    plt.xlabel('LD1 (Separación Principal)', fontsize=12)
    plt.ylabel('LD2 (Separación Secundaria)', fontsize=12)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    
    path = get_unique_filename('Master_12Vars_LDA_Separation', OUTPUT_DIR, '.png')
    plt.savefig(path)
    plt.close()
    return path

# === 5. MAIN ===

def main():
    """Función principal que orquesta el flujo de análisis."""
    try:
        # 1. Preparación
        (X_train, X_test, y_train, y_test, 
         X_full, y_full, df_full, scaler) = load_prepare_split_data()
        
        # 2. Entrenamiento y Evaluación
        lda_model, y_pred, acc, report_text, cm = train_evaluate_lda(X_train, y_train, X_test, y_test)
        
        # 3. Visualización
        heatmap_path = plot_confusion_matrix_heatmap(cm, lda_model.classes_, acc)
        pca_model, pca_path = plot_pca_interactive(X_full, df_full) # Usamos full para ver todo el mapa
        lda_path = plot_lda_2d(lda_model, X_full, y_full)
        
        # 4. Reporte Maestro
        report_path = get_unique_filename('Master_Report_12Vars_Interpretation', OUTPUT_DIR, '.txt')
        generate_master_report(lda_model, pca_model, acc, report_text, df_full, report_path)
        
        print("\n=== 🏆 ANÁLISIS MAESTRO (12 VARIABLES) COMPLETADO ===")
        print(f"Resultados guardados en: {OUTPUT_DIR}")
        print(f"1. Reporte e Interpretación: {os.path.basename(report_path)}")
        print(f"2. PCA 3D Interactivo: {os.path.basename(pca_path)}")
        print(f"3. Heatmap Confusión: {os.path.basename(heatmap_path)}")
        if lda_path:
             print(f"4. Mapa Separación LDA: {os.path.basename(lda_path)}")
        
    except Exception as e:
        print(f"\n❌ ERROR CRÍTICO: {e}")

if __name__ == "__main__":
    main()
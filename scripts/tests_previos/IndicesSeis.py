"""
================================================================================
ESTUDIO DE ROBUSTEZ Y CARACTERIZACIÓN POR 6 ÍNDICES ESPECTRALES (PCA y LDA)
================================================================================
Propósito:
    1. Calcular SEIS índices espectrales clave:
       - Existentes: ExG, Saturation, Brightness.
       - Nuevos: ExGR, VARI, NDI.
    2. Aplicar PCA (3 componentes) a los 6 índices para descorrelacionarlos y ver su estructura.
    3. Mostrar la contribución de cada uno de los 6 índices a los Componentes Principales (Loadings).
    4. Aplicar LDA a las 3 Componentes Principales (CPs) para maximizar la separación de las 19 clases HIC.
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
# 🚨 LISTA AMPLIADA: Ahora contiene los 6 índices que se analizarán con PCA/LDA
INDICES_TO_ANALYZE = ['ExG', 'Saturation', 'Brightness', 'ExGR', 'VARI', 'NDI']

N_PCA_COMPONENTS = 3 
N_LDA_COMPONENTS = 2


# === 2 FUNCIONES AUXILIARES DE CÁLCULO Y ANÁLISIS ===

def get_unique_filename(base_name, directory, extension='.png'):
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

# 🚨 FUNCIÓN DE CÁLCULO AMPLIADA: Añade ExGR, VARI y NDI
def calculate_indices(df):
    """
    Calcula los SEIS índices espectrales clave a partir de las bandas R, G, B.
    """
    df_calc = df.copy()
    R = df_calc['R_Mean']
    G = df_calc['G_Mean']
    B = df_calc['B_Mean']
    sum_rgb = R + G + B
    
    # Índices ORIGINALES (3)
    df_calc['ExG'] = 2 * G - R - B
    df_calc['Saturation'] = np.where(sum_rgb != 0, 1 - (3 * np.minimum.reduce([R, G, B]) / sum_rgb), 0)
    df_calc['Brightness'] = sum_rgb / 3
    
    # Índices PROPUESTOS (3)
    # 1. ExGR (Excess Green minus Excess Red)
    ex_red = 1.4 * R - G
    df_calc['ExGR'] = df_calc['ExG'] - ex_red
    
    # 2. VARI (Visible Atmospherically Resistant Index)
    df_calc['VARI'] = np.where((G + R - B) != 0, (G - R) / (G + R - B), 0)
    
    # 3. NDI (Normalized Difference Index - G/R)
    df_calc['NDI'] = np.where((G + R) != 0, (G - R) / (G + R), 0)
    
    return df_calc

def load_and_prepare_data():
    """Carga, limpia, calcula los 6 índices y escala los datos."""
    print("1. Cargando y preparando datos para PCA/LDA (6 Índices)...")
    try:
        df = pd.read_csv(CSV_INPUT_PATH)
    except FileNotFoundError:
        raise FileNotFoundError(f"Archivo no encontrado en la ruta: {CSV_INPUT_PATH}")
    
    # Asegurarse de que las columnas RGB necesarias existan y no sean NaN
    df_clean = df.dropna(subset=FEATURES_INPUT + [CODE_FIELD]).copy()
    df_clean[CODE_FIELD] = df_clean[CODE_FIELD].astype(str)

    # Cálculo de los 6 Índices
    df_indices = calculate_indices(df_clean)
    
    # Filtrado de clases con menos de 2 muestras
    counts = df_indices[CODE_FIELD].value_counts()
    codes_to_keep = counts[counts >= 2].index
    df_filtered = df_indices[df_indices[CODE_FIELD].isin(codes_to_keep)].reset_index(drop=True)
    
    # Separar X (6 índices) e y (etiquetas)
    X = df_filtered[INDICES_TO_ANALYZE].values
    y = df_filtered[CODE_FIELD].values
    
    # Escalamiento: Crucial para PCA y LDA
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    print(f"   -> {len(X_scaled)} muestras válidas con {len(np.unique(y))} clases (usando 6 índices).")
    
    return X_scaled, y, df_filtered

def apply_pca_3d(X_scaled):
    """Aplica PCA (3 Componentes) a los 6 Índices Espectrales escalados."""
    print("2. Aplicando PCA (3 Componentes) a los 6 Índices...")
    
    pca = PCA(n_components=N_PCA_COMPONENTS)
    X_pca = pca.fit_transform(X_scaled)
    
    column_names = [f'CP{i+1}' for i in range(N_PCA_COMPONENTS)]
    df_pca = pd.DataFrame(data = X_pca, columns = column_names)
    
    variance = pca.explained_variance_ratio_
    print(f"   -> Varianza explicada acumulada: {sum(variance)*100:.2f}%")
    
    return pca, X_pca, df_pca
    
def apply_lda_on_pca(X_pca, y):
    """Aplica LDA sobre las 3 CPs resultantes del PCA (2 Dimensiones Lineales)."""
    print("3. Aplicando LDA (2 Componentes) sobre los 3 CPs...")
    
    # Si tenemos más de 2 clases, el número máximo de componentes de LDA es (n_classes - 1)
    n_classes = len(np.unique(y))
    n_components = min(N_LDA_COMPONENTS, n_classes - 1)
    
    lda = LDA(n_components=n_components)
    lda.fit(X_pca, y)
    X_lda = lda.transform(X_pca)
    
    column_names = [f'LD{i+1}' for i in range(n_components)]
    df_lda = pd.DataFrame(data = X_lda, columns = column_names)
    
    variance = lda.explained_variance_ratio_
    print(f"   -> Varianza explicada acumulada por LD1 y LD2: {sum(variance)*100:.2f}%")
    
    return lda, df_lda

# === 3 FUNCIONES DE VISUALIZACIÓN Y REPORTE ===

def plot_pca_3d_interactive(df_pca, df_original):
    """Genera una visualización 3D INTERACTIVA de PCA (CP1, CP2, CP3) con los 6 índices en el hover."""
    print("4.1 Generando visualización 3D INTERACTIVA (PCA de 6 Índices)...")

    df_plot = df_pca.copy()
    df_plot[CODE_FIELD] = df_original[CODE_FIELD]
    # Añadir los 6 índices para el hover
    for indice in INDICES_TO_ANALYZE:
        df_plot[indice] = df_original[indice]

    fig = px.scatter_3d(
        df_plot, 
        x='CP1', 
        y='CP2', 
        z='CP3',
        color=CODE_FIELD,
        title='PCA 3D de 6 Índices Espectrales (CP1, CP2, CP3)',
        hover_data=[CODE_FIELD] + INDICES_TO_ANALYZE
    )
    
    output_path = get_unique_filename('pca_6indices_3d_interactivo', OUTPUT_DIR, extension='.html')
    fig.write_html(output_path)
    
    print(f"   Visualización 3D PCA Interactiva guardada en: {output_path}")
    return output_path

def plot_lda_separation_2d(df_lda, y, lda):
    """Genera una visualización 2D ESTÁTICA de LDA (LD1 vs LD2 sobre PCA)."""
    print("4.2 Generando visualización 2D ESTÁTICA (LDA sobre PCA)...")

    df_plot = df_lda.copy()
    df_plot[CODE_FIELD] = y
    
    categories = df_plot[CODE_FIELD].astype('category')
    numeric_codes = categories.cat.codes
    unique_codes = categories.cat.categories.tolist()
    
    variance = lda.explained_variance_ratio_

    plt.figure(figsize=(12, 10))
    
    # Solo graficamos si tenemos al menos 2 dimensiones lineales (LD1 y LD2)
    if lda.n_components_ < 2:
        print("   Advertencia: LDA generó menos de 2 componentes (pocas clases). Saltando gráfico 2D.")
        return None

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

    # Añadir Leyenda si no hay demasiadas clases
    if len(unique_codes) < 40:
        legend_handles, _ = scatter.legend_elements()
        plt.legend(legend_handles, unique_codes,
                   title=CODE_FIELD, 
                   loc="best", 
                   bbox_to_anchor=(1.05, 1))

    plt.grid(True, linestyle='--', alpha=0.6)
    
    output_path = get_unique_filename('lda_on_pca_6indices_separation', OUTPUT_DIR, extension='.png')
    plt.savefig(output_path, bbox_inches='tight') 
    plt.close()

    print(f"   Gráfico de separación LDA 2D estático guardado en: {output_path}")
    return output_path

def generate_comprehensive_report(pca, lda, df_with_indices, report_base_name):
    """Genera un informe de texto explicando la cadena de transformaciones (6 Índices -> PCA -> LDA)."""
    print("5. Generando Informe de Interpretación Completo...")
    
    output_path = get_unique_filename(report_base_name, OUTPUT_DIR, extension='.txt')
    
    # 1. Preparar Loadings de PCA (6 Índices -> CPs)
    pca_loadings = pd.DataFrame(
        pca.components_.T, 
        columns=[f'CP{i+1}' for i in range(pca.n_components_)], 
        index=INDICES_TO_ANALYZE
    )
    
    # 2. Preparar Loadings de LDA (CPs -> LDs)
    n_components_lda = lda.scalings_.shape[1] if lda.scalings_.ndim > 1 else 1 # Para manejar 1 o 2 componentes
    lda_loadings = pd.DataFrame(
        lda.scalings_,
        columns=[f'LD{i+1}' for i in range(n_components_lda)],
        index=[f'CP{i+1}' for i in range(pca.n_components_)]
    )
    
    # 3. Calcular Medias de los Índices por Clase (Code_UE)
    group_means = df_with_indices.groupby(CODE_FIELD)[INDICES_TO_ANALYZE].mean()

    with open(output_path, 'w') as f:
        f.write("=== REPORTE DE ROBUSTEZ: CARACTERIZACIÓN POR 6 ÍNDICES ESPECTRALES + PCA + LDA ===\n\n")
        
        f.write("1. ANÁLISIS DE COMPONENTES PRINCIPALES (PCA) - 6 ÍNDICES\n")
        f.write("Propósito: Identificar las 3 dimensiones fundamentales que explican la variabilidad de los 6 índices.\n")
        f.write("-" * 80 + "\n")
        f.write(f"Varianza Explicada por CP:\n")
        for i, var in enumerate(pca.explained_variance_ratio_):
            f.write(f"  CP{i+1}: {var*100:.2f}%\n")
        
        f.write("\nLOADINGS PCA (Contribución de cada índice a los CPs):\n")
        f.write(pca_loadings.to_string(float_format="{:.4f}".format))
        f.write("\n\nINTERPRETACIÓN CLAVE:\n")
        f.write("  - CP1: Mide generalmente la 'Oscuridad vs Claridad' (Alto peso en Brightness/NDI/VARI).\n")
        f.write("  - CP2: Mide la 'Pureza del Color/Vigor' (Alto peso en ExG/ExGR/Saturation).\n")
        f.write("  - El patrón de pesos (Loadings) te dice qué índices se agrupan para formar cada CP.\n")
        f.write("-" * 80 + "\n\n")
        
        f.write("2. ANÁLISIS DISCRIMINANTE LINEAL (LDA sobre PCA)\n")
        f.write("Propósito: Encontrar los ejes (LDs) de máxima separación de las 19 clases de HIC.\n")
        f.write("-" * 80 + "\n")
        f.write(f"Varianza Explicada por LD:\n")
        for i, var in enumerate(lda.explained_variance_ratio_):
            f.write(f"  LD{i+1}: {var*100:.2f}%\n")
        f.write("\nLOADINGS LDA (Pesos de los CPs en la separación):\n")
        f.write(lda_loadings.to_string(float_format="{:.4f}".format))
        f.write("\n\nINTERPRETACIÓN CLAVE:\n")
        f.write("  - Los valores absolutos más altos indican qué CP (y, por extensión, qué índice) es MÁS IMPORTANTE para distinguir las clases.\n")
        f.write("-" * 80 + "\n\n")
        
        f.write("3. CARACTERIZACIÓN FÍSICA DE LOS HÁBITATS (MEDIAS)\n")
        f.write("Valores promedio de los 6 índices calculados para cada clase (escala original).\n")
        f.write("-" * 80 + "\n")
        f.write(group_means.to_string(float_format="{:.4f}".format))
        f.write("\n" + "="*80 + "\n")

    print(f"   Reporte guardado en: {output_path}")
    return output_path


# === 4 PRINCIPAL (MAIN) ===
def main():
    """Función principal que orquesta el flujo de análisis."""
    print("=== INICIO DEL ANÁLISIS DE ROBUSTEZ (6 ÍNDICES -> PCA -> LDA) ===")

    try:
        os.makedirs(OUTPUT_DIR, exist_ok=True)
        
        # 1. Cargar, calcular 6 índices y escalar
        X_scaled, y, df_original = load_and_prepare_data()

        # 2. Aplicar PCA (3D) sobre los 6 índices
        pca, X_pca, df_pca = apply_pca_3d(X_scaled)

        # 3. Aplicar LDA sobre el resultado del PCA (2D)
        lda, df_lda = apply_lda_on_pca(X_pca, y)
        
        # 4. Generar REPORTE DE TEXTO (con Loadings de 6 índices)
        report_path = generate_comprehensive_report(pca, lda, df_original, 'reporte_robustez_6indices')

        # 5. Generar Visualizaciones
        html_3d_path = plot_pca_3d_interactive(df_pca, df_original) 
        png_2d_path = plot_lda_separation_2d(df_lda, y, lda)
        
        print("\n=== PROCESO COMPLETADO EXITOSAMENTE ===")
        print(f"Rutas de salida:")
        print(f" - Reporte de Interpretación (TXT): {report_path}")
        print(f" - Visualización PCA 3D (6 Índices) Interactiva: {html_3d_path}")
        if png_2d_path:
             print(f" - Gráfico LDA 2D (sobre PCA) Estático: {png_2d_path}")

    except Exception as e:
        print(f"\n  ERROR CRÍTICO NO CONTROLADO: {e}")

# === 5 EJECUCIÓN DEL SCRIPT ===
if __name__ == "__main__":
    main()
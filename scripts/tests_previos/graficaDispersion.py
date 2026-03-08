"""
Descripcion:
    Genera un Diagrama de Dispersión del Espacio de Color RGB (R_Mean, G_Mean, B_Mean)
    de un archivo CSV para visualizar la distribución de los polígonos.

    1. Visualización 3D Interactiva (HTML): Ejes X=R_Mean, Y=G_Mean, Z=B_Mean.
    2. Visualización 2D Estática (PNG): Ejes X=R_Mean, Y=G_Mean.
    
    Ambos gráficos están coloreados por el campo 'code_ue'.
"""

import pandas as pd
import matplotlib.pyplot as plt
import plotly.express as px
import os
import glob
# Las librerías sklearn y numpy ya no son necesarias para este análisis.

# === 1 CONFIGURACIÓN GLOBAL DE ENTRADA DE DATOS ===

# Ruta del archivo CSV de entrada (ajusta si es necesario)
CSV_INPUT_PATH = 'D:/DANIELGONZ/Proyecto_SCP/resultados/estadisticas_combinadas_por_poligono_10.csv'

# Directorio donde se guardará la imagen de salida
OUTPUT_DIR = 'D:/DANIELGONZ/Proyecto_SCP/resultados'

# Campos de identificación y las variables a analizar
ID_FIELD = 'id_pol'
CODE_FIELD = 'code_ue' 
FEATURES_TO_ANALYZE = ['R_Mean', 'G_Mean', 'B_Mean'] 


# === 2 FUNCIONES PRINCIPALES ===

#2.1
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
Función de lectura y limpieza de los datos de entrada.

Propósito:
    - Cargar el archivo CSV de entrada.
    - Eliminar filas con valores nulos (NaN) en las variables RGB Mean.
    - **No se realiza escalamiento** para mantener los valores originales de 0 a 255.

Args:
    Ninguno (usa las variables globales CSV_INPUT_PATH y FEATURES_TO_ANALYZE).

Return:
    pandas.DataFrame: DataFrame original limpio, listo para el ploteo (df_clean).
"""
def load_and_prepare_data():
    print("1. Cargando y preparando datos...")
    try:
        df = pd.read_csv(CSV_INPUT_PATH)
    except FileNotFoundError:
        raise FileNotFoundError(f"Archivo no encontrado en la ruta: {CSV_INPUT_PATH}")
    
    if not all(feature in df.columns for feature in FEATURES_TO_ANALYZE):
        raise ValueError("El CSV de entrada debe contener las columnas: R_Mean, G_Mean, B_Mean.")
        
    # Eliminar filas con valores nulos (NaN) en las variables de interés
    df_clean = df.dropna(subset=FEATURES_TO_ANALYZE + [CODE_FIELD]).copy()
    
    # Asegurar que CODE_FIELD es string para que Plotly y Matplotlib lo traten como categoría
    df_clean[CODE_FIELD] = df_clean[CODE_FIELD].astype(str)

    print(f"   -> {len(df_clean)} muestras preparadas para visualización.")
    
    return df_clean 


#2.3
"""
Función para generar una visualización 3D interactiva del espacio de color RGB.

Propósito:
    - Usar Plotly para crear un gráfico 3D interactivo con los ejes originales R, G y B.
    - Colorear los puntos por el campo 'code_ue' y exportar el gráfico como HTML.

Args:
    df_data (pandas.DataFrame): DataFrame limpio que contiene las columnas RGB Mean y code_ue.

Return:
    str: Ruta absoluta del archivo HTML creado.
"""
def plot_data_3d_interactive(df_data):
    print("2.1 Generando visualización 3D interactiva (HTML)...")
    
    # Crear el gráfico 3D interactivo
    fig = px.scatter_3d(
        df_data, 
        x='R_Mean', 
        y='G_Mean', 
        z='B_Mean',
        color=CODE_FIELD,        # Colorear por code_ue (categoría)
        opacity=0.8,
        title=f'Dispersión 3D del Espacio de Color RGB (Coloreado por {CODE_FIELD})',
        labels={
            'R_Mean': 'Rojo Media (0-255)',
            'G_Mean': 'Verde Media (0-255)',
            'B_Mean': 'Azul Media (0-255)',
            CODE_FIELD: f'{CODE_FIELD} (Categoría)'
        },
        # Información que se muestra al pasar el ratón (hover)
        hover_data={
            ID_FIELD: True,
            CODE_FIELD: True,
            'R_Mean': ':.0f', 
            'G_Mean': ':.0f',
            'B_Mean': ':.0f'
        }
    )

    fig.update_layout(margin=dict(l=0, r=0, b=0, t=40))

    # Guardar la imagen interactiva en HTML
    output_path = get_unique_filename('rgb_dispersion_3d_interactivo', OUTPUT_DIR, extension='.html')
    fig.write_html(output_path)
    
    print(f"   ✅ Visualización 3D Interactiva guardada en: {output_path}")
    return output_path


#2.4
"""
Función para generar una visualización 2D estática de los resultados de RGB.

Propósito:
    - Crear un gráfico de dispersión estático (PNG) usando R_Mean y G_Mean como ejes.
    - Colorear los puntos por el campo 'code_ue' para una inspección rápida.
    - Exportar el gráfico a un archivo PNG.

Args:
    df_data (pandas.DataFrame): DataFrame limpio que contiene las columnas RGB Mean y code_ue.

Return:
    str: Ruta absoluta del archivo PNG creado.
"""
def plot_data_2d_static(df_data):
    print("2.2 Generando visualización 2D estática (PNG)...")
    
    plt.figure(figsize=(12, 10))
    
    # Se usa 'cat.codes' para convertir las categorías (code_ue) a números enteros 
    # y así poder usar un mapa de color ('cmap')
    scatter = plt.scatter(
        df_data['R_Mean'], 
        df_data['G_Mean'], 
        c=df_data[CODE_FIELD].astype('category').cat.codes, 
        cmap='Spectral', # Mapa de color que ofrece muchos colores distintos
        s=80, 
        alpha=0.7,
        edgecolors='black', 
        linewidths=0.5
    )
    
    plt.xlabel('Rojo Media (0-255)', fontsize=14)
    plt.ylabel('Verde Media (0-255)', fontsize=14)
    plt.title(f'Dispersión 2D del Espacio de Color (Coloreado por {CODE_FIELD})', fontsize=16)

    # Añadir leyenda de code_ue
    legend1 = plt.legend(*scatter.legend_elements(), 
                         title=CODE_FIELD, 
                         loc="best", 
                         bbox_to_anchor=(1.05, 1))
    plt.gca().add_artist(legend1)
    
    plt.grid(True, linestyle='--', alpha=0.6)
    
    # Guardar la imagen PNG
    output_path = get_unique_filename('rgb_dispersion_2d_code_ue', OUTPUT_DIR, extension='.png')
    plt.savefig(output_path, bbox_inches='tight') 
    plt.close()

    print(f"   ✅ Visualización 2D Estática guardada en: {output_path}")
    return output_path


# FINAL DE METODOS
#=============================================================================================================


# === 3 PRINCIPAL (MAIN) ===
"""
Función principal que orquesta el flujo de trabajo de la visualización del espacio de color RGB.

Propósito:
    - Crear el directorio de salida si no existe.
    - Llamar a las funciones de carga de datos y generación de visualizaciones (3D interactiva y 2D estática).

Args:
    Ninguno (usa las variables globales de configuración).

Return:
    None. Imprime el resultado final y las rutas de los archivos.
"""
def main():
    print("=== INICIO DEL PROCESO DE VISUALIZACIÓN DEL ESPACIO RGB ===")

    try:
        os.makedirs(OUTPUT_DIR, exist_ok=True)
        
        # 1. Cargar y preparar
        df_data = load_and_prepare_data()

        # 2. Generar Visualizaciones
        html_path = plot_data_3d_interactive(df_data)
        png_path = plot_data_2d_static(df_data)
        
        print("\n=== PROCESO COMPLETADO EXITOSAMENTE ===")
        print(f"Rutas de salida:")
        print(f" - Gráfico 3D Interactivo: {html_path}")
        print(f" - Gráfico 2D Estático: {png_path}")

    except Exception as e:
        print(f"\n ERROR CRÍTICO: {e}")
        

# === 4 EJECUCIÓN DEL SCRIPT: AUTOLLAMADA DEL SCRIPT ===
if __name__ == "__main__":
    main()
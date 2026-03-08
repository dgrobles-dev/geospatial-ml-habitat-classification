import os
from pathlib import Path


# =========================================================
# RUTAS DE ENTRADA Y SALIDA
# =========================================================

# Ruta base del proyecto (Root, donde está este archivo config.py)
BASE_PROJECT_DIR = os.path.dirname(os.path.abspath(__file__)) 


# -----------------
#  RUTAS DE ENTRADA DATOS
# -----------------

# Directorio base para todos los datos de entrada y salida
DATA_DIR = os.path.join(BASE_PROJECT_DIR, 'Data') 

# [2] Ráster de entrada (Archivos completos de las PNOAs)
RASTER_INPUT_FILENAME = 'ponga_79.tiff' # Nombre del archivo a clasificar
RASTER_DIR = os.path.join(DATA_DIR, 'Raster') # Directorio de búsqueda de .tif para pnoa_final
RASTER_INPUT_PATH = os.path.join(RASTER_DIR, RASTER_INPUT_FILENAME) 

# [3] Vector de entrenamiento:
VECTOR_PATH = os.path.join(DATA_DIR, 'Vectorial', 'HIC_PON_100.shp') 


# -----------------------------------------------------------------
#  RUTAS DE SALIDA RESULTADOS PARCIALES Y FINALES (AHORA EN DATA/RESULTS)
# -----------------------------------------------------------------

# Directorio de Salida Principal: Creado automáticamente si no existe.
# ¡CAMBIO AQUÍ! Ahora apunta a 'Data/Results'
OUTPUT_DIR_ROOT = os.path.join(DATA_DIR, 'Results') 

# Subdirectorio de Salida Único para esta ejecución
OUTPUT_DIR = os.path.join(OUTPUT_DIR_ROOT, 'pruebas_xgb') 

# [1] CSV de polígonos 
TRAINING_CSV_NAME = 'estadisticas_combinadas_por_poligono_1.csv' # Corregido al último archivo generado
# ¡CAMBIO AQUÍ! La ruta de entrada del CSV ahora usa el nuevo OUTPUT_DIR
CSV_INPUT_PATH = os.path.join(OUTPUT_DIR, TRAINING_CSV_NAME) 

# Rutas de Salida Derivadas con nomenclatura comun (NO CAMBIAR ESTOS NOMBRES)
RASTER_OUTPUT_PATH_CROP = os.path.join(OUTPUT_DIR, 'XGB_Clasificacion_Funcional_Auto_CROPPED_Tiled.tif')
SHAPEFILE_OUTPUT_PATH_INTERMEDIATE = os.path.join(OUTPUT_DIR, 'XGB_Grupos_Funcionales_CROPPED_INTERMEDIATE.shp')
SHAPEFILE_FINAL_OUTPUT_PATH = os.path.join(OUTPUT_DIR, 'XGB_Grupos_Funcionales_CROPPED_CLEANED.shp')
MODEL_SAVE_PATH = os.path.join(OUTPUT_DIR, 'model_xgboost.pkl') 


# =========================================================
#  PARAMETROS DE PROCESAMIENTO
# =========================================================

ID_FIELD = 'id_pol'
CODE_FIELD = 'code_ue'
FUNCTIONAL_CLASS_FIELD = 'fclass' 
DEFAULT_CLASS = 0 

# Modo de ejecucion, tamaño de pnoa a muestrear
RUN_AS_CROP_TEST = True
TILE_SIZE = 512
CROP_WIDTH = 4000
CROP_HEIGHT = 4000

# PARAMETROS NECESARIOS PARA EL CALCULO DE ESTADÍSTICAS ZONALES
STATS_TO_CALC = ['min', 'max', 'mean', 'std', 'count'] # Estadísticas a calcular
ALL_TOUCHED = True 
GEOMETRY_BUFFER = -10.0 

# Parametros de Post-Procesamiento 
CLEANUP_THRESHOLD_SQM = 10.0 
CONFIDENCE_THRESHOLD = 0.55 
MAJORITY_FILTER_SIZE = 7 
SLIDING_STD_SIZE = 10 
PIXEL_AREA_THRESHOLD = 50 

# Caracteristicas y Muestreo minimo para considerar clase
MEAN_FEATURES = ['R_Mean', 'G_Mean', 'B_Mean']

# --> 🌟 ¡AÑADIDO AQUÍ PARA SOLUCIONAR EL ERROR DE CLASIFICACIÓN! 🌟 <--
STD_FEATURES = ['R_Std', 'G_Std', 'B_Std'] 

INDICES_TO_CALCULATE = ['ExG', 'Saturation', 'Brightness', 'ExGR', 'VARI', 'NDI']
MIN_SAMPLES_THRESHOLD = 5 

# Hiperparámetros del XGBoost
XGB_PARAMS = {
 'n_estimators': 300,
 'max_depth': 8,
 'learning_rate': 0.05,
 'objective': 'multi:softprob', 
 'eval_metric': 'mlogloss',
 'random_state': 42
}

# Mapeo de grupos funcionales HICs POR SU PREFIJO
PREFIX_TO_FUNCTIONAL_GROUP = {
 '3': 3, # Turberas/Pantanos
 '4': 4, # Matorrales
 '6': 6, # Prados/Pastizales
 '7': 7, # Matorrales/Bosquetes
 '8': 8, # Hábitats Rocosos
 '9': 9, # Bosques
}
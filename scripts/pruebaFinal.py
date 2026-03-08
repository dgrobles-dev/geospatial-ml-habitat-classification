import pandas as pd
import numpy as np
from xgboost import XGBClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.utils.class_weight import compute_sample_weight
from sklearn.metrics import accuracy_score
import rasterio
from rasterio.windows import Window
from rasterio.transform import from_bounds
import rasterio.features
import fiona
import os
import sys
import time
import warnings
import geopandas as gpd
from shapely.geometry import Polygon, MultiPolygon
from scipy.ndimage import uniform_filter 
from scipy.ndimage import median_filter 
from tqdm import tqdm 

# Añadir la carpeta raíz del proyecto al PATH para importar config
# Esto permite que el script en la subcarpeta 'Scripts' encuentre 'config.py'
current_script_path = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.dirname(current_script_path) 
sys.path.append(project_root)
import config
from pnoa_final import run_pnoafinal 



# Ignorar advertencias de GeoPandas
warnings.filterwarnings('ignore', 'GeoSeries.isna', UserWarning)
warnings.filterwarnings('ignore', 'The CRS is of type geographic', UserWarning)

sys.setrecursionlimit(2000)


# === 1. CONFIGURACIÓN Y MAPPING (Se usan las variables de config) ===

# Rutas de Entrada y Salida
CSV_INPUT_PATH = config.CSV_INPUT_PATH
RASTER_INPUT_PATH = config.RASTER_INPUT_PATH
OUTPUT_DIR = config.OUTPUT_DIR

# --- PARÁMETROS DE EJECUCIÓN ---
RUN_AS_CROP_TEST = config.RUN_AS_CROP_TEST
TILE_SIZE = config.TILE_SIZE
CROP_WIDTH = config.CROP_WIDTH
CROP_HEIGHT = config.CROP_HEIGHT

# Rutas de Salida Específicas
RASTER_OUTPUT_PATH_CROP = config.RASTER_OUTPUT_PATH_CROP
SHAPEFILE_OUTPUT_PATH_INTERMEDIATE = config.SHAPEFILE_OUTPUT_PATH_INTERMEDIATE
SHAPEFILE_FINAL_OUTPUT_PATH = config.SHAPEFILE_FINAL_OUTPUT_PATH

# --- PARÁMETROS DE POST-PROCESAMIENTO ---
CLEANUP_THRESHOLD_SQM = config.CLEANUP_THRESHOLD_SQM
CONFIDENCE_THRESHOLD = config.CONFIDENCE_THRESHOLD
MAJORITY_FILTER_SIZE = config.MAJORITY_FILTER_SIZE
SLIDING_STD_SIZE = config.SLIDING_STD_SIZE
PIXEL_AREA_THRESHOLD = config.PIXEL_AREA_THRESHOLD

# --- NOMBRES DE CAMPOS ---
ID_FIELD = config.ID_FIELD
CODE_FIELD = config.CODE_FIELD
FUNCTIONAL_CLASS_FIELD = config.FUNCTIONAL_CLASS_FIELD

# --- CARACTERÍSTICAS Y MODELO ---
MEAN_FEATURES = config.MEAN_FEATURES
STD_FEATURES = ['R_Std', 'G_Std', 'B_Std'] 
INDICES_TO_CALCULATE = config.INDICES_TO_CALCULATE
MIN_SAMPLES_THRESHOLD = config.MIN_SAMPLES_THRESHOLD
XGB_PARAMS = config.XGB_PARAMS

# --- CLASES Y MAPEADO ---
DEFAULT_CLASS = config.DEFAULT_CLASS
PREFIX_TO_FUNCTIONAL_GROUP = config.PREFIX_TO_FUNCTIONAL_GROUP


# === 2. FUNCIONES DE INGENIERÍA DE CARACTERÍSTICAS ===

def fast_sliding_std(image, size=SLIDING_STD_SIZE):
    """Calcula la desviación típica local (textura) de forma rápida."""
    c1 = uniform_filter(image.astype(np.float32), size, mode='reflect')
    c2 = uniform_filter(image.astype(np.float32)**2, size, mode='reflect')
    val = c2 - c1**2 
    val[val < 0] = 0
    return np.sqrt(val)

def calculate_indices(df):
    """Calcula los SEIS índices espectrales."""
    R = df['R_Mean']
    G = df['G_Mean']
    B = df['B_Mean']
    
    sum_rgb = R + G + B
    sum_rgb_safe = np.where(sum_rgb == 0, 1e-6, sum_rgb) 

    df['ExG'] = 2 * G - R - B
    df['Saturation'] = 1 - (3 * np.minimum.reduce([R, G, B]) / sum_rgb_safe)
    df['Brightness'] = sum_rgb / 3
    ex_red = 1.4 * R - G
    df['ExGR'] = df['ExG'] - ex_red
    
    denominator_vari = G + R - B
    df['VARI'] = np.where(denominator_vari != 0, (G - R) / denominator_vari, 0)
    
    denominator_ndi = G + R
    df['NDI'] = np.where(denominator_ndi != 0, (G - R) / denominator_ndi, 0)

    return df

# === 3. FUNCIONES DE ENTRENAMIENTO Y PREDICCIÓN ===

def load_prepare_train_model():
    """Carga, prepara los datos de polígonos, CALCULA LOS ÍNDICES y entrena el modelo XGBoost."""

    # ⚠️ AHORA USA LA RUTA GLOBAL DE CONFIGURACIÓN (que se actualizará en run_clasificador)
    df = pd.read_csv(config.CSV_INPUT_PATH) 

    # 1. Determinar qué características se pueden entrenar
    stats_features_to_use = [f for f in MEAN_FEATURES if f in df.columns]
    std_features_available = [f for f in STD_FEATURES if f in df.columns]

    if std_features_available:
        stats_features_to_use.extend(std_features_available)
        has_std_training_data = True
        print(f"  -> ✅ Textura (Std Dev) detectada en CSV. Tamaño de ventana: {SLIDING_STD_SIZE}x{SLIDING_STD_SIZE}. Incluida en el entrenamiento.")
    else:
        has_std_training_data = False
        print("  -> ⚠️ Textura (Std Dev) NO encontrada en el CSV. Usando solo las Medias RGB.")
    
    final_features_list = stats_features_to_use + INDICES_TO_CALCULATE
    required_stats_csv = stats_features_to_use + [CODE_FIELD]
    
    # 2. Carga, limpieza y filtrado inicial (solo con columnas del CSV)
    df_clean = df.dropna(subset=required_stats_csv).copy()
    
    # Calcular los índices para el conjunto de entrenamiento (AÑADE LAS COLUMNAS FALTANTES)
    df_clean = calculate_indices(df_clean)
    
    required_stats_all = required_stats_csv + INDICES_TO_CALCULATE
    df_clean = df_clean.dropna(subset=required_stats_all).copy() 
    
    # Filtrar solo HIC válidos (cuyo prefijo está en el mapeo)
    df_hic_only = df_clean[df_clean[CODE_FIELD].astype(str).str[0].isin(PREFIX_TO_FUNCTIONAL_GROUP.keys())].copy()
    
    df_hic_only[CODE_FIELD] = df_hic_only[CODE_FIELD].astype(str)

    # Filtrado por número mínimo de muestras
    counts = df_hic_only[CODE_FIELD].value_counts()
    valid_codes = counts[counts >= MIN_SAMPLES_THRESHOLD].index
    df_final = df_hic_only[df_hic_only[CODE_FIELD].isin(valid_codes)].copy()

    print(f"1. ⚙️ Entrenamiento XGBoost: {len(valid_codes)} clases validadas (HIC > {MIN_SAMPLES_THRESHOLD} muestras).")
    print(f"  -> El modelo se entrenará con {len(final_features_list)} características: {', '.join(final_features_list)}")

    X = df_final[final_features_list].values
    y = df_final[CODE_FIELD].values

    # Escalado de Datos
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X) 

    # División Train/Test (Para obtener métricas)
    X_train, X_test, y_train, y_test = train_test_split(
        X_scaled, y, test_size=0.3, stratify=y, random_state=42
    )

    # Ponderación de Muestras (CLAVE para clases pequeñas)
    sample_weights = compute_sample_weight(class_weight='balanced', y=y_train)

    # Mapeo de etiquetas string a enteros (Requisito de XGBoost)
    unique_labels = np.unique(y_train)
    label_mapping = {label: i for i, label in enumerate(unique_labels)}
    y_train_encoded = np.array([label_mapping[label] for label in y_train])

    # Entrenamiento
    xgb_model = XGBClassifier(
        n_jobs=-1,
        num_class=len(unique_labels),
        **XGB_PARAMS
    )
    xgb_model.fit(X_train, y_train_encoded, sample_weight=sample_weights)

    # Evaluación
    y_test_valid = y_test[np.isin(y_test, unique_labels)]
    y_pred_encoded = xgb_model.predict(X_test[np.isin(y_test, unique_labels)]) 
    reverse_mapping = {i: label for label, i in label_mapping.items()}
    y_pred = np.array([reverse_mapping.get(i, str(DEFAULT_CLASS)) for i in y_pred_encoded])

    acc = accuracy_score(y_test_valid, y_pred)
    print(f"  -> ✅ XGBoost Precisión en Test Set (HIC {len(unique_labels)} Clases): {acc*100:.2f}%")

    return xgb_model, scaler, reverse_mapping, has_std_training_data, final_features_list

# === 4. FUNCIONES AUXILIARES DE RECLASIFICACIÓN Y RÁSTER ===

def get_functional_class(hic_code):
    """Obtiene el grupo funcional basándose en el primer dígito del código HIC."""
    if not isinstance(hic_code, str) or not hic_code:
        return DEFAULT_CLASS
    first_digit = hic_code[0]
    return PREFIX_TO_FUNCTIONAL_GROUP.get(first_digit, DEFAULT_CLASS)

def _get_functional_map(hic_array):
    """Aplica el mapeo basado en el primer dígito del HIC a la matriz de predicción."""
    vectorized_map = np.vectorize(get_functional_class)
    functional_map = vectorized_map(hic_array)
    return functional_map.astype(np.uint8)

def find_data_start_point(raster_path, crop_width, crop_height, tile_size=512):
    """Busca la posición (col_off, row_off) más cercana al centro del GeoTIFF con datos."""
    print("  -> Buscando el punto inicial con datos (no-cero) en el ráster...")
    try:
        with rasterio.open(raster_path) as src:
            
            # Lógica de búsqueda de centro más segura
            num_samples = 10
            max_col_start = max(0, src.width - tile_size)
            max_row_start = max(0, src.height - tile_size)
            
            search_range_cols = np.unique(np.clip(np.linspace(0, max_col_start, num=num_samples, dtype=int), 0, max_col_start))
            search_range_rows = np.unique(np.clip(np.linspace(0, max_row_start, num=num_samples, dtype=int), 0, max_row_start))
            
            center_col = src.width // 2
            center_row = src.height // 2

            best_col_off = -1
            min_distance = float('inf')

            for r in search_range_rows:
                for c in search_range_cols:
                    window = Window(c, r, tile_size, tile_size)
                    # Solo es necesario leer una banda para comprobar la existencia de datos
                    bands_data = src.read(1, window=window) 

                    if bands_data.size > 0 and np.max(bands_data) > 0:
                        tile_center_c = c + tile_size // 2
                        tile_center_r = r + tile_size // 2
                        distance = np.sqrt(
                            (tile_center_c - center_col)**2 + (tile_center_r - center_row)**2
                        )

                        if distance < min_distance:
                            min_distance = distance
                            col_start = tile_center_c - crop_width // 2
                            row_start = tile_center_r - crop_height // 2

                            best_col_off = max(0, min(src.width - crop_width, col_start))
                            best_row_off = max(0, min(src.height - crop_height, row_start))

            if best_col_off != -1:
                print("  -> ✅ Datos encontrados y centrado alrededor del punto de datos más cercano al centro.")
                return best_col_off, best_row_off
            else:
                default_col = max(0, min(src.width - crop_width, src.width // 2 - crop_width // 2))
                default_row = max(0, min(src.height - crop_height, src.height // 2 - crop_height // 2))
                print("  -> ⚠️ ADVERTENCIA: No se encontraron datos. Usando el centro geométrico por defecto.")
                return default_col, default_row

    except Exception as e:
        print(f"❌ ERROR buscando el punto inicial de datos: {e}")
        return None, None
        
def apply_majority_filter(image, size):
    """
    Aplica un filtro de mediana robusto a una matriz (limpieza de ruido en el ráster).
    """
    print(f"  -> Aplicando filtro de mediana robusto ({size}x{size}) para reducir el ruido fino (Ruido Salt & Pepper)...")
    
    # Aplicar el filtro de mediana (más robusto que el de mayoría pura)
    filtered_image = median_filter(image, size=size)

    return filtered_image.astype(np.uint8)

def sieve_filter_raster(image, threshold, nodata):
    """
    Aplica un filtro de área conectada (Sieve) para eliminar pequeñas manchas de píxeles.
    """
    print(f"  -> Aplicando filtro Sieve (Área conectada) para eliminar manchas < {threshold} píxeles...")
    
    # 1. Crear la máscara: True para los píxeles con datos (diferentes de nodata/DEFAULT_CLASS)
    mask = image != nodata

    # 2. Aplicar sieve, pasando la máscara para ignorar los píxeles de valor 0.
    sieved_image = rasterio.features.sieve(
        source=image,
        size=threshold,
        connectivity=4, # Conectividad de 4 (vecinos ortogonales)
        out=np.zeros_like(image), # Array de salida donde se almacenará el resultado
        mask=mask # Usamos mask en lugar de nodata
    )
    
    return sieved_image.astype(np.uint8)


# === 5. FUNCIÓN DE CLASIFICACIÓN CON FILTRO DE CONFIANZA ===

def classify_and_map_raster_crop(model, scaler, mapping, has_std_texture, feature_order):
    """
    Procesa una zona de prueba (CROP) del GeoTIFF usando Tiling y guarda el GeoTIFF de salida.
    Implementa el filtro de CONFIANZA, el filtro de Mediana (Ruido) y el nuevo Filtro Sieve.
    """
    print("2. 🏞️ Iniciando clasificación a nivel de píxel del GeoTIFF (Modo CROP TILING de prueba)...")

    # 0. Encontrar las coordenadas de inicio con datos reales
    input_start_col, input_start_row = find_data_start_point(
        RASTER_INPUT_PATH, CROP_WIDTH, CROP_HEIGHT, TILE_SIZE
    )

    if input_start_col is None:
        print("❌ ERROR CRÍTICO: No se encontró ninguna zona de inicio válida en el GeoTIFF.") 
        return False

    try:
        with rasterio.open(RASTER_INPUT_PATH) as src:
            
            crop_width = CROP_WIDTH
            crop_height = CROP_HEIGHT
            crop_window_base = Window(input_start_col, input_start_row, crop_width, crop_height)
            crop_bounds_tuple = src.window_bounds(crop_window_base)
            west, south, east, north = crop_bounds_tuple
            crop_transform = from_bounds(west, south, east, north, width=crop_width, height=crop_height)

            out_meta = src.meta.copy()
            out_meta.update({
                "driver": "GTiff", "count": 1, "dtype": rasterio.uint8, "nodata": DEFAULT_CLASS,
                "width": crop_width, "height": crop_height, "transform": crop_transform,
                "crs": src.crs, "compress": 'lzw'
            })

            num_cols = (crop_width + TILE_SIZE - 1) // TILE_SIZE
            num_rows = (crop_height + TILE_SIZE - 1) // TILE_SIZE
            total_tiles = num_cols * num_rows
            tile_count = 0
            total_classified_pixels = 0 

            print(f"3. 🧩 Procesando la zona de prueba ({crop_width}x{crop_height}) en bloques de {TILE_SIZE}x{TILE_SIZE}...")
            print(f"4. 🔄 Aplicando Reclasificación HIC a Grupos Funcionales con Confianza >= {CONFIDENCE_THRESHOLD*100:.0f}%...")
            
            temp_classified_map = np.full((crop_height, crop_width), DEFAULT_CLASS, dtype=np.uint8)

            # --- 4.1. CLASIFICACIÓN PÍXEL A PÍXEL (Por Tiles) ---
            
            for i in range(num_rows):
                for j in range(num_cols):
                    tile_count += 1
                    
                    read_col_off = input_start_col + j * TILE_SIZE
                    read_row_off = input_start_row + i * TILE_SIZE
                    tile_width = min(TILE_SIZE, crop_width - j * TILE_SIZE)
                    tile_height = min(TILE_SIZE, crop_height - i * TILE_SIZE)
                    
                    read_window = Window(read_col_off, read_row_off, tile_width, tile_height)
                    
                    # Lectura de datos RGB del ráster de entrada
                    bands_data = src.read(range(1, 4), window=read_window)

                    if bands_data.size == 0 or bands_data.shape[0] < 3 or np.max(bands_data) == 0:
                        predicted_map = np.full((tile_height, tile_width), DEFAULT_CLASS, dtype=np.uint8)
                    else:
                        R_band, G_band, B_band = bands_data[0], bands_data[1], bands_data[2]
                        
                        # Preparación de las características
                        pixel_features_data = {
                            'R_Mean': R_band.ravel().astype(np.float32),
                            'G_Mean': G_band.ravel().astype(np.float32),
                            'B_Mean': B_band.ravel().astype(np.float32)
                        }
                        
                        if has_std_texture:
                            # Cálculo de textura con la nueva ventana de 5x5
                            pixel_features_data['R_Std'] = fast_sliding_std(R_band, size=SLIDING_STD_SIZE).ravel()
                            pixel_features_data['G_Std'] = fast_sliding_std(G_band, size=SLIDING_STD_SIZE).ravel()
                            pixel_features_data['B_Std'] = fast_sliding_std(B_band, size=SLIDING_STD_SIZE).ravel()

                        df_pixels = pd.DataFrame(pixel_features_data)
                        df_processed = calculate_indices(df_pixels.copy()) 

                        # Predicción
                        X_pixels = df_processed[feature_order].values
                        X_pixels_scaled = scaler.transform(X_pixels)

                        y_pred_probs = model.predict_proba(X_pixels_scaled)
                        max_probs = np.max(y_pred_probs, axis=1)
                        best_class_indices = np.argmax(y_pred_probs, axis=1)
                        y_pred_hic = np.array([mapping[i] for i in best_class_indices])
                        
                        # Mapeo a Grupos Funcionales y Filtro de Confianza
                        functional_map_flat = _get_functional_map(y_pred_hic)
                        
                        predicted_map_flat = np.where(
                            max_probs >= CONFIDENCE_THRESHOLD,
                            functional_map_flat,
                            DEFAULT_CLASS
                        )
                        
                        predicted_map = predicted_map_flat.reshape(tile_height, tile_width).astype(np.uint8)
                        total_classified_pixels += np.sum(predicted_map != DEFAULT_CLASS)


                    # Guardar el resultado en la matriz temporal
                    temp_classified_map[i * TILE_SIZE: i * TILE_SIZE + tile_height,
                                         j * TILE_SIZE: j * TILE_SIZE + tile_width] = predicted_map


                    percent = (tile_count / total_tiles) * 100
                    # Progreso de clasificación
                    print(f"  -> Progreso Clasificación: {percent:.2f}% completado [{tile_count}/{total_tiles}]", end='\r', flush=True)

            print(f"  -> Progreso Clasificación: 100.00% completado [{total_tiles}/{total_tiles}] [FIN]")
            print(f"  -> Píxeles clasificados iniciales (Confianza >= {CONFIDENCE_THRESHOLD*100:.0f}%): {total_classified_pixels:,}")
            
            # --- 4.2. APLICACIÓN DEL FILTRO DE MEDIANA (Ruido) ---
            
            if MAJORITY_FILTER_SIZE > 1:
                final_map_after_median = apply_majority_filter(temp_classified_map, MAJORITY_FILTER_SIZE)
            else:
                final_map_after_median = temp_classified_map
                
            # --- 4.3. NUEVO FILTRO SIEVE (Eliminación de Manchas Pequeñas) ---
            
            if PIXEL_AREA_THRESHOLD > 0:
                final_filtered_map = sieve_filter_raster(
                    final_map_after_median, 
                    PIXEL_AREA_THRESHOLD, 
                    DEFAULT_CLASS
                )
            else:
                final_filtered_map = final_map_after_median
            
            # --- 4.4. ESCRITURA FINAL DEL RÁSTER ---

            print("  -> Escribiendo GeoTIFF filtrado...")
            with rasterio.open(RASTER_OUTPUT_PATH_CROP, "w", **out_meta) as dest:
                dest.write(final_filtered_map, 1)

            print("\n=== 🏆 CLASIFICACIÓN Y GENERACIÓN DE GEOTIFF COMPLETADA (CROP TILING + FILTRO) ===")
            print(f"5. 💾 GeoTIFF clasificado/filtrado de la ZONA DE PRUEBA guardado en: {RASTER_OUTPUT_PATH_CROP}") 
            
            # 6. Vectorización y Limpieza
            vectorize_and_save_shapefile(RASTER_OUTPUT_PATH_CROP, SHAPEFILE_OUTPUT_PATH_INTERMEDIATE)
            
            # 7. Disolución y Limpieza de polígonos pequeños (Vectorial)
            clean_shapefile_post_processing(
                SHAPEFILE_OUTPUT_PATH_INTERMEDIATE, 
                CLEANUP_THRESHOLD_SQM, 
                SHAPEFILE_FINAL_OUTPUT_PATH
            )
            
            return True # Retorno de éxito

    except Exception as e:
        print(f"\n❌ ERROR CRÍTICO durante el procesamiento del GeoTIFF (CROP TILING): {e}")
        import traceback
        traceback.print_exc()
        return False # Retorno de fallo


# === 6. FUNCIÓN DE VECTORIZACIÓN Y FUNCIÓN DE LIMPIEZA ===

def vectorize_and_save_shapefile(raster_input_path, shapefile_output_path):
    """
    Lee el GeoTIFF clasificado y lo vectoriza a un Shapefile (.shp),
    excluyendo la clase NoData (0). Esta es la salida INTERMEDIA.
    """
    print("\n6. 🗺️ Iniciando Vectorización del GeoTIFF Clasificado (Salida Intermedia)...")
    try:
        # 1. Abrir el GeoTIFF clasificado
        with rasterio.open(raster_input_path) as src:
            image = src.read(1)
            # Mejorar robustez: Usar el nodata definido en el ráster o DEFAULT_CLASS
            nodata_value = src.nodata if src.nodata is not None else DEFAULT_CLASS 

            # Definir la máscara (solo píxeles que no son NoData)
            mask = image != nodata_value

            # 2. Generar geometrías a partir del ráster
            results = (
                {'properties': {FUNCTIONAL_CLASS_FIELD: int(v)}, 'geometry': s}
                for s, v in rasterio.features.shapes(
                    image, mask=mask, transform=src.transform
                )
            )

            # 3. Definir el esquema para el Shapefile (obligatorio para fiona)
            schema = {
                'geometry': 'Polygon',
                'properties': {
                    FUNCTIONAL_CLASS_FIELD: 'int:3'
                } 
            }
            
            # 4. Convertir el generador 'results' a una lista para filtrar e identificar las geometrías válidas
            features_list = []
            for feature in results:
                # Excluir la clase por defecto (NoData/0) del Shapefile
                if feature['properties'][FUNCTIONAL_CLASS_FIELD] != DEFAULT_CLASS:
                    features_list.append(feature)

            # 5. Escribir las geometrías en un nuevo Shapefile
            with fiona.open(
                shapefile_output_path,
                'w',
                driver='ESRI Shapefile',
                crs=src.crs, # Usar el CRS del GeoTIFF
                schema=schema
            ) as sink:
                if not features_list:
                    print("  -> ⚠️ ADVERTENCIA: El Shapefile intermedio está vacío (0 polígonos).")
                for feature in features_list:
                    sink.write(feature)

            print(
                f"  -> ✅ Vectorización completada. Shapefile intermedio en: {shapefile_output_path}"
            )

    except Exception as e:
        print(f"\n❌ ERROR CRÍTICO durante la Vectorización a Shapefile: {e}")
        import traceback
        traceback.print_exc()

def clean_shapefile_post_processing(filepath, area_threshold_sqm, output_filepath):
    """
    Carga el Shapefile intermedio, DISUELVE por clase, e identifica polígonos pequeños 
    por área y los fusiona con el polígono vecino más grande (misma clase).
    """
    print(
        f"\n7. 🧹 Iniciando Post-Procesamiento (Disolución + Limpieza de Polígonos < {area_threshold_sqm} m²)..."
    )
    start_time = time.time()

    if not os.path.exists(filepath):
        print(f"❌ ERROR: El archivo intermedio no existe en {filepath}. Limpieza omitida.")
        return

    try:
        gdf = gpd.read_file(filepath)
    except Exception as e:
        print(f"❌ ERROR al cargar el Shapefile intermedio para la limpieza: {e}")
        return

    if gdf.empty:
        print("  ADVERTENCIA: GeoDataFrame vacío. Limpieza omitida.")
        # Guardar archivo vacío para no romper el flujo
        if not os.path.exists(output_filepath):
             # Crear un GeoDataFrame vacío con el esquema correcto y guardarlo
            empty_schema = {'geometry': 'Polygon', 'properties': {FUNCTIONAL_CLASS_FIELD: 'int:3'}}
            with fiona.open(output_filepath, 'w', driver='ESRI Shapefile', crs=gdf.crs, schema=empty_schema) as sink:
                pass 
        return

    # Mejorar robustez: Proyección (asegurar corrección topológica y área)
    gdf['geometry'] = gdf.geometry.apply(lambda x: x.buffer(0.0))
    
    initial_polygons = len(gdf)
    print(f"  -> Polígonos iniciales antes de Disolver: {initial_polygons}")
    
    # === PASO CRÍTICO: DISOLVER POR CLASE ===
    print("  -> 🗺️ Disolviendo polígonos adyacentes por clase funcional ('fclass')...")
    
    unique_classes = gdf[FUNCTIONAL_CLASS_FIELD].unique()
    dissolved_parts = []
    
    # Usar tqdm para la barra de progreso
    for class_id in tqdm(unique_classes, 
                         desc="  -> Disolviendo por clase", 
                         unit="clase"):
        
        subset = gdf[gdf[FUNCTIONAL_CLASS_FIELD] == class_id]
        
        # Disolver la clase actual
        dissolved_class = subset.dissolve(by=FUNCTIONAL_CLASS_FIELD).reset_index()
        dissolved_parts.append(dissolved_class)

    # Recombinar todas las partes disueltas
    if dissolved_parts:
        gdf_dissolved = pd.concat(dissolved_parts, ignore_index=True)
        gdf = gdf_dissolved
    
    print(f"\n  -> Polígonos después de disolver: {len(gdf)}")
    # ===============================================
    
    gdf['area_sqm'] = gdf.geometry.area

    # 1. Identificar polígonos grandes y pequeños
    large_polygons_mask = gdf['area_sqm'] >= area_threshold_sqm
    small_polygons = gdf[~large_polygons_mask].copy()
    large_polygons = gdf[large_polygons_mask].copy()
    
    large_polygons = large_polygons.reset_index(drop=True).copy()
    
    total_small_polygons = len(small_polygons)
    print(
        f"  -> Polígonos pequeños a fusionar: {total_small_polygons}"
    )
    
    if total_small_polygons == 0:
        print("  -> No hay polígonos pequeños para fusionar.")
        final_gdf = large_polygons.drop(columns=['area_sqm'])
        final_gdf.to_file(output_filepath, driver='ESRI Shapefile')
        return

    merges_completed = 0
    # Mejorar robustez: Usar sindex en el GeoDataFrame de polígonos grandes
    sindex = large_polygons.sindex 

    # 3. Iterar sobre los polígonos pequeños para fusionarlos (CON BARRA DE PROGRESO)
    for _, small_poly in tqdm(small_polygons.iterrows(), 
                              total=total_small_polygons, 
                              desc="  -> Limpieza de Polígonos Pequeños", 
                              unit="polígono"):
        
        small_geom = small_poly.geometry
        small_class = small_poly[FUNCTIONAL_CLASS_FIELD]
        
        # Búsqueda de posibles vecinos grandes que se intersecten
        possible_neighbors_indices = list(
            sindex.intersection(small_geom.bounds)
        )

        if not possible_neighbors_indices:
            continue

        potential_neighbors = large_polygons.loc[possible_neighbors_indices]

        # Filtrar: 1) misma clase funcional, 2) intersección geométrica real (tocar o sobreponer)
        touching_neighbors = potential_neighbors[
            (potential_neighbors[FUNCTIONAL_CLASS_FIELD] == small_class) &
            (potential_neighbors.geometry.intersects(small_geom) | potential_neighbors.geometry.touches(small_geom))
        ].copy()

        if not touching_neighbors.empty:
            # Encontrar el vecino (ya disuelto) más grande de la misma clase
            largest_neighbor_index = touching_neighbors['area_sqm'].idxmax()

            large_geom_current = large_polygons.loc[largest_neighbor_index, 'geometry']
            
            merged_geometry = large_geom_current.union(small_geom)
            
            if isinstance(merged_geometry, MultiPolygon):
                # Si la unión resulta en multipolígonos
                largest_part = max(merged_geometry.geoms, key=lambda p: p.area)
                merged_geometry = largest_part

            large_polygons.loc[largest_neighbor_index, 'geometry'] = merged_geometry
            large_polygons.loc[largest_neighbor_index, 'area_sqm'] = merged_geometry.area 
            
            merges_completed += 1

    # 4. Crear el GeoDataFrame final y guardar
    final_gdf = large_polygons.drop(columns=['area_sqm'])
    
    # Mejorar robustez: Sobrescribir el CRS antes de guardar
    final_gdf.crs = gdf.crs
    final_gdf.to_file(output_filepath, driver='ESRI Shapefile')

    print(
        f"\n  -> Fusión completada. Total de polígonos pequeños absorbidos: {merges_completed}"
    )
    print(f"  -> Número final de polígonos: {len(final_gdf)}")
    print(f"  -> ✅ Shapefile FINAL LIMPIO guardado en: {output_filepath}")
    print(
        f"  -> Tiempo total de limpieza: {time.time() - start_time:.2f} segundos"
    )


# === 7. FUNCIÓN PRINCIPAL DE CLASIFICACIÓN (Ejecuta todo el Script 2) ===

def run_clasificador(csv_input_path):
    """
    Orquesta el entrenamiento, la clasificación y el post-procesamiento.
    Esta función asume la ruta del CSV del script pnoafinal.py.
    """
    
    # ⚠️ AJUSTE CRÍTICO DE LA RUTA DEL CSV DE ENTRADA
    config.CSV_INPUT_PATH = csv_input_path
    
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    
    mode = "CROP TILING" if RUN_AS_CROP_TEST else "FULL TILING"
    print(
        f"================================================================================"
    )
    print(
        f"INICIO DEL PROCESO: CLASIFICACIÓN CON XGBOOST (V16 - Confianza {CONFIDENCE_THRESHOLD*100:.0f}% - Filtro Mediana {MAJORITY_FILTER_SIZE}x{MAJORITY_FILTER_SIZE} - Sieve {PIXEL_AREA_THRESHOLD} píxeles - Modo {mode})"
    )
    print(f"RUTA DE SALIDA: {OUTPUT_DIR}")
    print(
        f"================================================================================"
    )

    if not os.path.exists(RASTER_INPUT_PATH):
        print(
            f"❌ ERROR: El archivo GeoTIFF de entrada no se encontró en la ruta: {RASTER_INPUT_PATH}"
        )
        return False
    elif not os.path.exists(config.CSV_INPUT_PATH): # Usamos la ruta actualizada de config
        print(
            f"❌ ERROR: El archivo CSV de entrenamiento no se encontró en la ruta: {config.CSV_INPUT_PATH}"
        )
        return False
    else:
        try:
            # 1. Entrenar el modelo
            xgb_model, scaler, mapping, has_std, feature_order = load_prepare_train_model()

            # 2. Clasificar y generar el GeoTIFF (Modo CROP TILING)
            # Esta función llama a su vez a vectorize_and_save_shapefile y clean_shapefile_post_processing
            classify_and_map_raster_crop(xgb_model, scaler, mapping, has_std, feature_order)

            print("\n✅ PROCESO FINALIZADO.")
            return True
        except Exception as e:
            print(f"\n❌ ERROR FATAL en el proceso principal: {e}")
            import traceback
            traceback.print_exc()
            return False

# === 8. FUNCIÓN ORQUESTADORA (Llama al Script 1 y luego al Script 2) ===
def main():
    """
    Función orquestadora que encadena la ejecución de pnoafinal.py y pruebaFinal.py.
    """
    print("=========================================================")
    print("   INICIO DEL PROCESO UNIFICADO: Extracción + Clasificación")
    print("=========================================================")
    
    start_time = time.time()
    
    # 1. EJECUTA EL SCRIPT DE EXTRACCIÓN DE ESTADÍSTICAS (Script 1)
    csv_path = run_pnoafinal()
    
    # 2. Continúa con la clasificación solo si el Script 1 fue exitoso
    if csv_path:
        # 3. EJECUTA EL SCRIPT DE CLASIFICACIÓN Y LIMPIEZA (Script 2)
        success = run_clasificador(csv_path)
        
        if success:
            total_time = time.time() - start_time
            print("\n=========================================================")
            print(f"  ✅ PROCESO COMPLETO FINALIZADO en {total_time:.2f} segundos.")
            print("  Revise la carpeta de salida para los resultados finales.")
            print("=========================================================")
        else:
            print("\n❌ PROCESO DE CLASIFICACIÓN FALLIDO.")
    else:
        print("\n❌ EL PROCESO DE EXTRACCIÓN DE ESTADÍSTICAS FALLÓ. Ejecución detenida.")
        sys.exit(1)


# === EJECUCIÓN DEL SCRIPT: AHORA LLAMA A LA FUNCIÓN ORQUESTADORA ===
if __name__ == "__main__":
    main()
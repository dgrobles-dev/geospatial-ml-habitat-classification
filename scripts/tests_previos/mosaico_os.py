

import os
import glob
from osgeo import gdal

# --- 1. CONFIGURACIÓN DE RUTAS ---
PNOA_DIR = r"D:\DANIELGONZ\Proyecto_SCP\pnoa\ortofotos_ecw"   # Carpeta con tus .ecw
POLIGONO_PATH = r"D:\DANIELGONZ\Proyecto_SCP\Ponga\Ponga.shp"  # Polígono de Ponga
OUTPUT_DIR = r"D:\DANIELGONZ\Proyecto_SCP\resultados"           # Carpeta de salida
FINAL_RASTER_NAME = "Ponga_Recortado_FINAL.tif"                 # Nombre de salida

# --- 2. COMPROBACIONES INICIALES ---
if not os.path.exists(PNOA_DIR):
    raise FileNotFoundError(f" Carpeta no encontrada: {PNOA_DIR}")

if not os.path.exists(POLIGONO_PATH):
    raise FileNotFoundError(f" No se encontró el shapefile de Ponga: {POLIGONO_PATH}")

os.makedirs(OUTPUT_DIR, exist_ok=True)

# --- 3. BUSCAR ARCHIVOS ECW ---
print("🔍 Buscando ortofotos ECW...")
ecw_files = glob.glob(os.path.join(PNOA_DIR, "*.ecw"))

if not ecw_files:
    raise FileNotFoundError(" No se encontraron archivos .ecw en la carpeta especificada.")
else:
    print(f"✅ {len(ecw_files)} archivos encontrados:")
    for f in ecw_files:
        print("   -", os.path.basename(f))

# --- 4. CREAR MOSAICO VIRTUAL (VRT) ---
vrt_path = os.path.join(OUTPUT_DIR, "mosaico_temporal.vrt")
print("\n Creando mosaico virtual (esto puede tardar unos minutos)...")

vrt_options = gdal.BuildVRTOptions(resampleAlg='cubic', srcNodata=0, separate=True)
gdal.BuildVRT(vrt_path, ecw_files, options=vrt_options)

if not os.path.exists(vrt_path):
    raise RuntimeError(" Error al crear el mosaico virtual (.vrt)")

print("✅ Mosaico virtual creado correctamente.")

# --- 5. RECORTAR (CLIP) EL MOSAICO CON EL POLÍGONO ---
print("\n Recortando el mosaico con el polígono de Ponga (esto puede tardar bastante)...")

output_path = os.path.join(OUTPUT_DIR, FINAL_RASTER_NAME)

# Parámetros de compresión y optimización
warp_options = gdal.WarpOptions(
    cutlineDSName=POLIGONO_PATH,   # Polígono de corte
    cropToCutline=True,
    format='GTiff',
    srcNodata=0,
    dstNodata=-999,
    outputType=gdal.GDT_Float32,      # Para RGB (0-255)
    creationOptions=[
        "COMPRESS=LZW",            # Compresión sin pérdida (válida para SCP)
        "TILED=YES",               # Mejora rendimiento
        "BIGTIFF=YES"              # Permite archivos > 4GB
    ],
    multithread=True               # Usa varios núcleos si puede
)

# Proceso principal
result = gdal.Warp(output_path, vrt_path, options=warp_options)

if result is None:
    raise RuntimeError("❌ Error durante el recorte con gdal.Warp.")

print("\n✅ Recorte completado correctamente.")
print(f"Archivo final guardado en: {output_path}")

# --- 6. LIMPIEZA ---
try:
    if os.path.exists(vrt_path):
        os.remove(vrt_path)
        print("Archivo temporal VRT eliminado.")
except:
    print("No se pudo eliminar el archivo temporal.")

print("\n PROCESO FINALIZADO CON ÉXITO ")
print("El archivo .tif está listo para usarse con el plugin SCP en QGIS.")

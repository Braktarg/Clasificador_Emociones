"""
Script de configuración para el Clasificador de Emociones.
Descarga e instala todo lo necesario para ejecutar el proyecto.
"""

import os
import sys
import subprocess
import nltk

def instalar_dependencias():
    """Instala las dependencias del proyecto."""
    print("=" * 60)
    print(" INSTALANDO DEPENDENCIAS")
    print("=" * 60)
    
    try:
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-r", "requirements.txt"])
        print(" Dependencias instaladas correctamente")
        return True
    except subprocess.CalledProcessError as e:
        print(f" Error instalando dependencias: {e}")
        return False

def descargar_recursos_nltk():
    """Descarga los recursos necesarios de NLTK."""
    print("\n" + "=" * 60)
    print(" DESCARGANDO RECURSOS DE NLTK")
    print("=" * 60)
    
    recursos = ['punkt', 'stopwords', 'wordnet', 'omw-1.4']
    
    for recurso in recursos:
        try:
            print(f"   Descargando {recurso}...")
            nltk.download(recurso, quiet=True)
            print(f"    {recurso} descargado")
        except Exception as e:
            print(f"     Error descargando {recurso}: {e}")
    
    print("\n Recursos de NLTK listos")

def crear_directorios():
    """Crea los directorios necesarios."""
    print("\n" + "=" * 60)
    print(" CREANDO DIRECTORIOS")
    print("=" * 60)
    
    directorios = [
        'data/raw/imdb',
        'data/raw/twitter',
        'data/processed',
        'data/external',
        'models/saved_models',
        'notebooks'
    ]
    
    for directorio in directorios:
        os.makedirs(directorio, exist_ok=True)
        print(f"    {directorio}")
    
    print("\n Directorios creados")

def verificar_dataset_imdb():
    """Verifica si el dataset de IMDb está disponible."""
    print("\n" + "=" * 60)
    print(" VERIFICANDO DATASET IMDb")
    print("=" * 60)
    
    ruta_imdb = "data/raw/imdb/aclImdb"
    
    if os.path.exists(ruta_imdb):
        # Contar archivos
        import glob
        archivos_train_pos = glob.glob(os.path.join(ruta_imdb, "train/pos/*.txt"))
        archivos_train_neg = glob.glob(os.path.join(ruta_imdb, "train/neg/*.txt"))
        
        if archivos_train_pos and archivos_train_neg:
            print(f"    Dataset IMDb encontrado")
            print(f"    Archivos de entrenamiento: {len(archivos_train_pos) + len(archivos_train_neg)}")
            return True
    
    print("     Dataset IMDb no encontrado")
    print("    Ejecuta: python download_datasets.py")
    return False

def main():
    """Función principal de configuración."""
    print("\n" + "=" * 60)
    print(" CONFIGURACIÓN DEL PROYECTO - CLASIFICADOR DE EMOCIONES")
    print("=" * 60)
    
    # Cambiar al directorio del proyecto si es necesario
    script_dir = os.path.dirname(os.path.abspath(__file__))
    os.chdir(script_dir)
    
    # 1. Crear directorios
    crear_directorios()
    
    # 2. Instalar dependencias
    print("\n ¿Deseas instalar las dependencias? (S/n): ", end="")
    respuesta = input().strip().lower()
    if respuesta != 'n':
        if not instalar_dependencias():
            print("\n  Algunas dependencias no se instalaron correctamente")
            print("   Puedes instalarlas manualmente con: pip install -r requirements.txt")
    
    # 3. Descargar recursos NLTK
    print("\n ¿Deseas descargar los recursos de NLTK? (S/n): ", end="")
    respuesta = input().strip().lower()
    if respuesta != 'n':
        descargar_recursos_nltk()
    
    # 4. Verificar dataset
    verificar_dataset_imdb()
    
    print("\n" + "=" * 60)
    print(" CONFIGURACIÓN COMPLETADA")
    print("=" * 60)
    print("\n Próximos pasos:")
    print("   1. Si no tienes el dataset IMDb, ejecuta: python download_datasets.py")
    print("   2. Ejecuta el notebook 02_Preprocesamiento.ipynb para procesar los datos")
    print("   3. Ejecuta el notebook 03_Modelos_Basicos.ipynb para entrenar modelos")
    print("\n ¡El proyecto está listo para usar!")

if __name__ == "__main__":
    main()


"""
Script para verificar que todo esté configurado correctamente.
"""

import os
import sys

def verificar_dependencias():
    """Verifica que las dependencias estén instaladas."""
    print(" Verificando dependencias...")
    
    dependencias = [
        ('pandas', 'pandas'),
        ('numpy', 'numpy'),
        ('matplotlib', 'matplotlib'),
        ('seaborn', 'seaborn'),
        ('sklearn', 'sklearn'),
        ('nltk', 'nltk'),
        ('tensorflow', 'tensorflow'),
        ('torch', 'torch'),
        ('transformers', 'transformers')
    ]
    
    faltantes = []
    for nombre, modulo in dependencias:
        try:
            __import__(modulo)
            print(f"    {nombre}")
        except ImportError:
            print(f"    {nombre} - NO INSTALADO")
            faltantes.append(nombre)
    
    return len(faltantes) == 0

def verificar_nltk():
    """Verifica recursos de NLTK."""
    print("\n Verificando recursos de NLTK...")
    
    try:
        import nltk
        
        # Verificar punkt
        try:
            nltk.data.find('tokenizers/punkt')
            print("    punkt")
            punkt_ok = True
        except LookupError:
            print("    punkt - NO DESCARGADO")
            punkt_ok = False
        
        # Verificar stopwords
        try:
            nltk.data.find('corpora/stopwords')
            print("    stopwords")
            stopwords_ok = True
        except LookupError:
            print("    stopwords - NO DESCARGADO")
            stopwords_ok = False
        
        # Verificar wordnet
        try:
            nltk.data.find('corpora/wordnet')
            print("    wordnet")
            wordnet_ok = True
        except LookupError:
            # Intentar descargar
            try:
                nltk.download('wordnet', quiet=True)
                nltk.data.find('corpora/wordnet')
                print("    wordnet (descargado ahora)")
                wordnet_ok = True
            except:
                print("    wordnet - NO DESCARGADO")
                wordnet_ok = False
        
        # Verificar omw-1.4
        try:
            nltk.data.find('corpora/omw-1.4')
            print("    omw-1.4")
            omw_ok = True
        except LookupError:
            # Intentar descargar
            try:
                nltk.download('omw-1.4', quiet=True)
                nltk.data.find('corpora/omw-1.4')
                print("    omw-1.4 (descargado ahora)")
                omw_ok = True
            except:
                print("    omw-1.4 - NO DESCARGADO")
                omw_ok = False
        
        return punkt_ok and stopwords_ok and wordnet_ok and omw_ok
    except Exception as e:
        print(f"    NLTK no está instalado: {e}")
        return False

def verificar_directorios():
    """Verifica que los directorios existan."""
    print("\n Verificando directorios...")
    
    directorios = [
        'data/raw/imdb',
        'data/raw/twitter',
        'data/processed',
        'models/saved_models',
        'src',
        'notebooks'
    ]
    
    todos_ok = True
    for directorio in directorios:
        if os.path.exists(directorio):
            print(f"    {directorio}")
        else:
            print(f"    {directorio} - NO EXISTE")
            todos_ok = False
    
    return todos_ok

def verificar_dataset():
    """Verifica si el dataset está disponible."""
    print("\n Verificando dataset IMDb...")
    
    ruta_imdb = "data/raw/imdb/aclImdb"
    
    if os.path.exists(ruta_imdb):
        import glob
        archivos = glob.glob(os.path.join(ruta_imdb, "train/pos/*.txt"))
        if archivos:
            print(f"    Dataset IMDb encontrado ({len(archivos)} archivos pos)")
            return True
    
    print("     Dataset IMDb no encontrado")
    print("    Ejecuta: python download_datasets.py")
    return False

def verificar_datos_procesados():
    """Verifica si hay datos procesados."""
    print("\n Verificando datos procesados...")
    
    train_file = "data/processed/train_processed.csv"
    test_file = "data/processed/test_processed.csv"
    
    if os.path.exists(train_file) and os.path.exists(test_file):
        print("    Datos procesados encontrados")
        return True
    
    print("     Datos procesados no encontrados")
    print("    Ejecuta el notebook 02_Preprocesamiento.ipynb")
    return False

def main():
    """Verificación completa."""
    print("=" * 60)
    print(" VERIFICACIÓN DEL PROYECTO")
    print("=" * 60)
    
    resultados = {
        'Dependencias': verificar_dependencias(),
        'Recursos NLTK': verificar_nltk(),
        'Directorios': verificar_directorios(),
        'Dataset IMDb': verificar_dataset(),
        'Datos Procesados': verificar_datos_procesados()
    }
    
    print("\n" + "=" * 60)
    print(" RESUMEN")
    print("=" * 60)
    
    for item, estado in resultados.items():
        estado_str = " OK" if estado else "  FALTA"
        print(f"   {item}: {estado_str}")
    
    todos_ok = all([v for k, v in resultados.items() if k != 'Datos Procesados'])
    
    if todos_ok:
        print("\n El proyecto está listo para ejecutar")
        print(" Próximo paso: Ejecuta el notebook 02_Preprocesamiento.ipynb")
    else:
        print("\n  Algunos componentes faltan")
        print(" Ejecuta: python setup_automatico.py")

if __name__ == "__main__":
    main()


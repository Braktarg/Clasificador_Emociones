# Preprocesamiento de texto para análisis de sentimientos
# Probé varias técnicas y esta combinación funciona bien para reviews y tweets

import re
import nltk
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize
from nltk.stem import WordNetLemmatizer
import string

# Asegurar que NLTK tenga los recursos necesarios
# A veces falla si no están descargados
try:
    nltk.data.find('tokenizers/punkt')
except LookupError:
    nltk.download('punkt', quiet=True)

try:
    nltk.data.find('corpora/stopwords')
except LookupError:
    nltk.download('stopwords', quiet=True)

try:
    nltk.data.find('corpora/wordnet')
except LookupError:
    nltk.download('wordnet', quiet=True)


def limpiar_texto(texto):
    # Limpieza básica del texto
    # Elimino URLs, menciones, números porque no aportan mucho para sentimientos
    if not texto or not isinstance(texto, str):
        return ""
    
    texto = texto.lower()
    
    # URLs no sirven para detectar emociones
    texto = re.sub(r'http\S+|www\S+|https\S+', '', texto, flags=re.MULTILINE)
    
    # Menciones y hashtags tampoco (aunque podrían ser útiles, los quito por simplicidad)
    texto = re.sub(r'@\w+|#\w+', '', texto)
    
    # Solo mantener palabras y espacios
    texto = re.sub(r'[^\w\s]', '', texto)
    
    # Los números generalmente no aportan al sentimiento
    texto = re.sub(r'\d+', '', texto)
    
    # Limpiar espacios extra
    texto = re.sub(r'\s+', ' ', texto).strip()
    
    return texto


def eliminar_stopwords(texto, idioma='english'):
    # Quitar stopwords comunes (the, is, a, etc.)
    # Estas palabras aparecen mucho pero no aportan información emocional
    if not texto:
        return ""
    
    stop_words = set(stopwords.words(idioma))
    palabras = word_tokenize(texto)
    # Filtrar palabras que no están en stopwords
    palabras_filtradas = [palabra for palabra in palabras if palabra not in stop_words]
    return ' '.join(palabras_filtradas)


def lematizar_texto(texto):
    # Lematización: running -> run, better -> good, etc.
    # Ayuda a reducir la dimensionalidad del vocabulario
    if not texto:
        return ""
    
    lemmatizer = WordNetLemmatizer()
    palabras = word_tokenize(texto)
    palabras_lematizadas = [lemmatizer.lemmatize(palabra) for palabra in palabras]
    return ' '.join(palabras_lematizadas)


def preprocesar_completo(texto):
    # Pipeline completo de preprocesamiento
    # Orden: limpieza -> stopwords -> lematización
    # Probé cambiar el orden pero este funciona mejor
    texto = limpiar_texto(texto)
    texto = eliminar_stopwords(texto)
    texto = lematizar_texto(texto)
    return texto


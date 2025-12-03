"""
Script para entrenar modelos básicos (equivalente al notebook 03).
"""

import os
import sys
import pandas as pd
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import LabelEncoder
import joblib

# Agregar src al path
sys.path.append('.')
from src.models import (
    entrenar_naive_bayes,
    entrenar_svm,
    entrenar_random_forest,
    entrenar_logistic_regression,
    guardar_modelo
)
from src.evaluation import calcular_metricas_completas, comparar_modelos, visualizar_comparacion_modelos

def main():
    """Función principal."""
    print("=" * 60)
    print(" ENTRENAMIENTO DE MODELOS BÁSICOS")
    print("=" * 60)
    
    # Crear directorio para modelos
    os.makedirs('models/saved_models', exist_ok=True)
    
    # 1. Cargar datos preprocesados
    print("\n Paso 1: Cargando datos preprocesados...")
    try:
        df_train = pd.read_csv('data/processed/train_processed.csv')
        df_test = pd.read_csv('data/processed/test_processed.csv')
        print(f" Datos cargados: {len(df_train)} muestras de entrenamiento, {len(df_test)} de prueba")
    except FileNotFoundError:
        print(" Archivos no encontrados. Ejecuta primero el preprocesamiento.")
        print(" Ejecuta: python ejecutar_preprocesamiento.py")
        return
    
    # 2. Preparar datos y vectorizar
    print("\n Paso 2: Vectorizando textos...")
    X_train = df_train['text'].values
    y_train = df_train['label'].values
    X_test = df_test['text'].values
    y_test = df_test['label'].values
    
    # Vectorización TF-IDF
    print("   Aplicando TF-IDF...")
    vectorizer = TfidfVectorizer(max_features=5000, ngram_range=(1, 2))
    X_train_vectorized = vectorizer.fit_transform(X_train)
    X_test_vectorized = vectorizer.transform(X_test)
    
    # Guardar vectorizador
    joblib.dump(vectorizer, 'models/saved_models/tfidf_vectorizer.pkl')
    print(" Textos vectorizados con TF-IDF")
    print(f"   Forma de datos de entrenamiento: {X_train_vectorized.shape}")
    print(f"   Vectorizador guardado")
    
    # Codificar etiquetas
    le = LabelEncoder()
    y_train_encoded = le.fit_transform(y_train)
    y_test_encoded = le.transform(y_test)
    clases = le.classes_
    
    print(f"   Clases: {clases}")
    
    # 3. Entrenar modelos
    print("\n Paso 3: Entrenando modelos básicos...\n")
    modelos_entrenados = {}
    
    # 1. Naive Bayes
    print("=" * 60)
    print(" Entrenando Naive Bayes...")
    modelo_nb = entrenar_naive_bayes(X_train_vectorized, y_train_encoded)
    modelos_entrenados['Naive Bayes'] = modelo_nb
    guardar_modelo(modelo_nb, 'models/saved_models/naive_bayes_model.pkl')
    
    # 2. SVM
    print("=" * 60)
    print(" Entrenando SVM...")
    modelo_svm = entrenar_svm(X_train_vectorized, y_train_encoded, kernel='linear')
    modelos_entrenados['SVM'] = modelo_svm
    guardar_modelo(modelo_svm, 'models/saved_models/svm_model.pkl')
    
    # 3. Random Forest
    print("=" * 60)
    print(" Entrenando Random Forest...")
    modelo_rf = entrenar_random_forest(X_train_vectorized, y_train_encoded, n_estimators=100)
    modelos_entrenados['Random Forest'] = modelo_rf
    guardar_modelo(modelo_rf, 'models/saved_models/random_forest_model.pkl')
    
    # 4. Logistic Regression
    print("=" * 60)
    print(" Entrenando Logistic Regression...")
    modelo_lr = entrenar_logistic_regression(X_train_vectorized, y_train_encoded)
    modelos_entrenados['Logistic Regression'] = modelo_lr
    guardar_modelo(modelo_lr, 'models/saved_models/logistic_regression_model.pkl')
    
    print("\n" + "=" * 60)
    print(" Todos los modelos entrenados y guardados")
    print("=" * 60)
    
    # 4. Evaluar modelos
    print("\n Paso 4: Evaluando modelos...\n")
    resultados_modelos = {}
    
    for nombre, modelo in modelos_entrenados.items():
        print(f"{'='*60}")
        print(f" Evaluando {nombre}")
        print(f"{'='*60}")
        
        y_pred = modelo.predict(X_test_vectorized)
        metricas = calcular_metricas_completas(y_test_encoded, y_pred, clases)
        resultados_modelos[nombre] = metricas
        
        print(f" Accuracy: {metricas['accuracy']:.4f}")
        print(f" Precision (macro): {metricas['precision_macro']:.4f}")
        print(f" Recall (macro): {metricas['recall_macro']:.4f}")
        print(f" F1-Score (macro): {metricas['f1_macro']:.4f}")
    
    # Guardar resultados
    df_resultados = pd.DataFrame(resultados_modelos).T
    df_resultados.to_csv('models/saved_models/resultados_modelos_basicos.csv')
    print("\n Resultados guardados en resultados_modelos_basicos.csv")
    
    # Mostrar comparación
    print("\n Tabla Comparativa de Modelos Básicos")
    print("=" * 60)
    df_comparacion = comparar_modelos(resultados_modelos)
    print(df_comparacion.round(4))
    print("=" * 60)
    
    # Encontrar mejor modelo
    mejor_modelo = df_comparacion['f1_macro'].idxmax()
    mejor_f1 = df_comparacion.loc[mejor_modelo, 'f1_macro']
    
    print(f"\n Mejor modelo: {mejor_modelo}")
    print(f"   F1-Score: {mejor_f1:.4f}")
    print(f"   Accuracy: {df_comparacion.loc[mejor_modelo, 'accuracy']:.4f}")
    
    print("\n" + "=" * 60)
    print(" ENTRENAMIENTO COMPLETADO")
    print("=" * 60)
    print("\n Próximo paso: Ejecuta el notebook 04_Modelos_Avanzados.ipynb (opcional)")
    print("   O ejecuta el notebook 05_Evaluacion_Comparacion.ipynb para comparar todos los modelos")

if __name__ == "__main__":
    main()


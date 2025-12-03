# Evaluación y visualización de modelos
# Funciones para calcular métricas y hacer gráficos

import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix,
    roc_curve,
    auc,
    roc_auc_score
)
from typing import Dict, List, Optional, Tuple
import pandas as pd


def calcular_metricas_completas(y_true, y_pred, clases: Optional[List] = None) -> Dict:
    # Calcula todas las métricas importantes
    # Macro y weighted para ver si hay clases desbalanceadas
    metricas = {
        'accuracy': accuracy_score(y_true, y_pred),
        'precision_macro': precision_score(y_true, y_pred, average='macro', zero_division=0),
        'recall_macro': recall_score(y_true, y_pred, average='macro', zero_division=0),
        'f1_macro': f1_score(y_true, y_pred, average='macro', zero_division=0),
        'precision_weighted': precision_score(y_true, y_pred, average='weighted', zero_division=0),
        'recall_weighted': recall_score(y_true, y_pred, average='weighted', zero_division=0),
        'f1_weighted': f1_score(y_true, y_pred, average='weighted', zero_division=0),
    }
    
    # Si hay solo 2 clases, calcular también métricas binarias
    if len(np.unique(y_true)) == 2:
        metricas['precision_binary'] = precision_score(y_true, y_pred, zero_division=0)
        metricas['recall_binary'] = recall_score(y_true, y_pred, zero_division=0)
        metricas['f1_binary'] = f1_score(y_true, y_pred, zero_division=0)
    
    return metricas


def visualizar_matriz_confusion(y_true, y_pred, clases: Optional[List] = None, 
                                titulo: str = "Matriz de Confusión", 
                                figsize: Tuple[int, int] = (8, 6),
                                normalize: bool = False) -> None:
    """
    Visualiza la matriz de confusión.
    
    Args:
        y_true: Etiquetas verdaderas
        y_pred: Predicciones del modelo
        clases: Lista de nombres de clases
        titulo: Título del gráfico
        figsize: Tamaño de la figura
        normalize: Si True, normaliza la matriz (muestra porcentajes)
    """
    cm = confusion_matrix(y_true, y_pred)
    
    if normalize:
        cm = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis]
        fmt = '.2f'
        etiqueta = 'Porcentaje'
    else:
        fmt = 'd'
        etiqueta = 'Cantidad'
    
    plt.figure(figsize=figsize)
    sns.heatmap(cm, annot=True, fmt=fmt, cmap='Blues', 
                xticklabels=clases, yticklabels=clases,
                cbar_kws={'label': etiqueta})
    plt.title(titulo, fontsize=14, fontweight='bold')
    plt.ylabel('Etiqueta Verdadera', fontsize=12)
    plt.xlabel('Predicción', fontsize=12)
    plt.tight_layout()
    plt.show()


def generar_reporte_detallado(y_true, y_pred, clases: Optional[List] = None) -> str:
    """
    Genera un reporte detallado de clasificación.
    
    Args:
        y_true: Etiquetas verdaderas
        y_pred: Predicciones del modelo
        clases: Lista de nombres de clases
        
    Returns:
        str: Reporte de clasificación formateado
    """
    reporte = classification_report(y_true, y_pred, target_names=clases, zero_division=0)
    return reporte


def comparar_modelos(resultados: Dict[str, Dict], metricas: List[str] = None) -> pd.DataFrame:
    """
    Compara múltiples modelos en un DataFrame.
    
    Args:
        resultados: Diccionario con nombre del modelo como clave y métricas como valor
        metricas: Lista de métricas a comparar (si None, usa todas disponibles)
        
    Returns:
        pd.DataFrame: DataFrame con la comparación de modelos
    """
    if metricas is None:
        # Obtener todas las métricas del primer modelo
        metricas = list(resultados[list(resultados.keys())[0]].keys())
    
    datos_comparacion = {}
    for modelo, metricas_modelo in resultados.items():
        datos_comparacion[modelo] = {m: metricas_modelo.get(m, np.nan) for m in metricas}
    
    df_comparacion = pd.DataFrame(datos_comparacion).T
    return df_comparacion


def visualizar_comparacion_modelos(resultados: Dict[str, Dict], 
                                   metricas: List[str] = None,
                                   figsize: Tuple[int, int] = (12, 6)) -> None:
    """
    Visualiza la comparación de modelos en un gráfico de barras.
    
    Args:
        resultados: Diccionario con nombre del modelo como clave y métricas como valor
        metricas: Lista de métricas a visualizar
        figsize: Tamaño de la figura
    """
    df_comparacion = comparar_modelos(resultados, metricas)
    
    if metricas is None:
        metricas = df_comparacion.columns.tolist()
    
    n_metricas = len(metricas)
    n_modelos = len(df_comparacion)
    
    fig, axes = plt.subplots(1, n_metricas, figsize=figsize, sharey=True)
    
    if n_metricas == 1:
        axes = [axes]
    
    for idx, metrica in enumerate(metricas):
        ax = axes[idx]
        valores = df_comparacion[metrica].values
        barras = ax.bar(range(n_modelos), valores, alpha=0.7)
        ax.set_title(metrica.replace('_', ' ').title(), fontsize=11, fontweight='bold')
        ax.set_xticks(range(n_modelos))
        ax.set_xticklabels(df_comparacion.index, rotation=45, ha='right')
        ax.set_ylabel('Valor', fontsize=10)
        ax.grid(axis='y', alpha=0.3)
        
        # Agregar valores en las barras
        for barra, valor in zip(barras, valores):
            altura = barra.get_height()
            ax.text(barra.get_x() + barra.get_width()/2., altura,
                   f'{valor:.3f}',
                   ha='center', va='bottom', fontsize=9)
    
    plt.suptitle('Comparación de Modelos', fontsize=14, fontweight='bold', y=1.02)
    plt.tight_layout()
    plt.show()


def visualizar_curva_roc(y_true, y_scores, clases: Optional[List] = None,
                         titulo: str = "Curva ROC") -> None:
    """
    Visualiza la curva ROC (solo para clasificación binaria).
    
    Args:
        y_true: Etiquetas verdaderas
        y_scores: Probabilidades predichas o scores
        clases: Lista de nombres de clases
        titulo: Título del gráfico
    """
    if len(np.unique(y_true)) != 2:
        print(" La curva ROC solo está disponible para clasificación binaria")
        return
    
    fpr, tpr, _ = roc_curve(y_true, y_scores)
    roc_auc = auc(fpr, tpr)
    
    plt.figure(figsize=(8, 6))
    plt.plot(fpr, tpr, color='darkorange', lw=2, 
             label=f'ROC curve (AUC = {roc_auc:.2f})')
    plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--', label='Random')
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel('Tasa de Falsos Positivos', fontsize=12)
    plt.ylabel('Tasa de Verdaderos Positivos', fontsize=12)
    plt.title(titulo, fontsize=14, fontweight='bold')
    plt.legend(loc="lower right", fontsize=10)
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.show()


def evaluar_modelo_completo(model, X_test, y_test, clases: Optional[List] = None,
                           mostrar_graficos: bool = True) -> Dict:
    """
    Evalúa un modelo de manera completa con todas las métricas y visualizaciones.
    
    Args:
        model: Modelo entrenado
        X_test: Datos de prueba
        y_test: Etiquetas de prueba
        clases: Lista de nombres de clases
        mostrar_graficos: Si True, muestra gráficos de evaluación
        
    Returns:
        dict: Diccionario con todas las métricas y resultados
    """
    # Realizar predicciones
    y_pred = model.predict(X_test)
    
    # Intentar obtener probabilidades (si el modelo lo soporta)
    try:
        y_proba = model.predict_proba(X_test)
        if len(np.unique(y_test)) == 2:
            y_scores = y_proba[:, 1]
        else:
            y_scores = None
    except:
        y_proba = None
        y_scores = None
    
    # Calcular métricas
    metricas = calcular_metricas_completas(y_test, y_pred, clases)
    
    # Generar reporte
    reporte = generar_reporte_detallado(y_test, y_pred, clases)
    
    # Mostrar resultados
    print("=" * 60)
    print(" RESULTADOS DE EVALUACIÓN")
    print("=" * 60)
    print(f"\n Accuracy: {metricas['accuracy']:.4f}")
    print(f" Precision (macro): {metricas['precision_macro']:.4f}")
    print(f" Recall (macro): {metricas['recall_macro']:.4f}")
    print(f" F1-Score (macro): {metricas['f1_macro']:.4f}")
    print(f"\n Reporte Detallado:\n")
    print(reporte)
    
    # Visualizaciones
    if mostrar_graficos:
        visualizar_matriz_confusion(y_test, y_pred, clases, 
                                   titulo="Matriz de Confusión")
        
        if y_scores is not None:
            visualizar_curva_roc(y_test, y_scores, clases)
    
    return {
        'metricas': metricas,
        'reporte': reporte,
        'y_pred': y_pred,
        'y_proba': y_proba,
        'confusion_matrix': confusion_matrix(y_test, y_pred)
    }


def guardar_resultados(resultados: Dict, nombre_archivo: str) -> None:
    """
    Guarda los resultados de evaluación en un archivo CSV.
    
    Args:
        resultados: Diccionario con resultados de evaluación
        nombre_archivo: Nombre del archivo donde guardar
    """
    if 'metricas' in resultados:
        df = pd.DataFrame([resultados['metricas']])
        df.to_csv(nombre_archivo, index=False)
        print(f" Resultados guardados en {nombre_archivo}")
    else:
        print(" No se encontraron métricas para guardar")


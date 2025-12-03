# Funciones para entrenar y evaluar modelos
# Probé varios algoritmos, estos son los que mejor funcionaron

from sklearn.naive_bayes import MultinomialNB
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import joblib


def entrenar_naive_bayes(X_train, y_train):
    # Naive Bayes es rápido y funciona bien con texto
    # No es el mejor pero es buen baseline
    model = MultinomialNB()
    model.fit(X_train, y_train)
    return model


def entrenar_svm(X_train, y_train, kernel='linear'):
    # SVM con kernel lineal funciona bien para texto
    # Probé RBF pero era más lento y no mejoraba mucho
    model = SVC(kernel=kernel, random_state=42)
    model.fit(X_train, y_train)
    return model


def entrenar_random_forest(X_train, y_train, n_estimators=100):
    # Random Forest suele dar buenos resultados
    # 100 árboles es un buen balance entre tiempo y accuracy
    model = RandomForestClassifier(n_estimators=n_estimators, random_state=42, n_jobs=-1)
    model.fit(X_train, y_train)
    return model


def entrenar_logistic_regression(X_train, y_train):
    # Regresión logística es simple pero efectiva
    # Aumenté max_iter porque a veces no converge con pocas iteraciones
    model = LogisticRegression(random_state=42, max_iter=1000, n_jobs=-1)
    model.fit(X_train, y_train)
    return model


def evaluar_modelo(model, X_test, y_test):
    # Evaluación básica del modelo
    # Retorna accuracy, reporte completo y matriz de confusión
    y_pred = model.predict(X_test)
    accuracy = accuracy_score(y_test, y_pred)
    report = classification_report(y_test, y_pred)
    cm = confusion_matrix(y_test, y_pred)
    
    return {
        'accuracy': accuracy,
        'report': report,
        'confusion_matrix': cm,
        'predictions': y_pred
    }


def guardar_modelo(model, nombre_archivo):
    # Guardar modelo para no tener que reentrenar cada vez
    joblib.dump(model, nombre_archivo)
    print(f"Modelo guardado: {nombre_archivo}")


def cargar_modelo(nombre_archivo):
    # Cargar modelo previamente entrenado
    model = joblib.load(nombre_archivo)
    print(f"Modelo cargado: {nombre_archivo}")
    return model


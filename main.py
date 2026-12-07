"""RutaSmart Bogotá ML: clasificación supervisada de retrasos."""
import argparse
import json
from pathlib import Path
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier, export_text, plot_tree
from sklearn.dummy import DummyClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, ConfusionMatrixDisplay
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

BASE = Path(__file__).resolve().parent
DATOS = BASE/'datos'/'viajes.csv'
SALIDA = BASE/'resultados'
VARIABLES = ['hora','tiempo_programado_min','transbordos','ocupacion_pct','lluvia']
ETIQUETA = 'retraso'
CLASES = ['Normal','Retraso']

def cargar_datos():
    df = pd.read_csv(DATOS)
    requeridas = VARIABLES + [ETIQUETA,'id_viaje','tiempo_observado_min']
    if not set(requeridas).issubset(df.columns) or df[requeridas].isna().any().any():
        raise ValueError('Faltan columnas o hay valores nulos')
    if df.id_viaje.duplicated().any() or set(df[ETIQUETA]) != {0,1}:
        raise ValueError('Identificadores duplicados o clases invalidas')
    if not (df[ETIQUETA] == ((df.tiempo_observado_min-df.tiempo_programado_min)>=10).astype(int)).all():
        raise ValueError('Etiquetas inconsistentes')
    return df

def entrenar(df):
    X, y = df[VARIABLES], df[ETIQUETA]
    X_ent, X_pr, y_ent, y_pr = train_test_split(X,y,test_size=.2,random_state=42,stratify=y)
    modelo = DecisionTreeClassifier(criterion='gini',max_depth=5,min_samples_leaf=12,random_state=42)
    modelo.fit(X_ent,y_ent)
    return modelo,X_ent,X_pr,y_ent,y_pr

def predecir(modelo, hora, tiempo, transbordos, ocupacion, lluvia):
    if not (0 <= hora <= 23 and 1 <= tiempo <= 300 and 0 <= transbordos <= 10
            and 0 <= ocupacion <= 100 and lluvia in (0,1)):
        raise ValueError('Valores fuera de rango')
    X = pd.DataFrame([[hora,tiempo,transbordos,ocupacion,lluvia]],columns=VARIABLES)
    clase = int(modelo.predict(X)[0])
    return CLASES[clase], float(modelo.predict_proba(X)[0][clase])

def evaluar():
    df = cargar_datos()
    modelo,X_ent,X_pr,y_ent,y_pr = entrenar(df)
    pred = modelo.predict(X_pr)
    base = DummyClassifier(strategy='most_frequent').fit(X_ent,y_ent)
    matriz = confusion_matrix(y_pr,pred,labels=[0,1])
    reporte = classification_report(y_pr,pred,labels=[0,1],target_names=CLASES,output_dict=True,zero_division=0)
    casos = []
    for nombre, valores in [('Horario valle',(12,59,0,30,0)),('Hora pico con lluvia',(18,105,1,95,1))]:
        clase,prob = predecir(modelo,*valores)
        casos.append({'caso':nombre,'entradas':list(valores),'prediccion':clase,'probabilidad':prob})
    m = {'total':len(df),'entrenamiento':len(X_ent),'prueba':len(X_pr),
         'distribucion':{str(k):int(v) for k,v in df[ETIQUETA].value_counts().items()},
         'exactitud':accuracy_score(y_pr,pred),'exactitud_base':base.score(X_pr,y_pr),
         'exactitud_entrenamiento':modelo.score(X_ent,y_ent),'matriz':matriz.tolist(),
         'reporte':reporte,'profundidad':int(modelo.get_depth()),'hojas':int(modelo.get_n_leaves()),
         'importancias':dict(zip(VARIABLES,modelo.feature_importances_.tolist())), 'casos':casos}
    SALIDA.mkdir(exist_ok=True)
    (SALIDA/'metricas.json').write_text(json.dumps(m,indent=2,ensure_ascii=False),encoding='utf-8')
    (SALIDA/'reglas_arbol.txt').write_text(export_text(modelo,feature_names=VARIABLES),encoding='utf-8')
    pd.DataFrame({'id_viaje':df.loc[X_pr.index,'id_viaje'],'real':y_pr,'prediccion':pred}).to_csv(SALIDA/'predicciones_prueba.csv',index=False)
    fig,ax=plt.subplots(figsize=(5.6,4.3))
    ConfusionMatrixDisplay(matriz,display_labels=CLASES).plot(ax=ax,cmap='Blues',colorbar=False)
    ax.set(xlabel='Clase predicha',ylabel='Clase real',title='Matriz de confusion | 120 viajes de prueba')
    fig.tight_layout(); fig.savefig(SALIDA/'matriz_confusion.png',dpi=170); plt.close(fig)
    fig,ax=plt.subplots(figsize=(15,7))
    plot_tree(modelo,feature_names=VARIABLES,class_names=CLASES,filled=True,rounded=True,max_depth=2,fontsize=10,ax=ax)
    ax.set_title('Arbol de decision: primeros tres niveles (vista parcial)')
    fig.tight_layout(); fig.savefig(SALIDA/'arbol_decision.png',dpi=150); plt.close(fig)
    print('RUTASMART BOGOTA ML | DATOS SINTETICOS')
    print(f'Viajes: {len(df)} | Entrenamiento: {len(X_ent)} | Prueba: {len(X_pr)}')
    print(f'Exactitud del arbol: {m["exactitud"]:.2%} | Base mayoritaria: {m["exactitud_base"]:.2%}')
    print('Matriz de confusion (filas reales, columnas predichas):\n',matriz)
    print(classification_report(y_pr,pred,labels=[0,1],target_names=CLASES,zero_division=0))
    for c in casos: print(f'{c["caso"]}: {c["prediccion"]} ({c["probabilidad"]:.1%}, frecuencia de hoja)')
    return m

if __name__ == '__main__':
    parser=argparse.ArgumentParser(description='Prediccion academica de retrasos')
    sub=parser.add_subparsers(dest='comando')
    p=sub.add_parser('predecir')
    for nombre in ['hora','tiempo','transbordos','ocupacion','lluvia']:
        p.add_argument('--'+nombre,required=True,type=int)
    args=parser.parse_args()
    if args.comando=='predecir':
        modelo,*_=entrenar(cargar_datos())
        try:
            clase,prob=predecir(modelo,args.hora,args.tiempo,args.transbordos,args.ocupacion,args.lluvia)
            print(f'Prediccion: {clase} | Frecuencia de clase en la hoja: {prob:.1%}')
        except ValueError as e: parser.error(str(e))
    else: evaluar()

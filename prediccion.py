
from main import cargar_datos, entrenar, predecir


def leer_entero(mensaje, minimo, maximo):
    while True:
        try:
            valor = int(input(mensaje))

            if minimo <= valor <= maximo:
                return valor

            print(f"Ingresa un valor entre {minimo} y {maximo}.")

        except ValueError:
            print("Debes ingresar un numero entero.")


def iniciar():
    modelo, *_ = entrenar(cargar_datos())

    print("\n=== RUTASMART ML ===")
    print("Prediccion personalizada de retrasos")
    print("Simulacion academica\n")

    hora = leer_entero("Hora del viaje (0-23): ", 0, 23)
    tiempo = leer_entero("Tiempo programado (min): ", 1, 300)
    transbordos = leer_entero("Numero de transbordos: ", 0, 10)
    ocupacion = leer_entero("Ocupacion (0-100%): ", 0, 100)
    lluvia = leer_entero("Hay lluvia? (0=No, 1=Si): ", 0, 1)

    clase, probabilidad = predecir(
        modelo, hora, tiempo, transbordos, ocupacion, lluvia
    )

    print("\n=== RESULTADO ===")
    print(f"Prediccion: {clase}")
    print(f"Frecuencia de clase: {probabilidad:.2%}")


if __name__ == "__main__":
    iniciar()

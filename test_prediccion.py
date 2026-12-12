
import unittest
from unittest.mock import patch
from prediccion import leer_entero


class TestPrediccion(unittest.TestCase):

    @patch("builtins.input", return_value="18")
    def test_entrada_valida(self, entrada):
        self.assertEqual(
            leer_entero("Hora: ", 0, 23), 18
        )

    @patch("builtins.input", side_effect=["30", "18"])
    def test_fuera_de_rango(self, entrada):
        self.assertEqual(
            leer_entero("Hora: ", 0, 23), 18
        )

    @patch("builtins.input", side_effect=["abc", "80"])
    def test_entrada_no_numerica(self, entrada):
        self.assertEqual(
            leer_entero("Ocupacion: ", 0, 100), 80
        )

    @patch("builtins.input", side_effect=["-5", "50"])
    def test_valor_negativo(self, entrada):
        self.assertEqual(
            leer_entero("Ocupacion: ", 0, 100), 50
        )


if __name__ == "__main__":
    unittest.main()

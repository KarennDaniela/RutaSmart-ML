import unittest
from main import cargar_datos, entrenar, predecir, VARIABLES

class PruebasModelo(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.df=cargar_datos()
        cls.modelo,cls.X_ent,cls.X_pr,cls.y_ent,cls.y_pr=entrenar(cls.df)

    def test_datos(self):
        self.assertEqual(len(self.df),600)
        self.assertFalse(self.df.isna().any().any())
        self.assertEqual(set(self.df.retraso),{0,1})

    def test_particion(self):
        self.assertEqual((len(self.X_ent),len(self.X_pr)),(480,120))
        self.assertFalse(set(self.X_ent.index)&set(self.X_pr.index))

    def test_sin_fuga(self):
        self.assertNotIn('tiempo_observado_min',VARIABLES)
        self.assertNotIn('retraso',VARIABLES)
        self.assertEqual(list(self.X_ent.columns),VARIABLES)

    def test_prediccion_valida(self):
        clase,prob=predecir(self.modelo,12,59,0,30,0)
        self.assertIn(clase,['Normal','Retraso'])
        self.assertTrue(0<=prob<=1)

    def test_rechazo_entrada(self):
        with self.assertRaises(ValueError):
            predecir(self.modelo,25,59,0,120,0)

    def test_reproducibilidad(self):
        otro,_,X_pr,_,_=entrenar(self.df)
        self.assertEqual(self.modelo.predict(self.X_pr).tolist(),otro.predict(X_pr).tolist())

if __name__=='__main__': unittest.main(verbosity=2)

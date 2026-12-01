"""Modelo de activación propagada de Schatz, Jones y Laird (2022) para el RAT (E16; benchmark B3).

Ecuaciones (transcritas del PDF): Activación = BLA + S_j + ruido (ec. 1);
S_j = log[ sum_i a_ij / fan_i ] + offset (ec. 2), con a_ij normalizada por fuente (suma 1) y
fan_i = 1. El modelo base no usa BLA; el offset es una constante y no cambia el orden.

Proceso (su sección 4):
1. Las tres pistas propagan activación hacia adelante, a profundidad 1.
2. Se recupera la palabra más activa (activación + ruido gaussiano NUEVO en cada intento, como
   en ACT-R; decidido el 19/11). Solo pueden recuperarse palabras que reciben activación de
   alguna pista, y nunca las propias pistas (decidido el 19/11).
3. La palabra recuperada es solución si tiene enlace, en cualquier sentido, con las tres pistas.
   Si no, se inhibe y se vuelve a recuperar, hasta agotar los intentos.
4. Al agotarlos, "adivina": devuelve la recuperada con enlace a más pistas (empates al azar).

Diferencia con los agentes del proyecto: el ancla recibe activación de LAS TRES pistas a la vez (suma), mientras que
los agentes sondean una lista a la vez. Por eso una palabra producida por las tres pistas (como cheese) sobresale
enseguida en el ancla. En el proyecto es "el ancla": la única calibrada con personas (sus intentos se eligieron para
igualar el acierto humano a 7 s y a 15 s).
Ejemplo: cottage y swiss producen cheese con a ≈ 0.14 y 0.19 (normalizadas; cake no la produce): S(cheese) =
ln(0.33) ≈ −1.1, mucho más que cualquier palabra producida por una sola pista; se recupera en el primer intento.
"""
import numpy as np
from .vecinos import vecinos


def normalizar_por_fuente(fuerza):
    """a_ij = fuerza / suma de las fuerzas que salen de i (sus a_ij suman 1)."""
    # el := guarda la suma para no calcularla dos veces; las pistas sin respuestas se omiten
    return {c: {r: f / s for r, f in resp.items()} for c, resp in fuerza.items()
            if (s := sum(resp.values())) > 0}


class ModeloSchatz:
    def __init__(self, fuerza, entrantes):
        self.a = normalizar_por_fuente(fuerza)   # fuerzas normalizadas, para propagar
        self.fuerza, self.entrantes = fuerza, entrantes

    def candidatas(self, pistas):
        """Palabras que reciben activación y su S_j sin offset: log(sum_i a_ij)."""
        total = {}
        for c in pistas:                                    # cada pista propaga a sus asociados
            for r, a in self.a.get(c, {}).items():
                if r not in pistas:                         # las pistas nunca son respuesta
                    total[r] = total.get(r, 0.0) + a        # se suma lo que llega de cada pista
        palabras = sorted(total)                            # orden fijo para que el azar sea reproducible
        return palabras, np.log(np.array([total[w] for w in palabras]))   # S_j = ln Σ_i a_ij

    def enlaces_con_pistas(self, w, pistas):
        """Cuántas pistas tienen enlace con w en cualquier sentido (la prueba es que sean 3)."""
        v = vecinos(w, self.fuerza, self.entrantes)
        return sum(1 for c in pistas if c in v)

    def secuencia(self, pistas, max_intentos, ruido, rng, palabras=None, S=None):
        """Recupera hasta max_intentos palabras y devuelve [(palabra, n_enlaces), ...].
        Para A <= max_intentos, el resultado con A intentos es el prefijo de largo A."""
        if palabras is None:
            palabras, S = self.candidatas(pistas)
        disponible = np.ones(len(palabras), dtype=bool)     # las ya recuperadas quedan inhibidas
        salida = []
        for _ in range(min(max_intentos, len(palabras))):
            act = S + (rng.normal(0.0, ruido, len(S)) if ruido > 0 else 0.0)   # activación + ruido nuevo
            act = np.where(disponible, act, -np.inf)
            j = int(np.argmax(act))                         # se recupera la más activa
            disponible[j] = False
            n = self.enlaces_con_pistas(palabras[j], pistas)
            salida.append((palabras[j], n))
            if n == 3:                                      # pasa la prueba: se detiene
                break
        return salida


def responder(secuencia, intentos, rng):
    """Respuesta con `intentos` intentos a partir de una secuencia de recuperación.
    Devuelve (respuesta, adivino): adivino = True si no encontró una palabra con las 3 pistas."""
    prefijo = secuencia[:intentos]                          # lo que alcanzaría a recuperar con esos intentos
    for w, n in prefijo:
        if n == 3:
            return w, False
    if not prefijo:
        return None, True
    mejor = max(n for _, n in prefijo)                      # adivina: la de más pistas enlazadas
    empatadas = [w for w, n in prefijo if n == mejor]
    return empatadas[rng.integers(len(empatadas))], True


def pista_principal(modelo, w, pistas):
    """La pista que más activación le da a w (índice 0, 1 o 2; empates: la de menor índice).
    Sirve para medir la estrategia del ancla con ARC y Smith (exp1): el modelo de Schatz recupera
    desde las tres pistas a la vez, así que se atribuye cada palabra a la pista que más aporta."""
    aportes = [modelo.a.get(c, {}).get(w, 0.0) for c in pistas]
    return int(np.argmax(aportes))

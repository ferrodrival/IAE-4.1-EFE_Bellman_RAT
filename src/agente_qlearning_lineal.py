"""Q-learning con rasgos lineales en el RAT (E11): el RL que aprende SIN modelo, el contraste práctico.

No usa la creencia h, p del modelo: solo lo que el agente puede observar en el entorno.
Rasgos de sondear(i) (compartidos entre las tres pistas, para generalizar):
    [1, n_i / T, (n1 + n2 + n3) / T, fuerza del siguiente asociado de i, (log(fuerza + 1e-4) + 5) / 5]
(el log se centra y escala porque, sin hacerlo, valía ~ -5 y hundía Q(sondear) bajo Q(parar): en el
piloto del 19/11 el agente aprendía a rendirse casi siempre; con el rasgo escalado, 3 épocas y
alfa = 0.01 rinde como Bellman en los ítems generados. Con más épocas empeora: límite del modelo lineal.)
Rasgos de parar (bloque aparte): [1, (n1 + n2 + n3) / T].
    Q(n, a) = w . phi(n, a);   delta = r + gamma_d max_a' Q(n', a') - Q(n, a);   w <- w + alfa delta phi
Recompensa (E19): -c por sondeo y +1 al final si la respuesta es la solución.
Se entrena con los ítems de ENTRENAMIENTO generados (nunca con Bowden) y exploración epsilon-greedy.

Por qué con c = 0.04 nunca sondea (verificado el 24/11 en exp/verificar_datos_modelos.py, M8): parar al inicio da
r = 0, así que los pesos de "parar" se quedan en 0; sondear casi siempre cuesta −c sin premio inmediato, así que sus
pesos quedan negativos (p. ej. [−0.003, −0.017, −0.071, −0.002, 0.005]). Entonces Q(parar) = 0 ≥ Q(sondear) en
los 144 ítems de Bowden y el agente se rinde sin buscar.
"""
import numpy as np
from .pomdp_busqueda import EntornoRAT

N_SONDEO, N_PARAR = 5, 2                                   # 5 rasgos para sondear, 2 para parar


class QLearningLineal:
    ACCIONES = (0, 1, 2, "parar")
    usa_entorno = True                                     # necesita ver el entorno (la fuerza del siguiente)

    def __init__(self, T, c, alfa=0.01, gamma_d=1.0, epsilon=0.0, rng=None):
        self.T, self.c, self.alfa, self.gamma_d, self.epsilon = T, c, alfa, gamma_d, epsilon
        self.w = np.zeros(N_SONDEO + N_PARAR)              # los pesos empiezan en 0: Q = 0 para todo
        self.rng = rng if rng is not None else np.random.default_rng(0)

    def phi(self, n, a, entorno):
        x = np.zeros(N_SONDEO + N_PARAR)
        total = sum(n) / self.T                            # fracción del presupuesto ya gastado
        if a == "parar":
            x[N_SONDEO:] = [1.0, total]                    # el bloque de parar (los primeros 5 quedan en 0)
        else:
            f = entorno.fuerza_siguiente(a)                # fuerza del asociado que saldría al sondear a
            x[:N_SONDEO] = [1.0, n[a] / self.T, total, f, (np.log(f + 1e-4) + 5) / 5]
        return x

    def permitidas(self, n):
        return self.ACCIONES if sum(n) < self.T else ("parar",)   # sin presupuesto solo se puede parar

    def valores(self, n, entorno):
        return {a: float(self.w @ self.phi(n, a, entorno)) for a in self.permitidas(n)}   # Q(n, a) = w · φ

    def actuar(self, n, entorno):
        acc = self.permitidas(n)
        if self.rng.random() < self.epsilon:               # exploración: acción al azar con prob. ε
            return acc[self.rng.integers(len(acc))]
        v = self.valores(n, entorno)
        mejor = max(v.values())
        return [a for a in acc if v[a] == mejor][0]        # explotación: la de mayor Q (empate: la primera)

    def episodio_de_entrenamiento(self, entorno):
        """Un episodio con aprendizaje en línea. Devuelve la recompensa total."""
        total = 0.0
        while True:
            n = tuple(entorno.n)
            a = self.actuar(n, entorno)
            x = self.phi(n, a, entorno)
            if a == "parar":
                entorno.rendirse()
                r, terminal = float(entorno.correcto), True   # +1 solo si la adivinanza resulta correcta
            else:
                _, t = entorno.sondear(a)
                r = -self.c                                # cada sondeo cuesta c
                terminal = t == 1 or sum(entorno.n) >= self.T
                if terminal:
                    if t == 0:
                        entorno.rendirse()                 # se acabó el presupuesto sin acierto: adivina
                    r += float(entorno.correcto)
            # objetivo TD: r (si terminó) o r + γ_d max_a' Q(n', a') (si sigue)
            objetivo = r if terminal else r + self.gamma_d * max(self.valores(tuple(entorno.n), entorno).values())
            self.w += self.alfa * (objetivo - self.w @ x) * x   # w ← w + α (objetivo − Q(n, a)) φ(n, a)
            total += r
            if terminal:
                return total


def entrenar(agente, items, fuerza, entrantes, epocas, rng, eps_inicial=0.3, eps_final=0.02, ruido=0.0, imprimir=None):
    """Recorre los ítems de entrenamiento `epocas` veces en orden aleatorio; epsilon baja linealmente."""
    filas = list(items.itertuples())
    total_ep = epocas * len(filas)                         # p. ej. 3 épocas × 1,592 ítems = 4,776 episodios
    curva, k = [], 0
    for e in range(epocas):
        suma = 0.0
        for j in rng.permutation(len(filas)):              # cada época, los ítems en otro orden
            r = filas[j]
            agente.epsilon = eps_inicial + (eps_final - eps_inicial) * k / max(total_ep - 1, 1)   # ε de 0.3 a 0.02
            ent = EntornoRAT((r.pista1, r.pista2, r.pista3), {r.solucion}, fuerza, entrantes, agente.T, rng, ruido)
            suma += agente.episodio_de_entrenamiento(ent)
            k += 1
        curva.append(suma / len(filas))                    # recompensa media de la época
        if imprimir:
            imprimir(e, curva[-1])
    agente.epsilon = 0.0                                   # al evaluar, sin exploración
    return curva

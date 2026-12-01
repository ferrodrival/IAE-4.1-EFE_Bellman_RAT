"""Q-learning tabular (E11 en su forma de tabla).

Es el contraste "RL sin modelo". En B1 se compara con el Q-learning de Paul et al. (2024),
`agents/agent_dynaq.py` con replay = 0, que usa epsilon = 0.1, alfa = 0.5 y descuento 1.

Se escribió para consumir el generador aleatorio de NumPy en el mismo orden que el de ellos
(un uniforme y, si explora, un entero), así que con la misma semilla da exactamente los mismos
episodios. Esa igualdad es la prueba más fuerte de que la regla está bien.
"""
import numpy as np


class QLearningTabular:
    def __init__(self, n_estados, n_acciones, epsilon=0.1, alfa=0.5, gamma_d=1.0, desempate="primero"):
        self.n_acciones = n_acciones
        self.epsilon = epsilon   # probabilidad de explorar (epsilon-greedy)
        self.alfa = alfa         # tasa de aprendizaje
        self.gamma_d = gamma_d   # descuento (gamma_d en el glosario, para no confundir con gamma)
        # Empates en el máximo: "primero" (Paul et al., np.argmax) o "azar" (Sajid et al., argmaxrand).
        # Importa al inicio, cuando Q es todo ceros: con "primero" el agente siempre elige la acción 0.
        self.desempate = desempate
        self.Q = np.zeros((n_estados, n_acciones))

    def elegir(self, s):
        """epsilon-greedy: con prob. 1 - epsilon la mejor acción."""
        if np.random.uniform(0, 1) > self.epsilon:
            if self.desempate == "azar":
                return int(np.random.choice(np.flatnonzero(self.Q[s] == self.Q[s].max())))
            return int(np.argmax(self.Q[s]))
        return int(np.random.randint(0, self.n_acciones))

    def aprender(self, s, a, s2, r):
        """Q(s,a) <- Q(s,a) + alfa * (r + gamma_d * max_a' Q(s',a') - Q(s,a))."""
        objetivo = r + self.gamma_d * np.max(self.Q[s2])
        self.Q[s, a] += self.alfa * (objetivo - self.Q[s, a])

"""DPEFE: energía libre esperada calculada hacia atrás, como Bellman (E9; Paul et al., 2024).

Modelo generativo (el mismo de su rejilla, `agents/agent_dpefe.py`):
- A (verosimilitud, observación | estado): fija y dada; en B1 es la identidad.
- B (transición, estado' | estado, acción): se APRENDE con conteos de Dirichlet. Arranca con
  pseudo-conteos al azar normalizados por columna, como hace su pymdp.
- C (preferencias sobre observaciones): C = softmax(C_crudo); en B1, C_crudo[meta] = 100.

Planificación (una vez por episodio), para k = N-2 ... 0:
    G[k, a, s] = KL( A B[:, s, a] || C )                   riesgo
               + B[:, s, a] . H(A)                          ambigüedad (0 si A es la identidad)
               + sum_s' B[s', s, a] sum_a' q[k+1, a', s'] G[k+1, a', s']   (si k < N-2)
    q[k, :, s] = softmax(-precision_plan * G[k, :, s])
Acción en el paso tau: softmax(-precision_accion * G[tau] @ qs); si tau > N-2, al azar.

Diferencias con su código: está vectorizado (es mucho más rápido) y la creencia es exacta
(qs = observación en una codificación one-hot cuando A es la identidad). Consume el generador
aleatorio en el mismo orden que el suyo para poder compararse corrida por corrida.
"""
import numpy as np

EPS = 1e-16  # el mismo épsilon que usa pymdp para los logaritmos


def log_estable(x):
    return np.log(x + EPS)


def softmax(x, eje=0):
    x = x - x.max(axis=eje, keepdims=True)
    e = np.exp(x)
    return e / e.sum(axis=eje, keepdims=True)


class AgenteDPEFE:
    def __init__(self, n_estados, n_acciones, horizonte, C_crudo, A=None,
                 precision_plan=1.0, precision_accion=1024.0):
        self.S, self.U, self.N = n_estados, n_acciones, horizonte
        self.precision_plan = precision_plan      # softmax dentro de la recursión (Paul: 1)
        self.precision_accion = precision_accion  # softmax al elegir (Paul: 1024)
        # Su script y su pymdp sortean dos A y una B antes de empezar. Las A se descartan
        # (A es dada), pero se sortean igual para que el generador quede en el mismo punto.
        np.random.rand(n_estados, n_estados)
        np.random.rand(n_estados, n_estados)
        b = np.random.rand(n_estados, n_estados, n_acciones)
        self.pB = b / b.sum(axis=0, keepdims=True)    # pseudo-conteos de Dirichlet de B
        self.B = self.pB.copy()                       # B esperada = conteos normalizados
        self.A = np.eye(n_estados) if A is None else A
        self.C = softmax(np.asarray(C_crudo, dtype=float))
        self.qs = None       # creencia actual sobre el estado
        self.accion = None   # última acción tomada
        self.tau = 0         # paso dentro del episodio

    def planificar(self):
        """Recursión hacia atrás de la EFE sobre (paso, acción, estado)."""
        S, U, N = self.S, self.U, self.N
        H_A = -(self.A * log_estable(self.A)).sum(axis=0)          # entropía de cada columna de A
        # P(o | s, a) = sum_t A[o, t] B[t, s, a]: se suma sobre el estado SIGUIENTE t
        Po = np.einsum("ot,tsu->osu", self.A, self.B)
        riesgo = (Po * (log_estable(Po) - log_estable(self.C)[:, None, None])).sum(axis=0)
        ambiguedad = np.einsum("t,tsu->su", H_A, self.B)
        G1 = (riesgo + ambiguedad).T + EPS                          # (U, S): el G de un solo paso
        self.G = np.zeros((N - 1, U, S))
        self.q = np.full((N - 1, U, S), 1.0 / U)
        for k in range(N - 2, -1, -1):
            self.G[k] = G1
            if k < N - 2:
                futuro = (self.q[k + 1] * self.G[k + 1]).sum(axis=0)  # sum_a' q G, por s'
                self.G[k] += np.einsum("t,tsu->us", futuro, self.B)
            self.q[k] = softmax(-self.precision_plan * self.G[k], eje=0)

    def _elegir(self):
        if self.tau > self.N - 2:
            a = np.random.choice(self.U, p=np.full(self.U, 1.0 / self.U))
        else:
            p = softmax(-self.precision_accion * (self.G[self.tau] @ self.qs))
            a = np.random.choice(self.U, p=p)
        self.accion = int(a)
        return self.accion

    def paso(self, obs, aprender=True):
        """Inferir el estado, aprender B con la transición anterior y elegir la acción."""
        qs_prev = self.qs
        self.qs = np.zeros(self.S)
        self.qs[obs] = 1.0   # con A = identidad la observación revela el estado
        if aprender and self.tau > 0:
            self.pB[:, :, self.accion] += np.outer(self.qs, qs_prev)
            self.B[:, :, self.accion] = self.pB[:, :, self.accion] / self.pB[:, :, self.accion].sum(axis=0)
        a = self._elegir()
        self.tau += 1
        return a

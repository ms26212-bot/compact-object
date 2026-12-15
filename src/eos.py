class PolytropeEOS:
    def __init__(self, K, gamma):
        self.K = K
        self.gamma = gamma

    def pressure(self, rho):
        if rho <= 0:
            return 0.0
        return self.K * (rho ** self.gamma)

    def rest_mass_density(self, P):
        if P <= 0:
            return 0.0
        return (P / self.K) ** (1.0 / self.gamma)

    def energy_density(self, P):
        if P <= 0:
            return 0.0
        rho = self.rest_mass_density(P)
        return rho + P / (self.gamma - 1.0)
"""Non-musical noise events for a synthetic audio and caption retrieval experiment.

Everything stays in memory. All four potential scenes for a source share their
carrier noise. The independent sampling unit is the source ID.
"""
from dataclasses import dataclass

import numpy as np
from scipy.special import expit
from scipy.optimize import minimize

RATE = 8000
N = 256
BANDS = ((8,32),(40,64),(72,96),(104,128))
CAPTIONS = ("rustle before hiss", "hiss before rustle")
TEMP = .25


@dataclass(frozen=True)
class Bank:
    carrier: np.ndarray
    jitter: np.ndarray
    z: np.ndarray
    match: np.ndarray

    def channel(self, probability):
        return self.z * np.where(self.match < probability, 1, -1)

    def render(self, channel):
        """Generate two consecutive 32 ms noise bursts, sampled at 8 kHz."""
        if channel.shape != self.z.shape or not np.isin(channel,[-1,1]).all():
            raise ValueError("one +/-1 recorder code per source")
        code = np.column_stack((self.z,-self.z))
        gains = np.stack((.32*code, -.32*code,
                          np.broadcast_to(1.0*channel[:,None],code.shape),
                          np.broadcast_to(-1.0*channel[:,None],code.shape)),axis=-1)
        log_power = gains + self.jitter
        spectrum = np.zeros_like(self.carrier)
        for j,(lo,hi) in enumerate(BANDS):
            spectrum[:,:,lo:hi] = self.carrier[:,:,lo:hi]*np.exp(log_power[:,:,j,None]/2)
        return np.fft.irfft(spectrum,n=N,axis=-1,norm='ortho')


def bank(seed,n):
    rng = np.random.default_rng(seed)
    white = rng.normal(size=(n,2,N))
    carrier = np.fft.rfft(white,axis=-1,norm='ortho')
    return Bank(carrier,rng.normal(size=(n,2,4),scale=.52),rng.choice([-1,1],n),rng.random(n))


def energies(x):
    power = np.abs(np.fft.rfft(x,axis=-1,norm='ortho'))**2
    return np.stack([power[...,lo:hi].sum(-1)*2 for lo,hi in BANDS],axis=-1)


def features(x):
    h = np.log(energies(x))
    return np.column_stack([(h[:,0,0]-h[:,0,1]-h[:,1,0]+h[:,1,1])/4,
                            (h[:,:,2]-h[:,:,3]).mean(1)/2])


def margin(v,z,temp=TEMP):
    return np.sqrt(2)*z*v/(temp*np.hypot(1.,v))


def fit(X,z,temp=TEMP,reg=.04):
    def objective(w):
        v = X@w
        m = margin(v,z,temp)
        cost = np.logaddexp(0,-m).mean()+reg*(w@w)/2
        dv = -expit(-m)*np.sqrt(2)*z/(temp*np.hypot(1.,v)**3)
        return cost, X.T@dv/len(z)+reg*w
    res = minimize(objective,np.zeros(2),jac=True,method='BFGS',tol=1e-8)
    if np.linalg.norm(res.jac)>1e-6:
        raise RuntimeError(res.message)
    return res.x

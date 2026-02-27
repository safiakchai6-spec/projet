import numpy as np
import matplotlib.pyplot as plt
from scipy.optimize import curve_fit

R = 8.314
T = np.array([293,303,313,323])
labels = ['293K','303K','313K','323K']
fichier= ["données.csv","tab2.csv"]

def o1(t,k): return 1-np.exp(-k*t) #je reporte mes équations d'o1 et o2#
def o2(t,k): return (k*t)/(1+k*t)

def analyse(fichier):

    data = np.loadtxt(fichier, skiprows=1) #permet de lire mes données#
    t, X = data[:,0], data[:,1:] # colonne de temps et concentration#
    r1,r2,k1,k2 = [],[],[],[] # permet de stocker les R^2 et constantes#

    for i in range(X.shape[1]): #[1]->traite chaque temperature une par une#

        p1,_ = curve_fit(o1,t,X[:,i]) #On ajuste le modèle#
        p2,_ = curve_fit(o2,t,X[:,i]) #Python cherche le k optimal#

        y1,y2 = o1(t,p1[0]), o2(t,p2[0])

        r1.append(1-np.sum((X[:,i]-y1)**2)/np.sum((X[:,i]-np.mean(X[:,i]))**2)) # pr calculer le R^2#
        r2.append(1-np.sum((X[:,i]-y2)**2)/np.sum((X[:,i]-np.mean(X[:,i]))**2))

        k1.append(p1[0]); k2.append(p2[0]) #stockage des constantes#

    ordre = 1 if np.mean(r1)>np.mean(r2) else 2 # comparaison des R^2#
    print(f"{fichier} : réaction d'ordre {ordre}")

    k = np.array(k1 if ordre==1 else k2)

    t12 = np.log(2)/k if ordre==1 else 1/k #calul du temps de demi reaction#
    for i,v in enumerate(t12):
        print(fichier, labels[i],"t1/2 =",round(v,4))
  
    plt.figure()
    for i in range(X.shape[1]):
        p,_ = curve_fit(o1 if ordre==1 else o2,t,X[:,i]) #On ajuste uniquement le modèle retenu#
        y = (o1 if ordre==1 else o2)(t,p[0]) 
        plt.scatter(t,X[:,i]) #point exp#
        plt.plot(t,y,label=labels[i])
    plt.xscale("log") #pour mieux observer les courbes#
    plt.legend(); plt.grid(); plt.title(f"{fichier} — Ordre {ordre}")
    plt.show()

    ln_k = np.log(k); inv_T = 1/T #loi d'Arrhenius#
    p,_ = curve_fit(lambda x,a,b:a*x+b,inv_T,ln_k) # droite y=ax+b pente=Ea#
    Ea = -p[0]*R
    return inv_T, ln_k, p[0], p[1], Ea, ordre #permet de comparer les graphes#

inv1,ln1,a1,b1,Ea1,ordre1 = analyse(fichier[0])
inv2,ln2,a2,b2,Ea2,ordre2 = analyse(fichier[1])

plt.figure()
plt.scatter(inv1,ln1)
plt.plot(inv1,a1*inv1+b1,label=f"F1 Ordre {ordre1} Ea={Ea1:.1f}")
plt.scatter(inv2,ln2)
plt.plot(inv2,a2*inv2+b2,label=f"F2 Ordre {ordre2} Ea={Ea2:.1f}")
plt.xscale("log")
plt.legend(); plt.grid(); plt.title("Arrhenius")
plt.show()

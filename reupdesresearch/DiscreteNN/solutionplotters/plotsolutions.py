import matplotlib.pyplot as plt
import numpy as np 
import tensorflow as tf

#model = tf.keras.models.load_model("1st_NN.keras") #import the model
#make predictions and compare to the real solutions

#allen-cahn solution
#data = np.load("allen_cahn_diff0_0001.npz")
#x = data["x"]
#t = data["t"]
#u = data["u"]

#print("x values:", x)
#print("first snapshot:", u[0])
#print("middle snapshot:", u[20])
#print("final snapshot:", u[40])

#plt.figure()
#plt.plot(x, u[0], "b-")
#plt.plot(x, u[20], "g-")
#plt.plot(x, u[40], "r-")
#plt.xlabel("x")
#plt.ylabel("u(x, 0.1)")
#plt.show()

#save the code of the neural network -- done, save the model
#fix initial data -- done, still need to check for pbc
#export nn -- done, load the model 


#simpler equation, heat equation periodic linear -- missing, change the pde to a linear simpler equation
#linear cases before allen cahn -- test the model for many linear pdes 
#create better plotting for the approx solutions

#heat equation solution
data = np.load("../data/heat_equation_data0_1.npz")
x = data["x"]
t = data["t"]
u = data["u"]

j = 4

plt.figure()
for i in range(0, len(t), 10):
    plt.plot(x, u[i], label=f"t={t[i]:.2f}")

plt.title("Heat Equation Evolution (D=0.1)")
plt.xlabel("x")
plt.ylabel("u")
plt.legend()
plt.grid(True)
plt.show()

t1 = np.full_like(x, t[j])
x_test = np.stack([x, t1], axis=1)

xtest = np.linspace(-0.996, 0.996, 512)[:, None]
ttest = np.full_like(xtest, 0.1)  # Must match x1[:, 1]

xstar = np.hstack([xtest, ttest]) #correct initial data

heatmodel = tf.keras.models.load_model("../NeuralNetworks/heat_NNnew.h5")

#u_pred = heatmodel.predict(x_test)
u_pred = heatmodel.predict(xstar)
print(u_pred[-1])

rel_error = np.linalg.norm(u_pred.flatten() - u[j].flatten(), 2) / np.linalg.norm(u[j].flatten(), 2)
print("Relative L2 error:", rel_error)

plt.figure()
plt.plot(x, u[j], "g-", label=f"real")
plt.plot(x, u_pred, "b-", label=f"approx")
plt.title(f"Real vs model @ t = {t[j]}")
plt.xlabel("x")
plt.ylabel("u")
plt.grid(True)
plt.show()

#todo: lower q, make NN deeper, figure out whats wrong with the NN approx. solution, check no term in the error stays large

#for next meeting read cluster documentation, implement collocation point approach for heat equation
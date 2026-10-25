# COMP 3105 Assignment 2
# Carleton University
# NOTE: This is a sample script to show you how your functions will be called. 
#       You can use this script to visualize your models once you finish your code. 
#       This script is not meant to be thorough (it does not call all your functions).
#       We will use a different script to test your code. 
import YourName.A2codes as A2codes
from A2helpers import plotModel, plotAdjModel, plotDualModel, polyKernel, generateData, linearKernel, gaussKernel
import numpy as np
import os
import time


def _plotCls():

	n = 100
	lamb = 0.01
	gen_model = 1
	kernel_func = lambda X1, X2: polyKernel(X1, X2, 3)

	# Generate data
	Xtrain, ytrain = generateData(n=n, gen_model=gen_model)

	#print(Xtrain.shape, ytrain.shape)

	# Learn and plot results
	# Primal
	w, w0 = A2codes.minHinge(Xtrain, ytrain, lamb)
	plotModel(Xtrain, ytrain, w, w0, A2codes.classify)
	# Adjoint
	a, a0 = A2codes.adjHinge(Xtrain, ytrain, lamb, kernel_func)
	plotAdjModel(Xtrain, ytrain, a, a0, kernel_func, A2codes.adjClassify)
	# Dual
	a, b = A2codes.dualHinge(Xtrain, ytrain, lamb, kernel_func)
	plotDualModel(Xtrain, ytrain, a, b, lamb, kernel_func, A2codes.dualClassify)


if __name__ == "__main__":
	'''
	test = np.array(([1,2,3],[4,5,6],[7,8,9],[10,11,12]))
	testw = np.array(([0,0,0]))
	testw0 = 0
	print(test.shape, testw.shape)
	print(test, testw, testw0)
	print(A2codes.classify(test,testw,testw0))
	'''
	'''
	train_acc, test_acc = A2codes.synExperimentsKernel()

	print("\nTraining Accuracies:")
	print(train_acc)
	print("\nTest Accuracies:")
	print(test_acc)'''

	print("----------- Running q3c -----------\n")

	start_time = time.perf_counter()

	current_dir = os.getcwd()
	print("Directory: ", current_dir,"\n")

	lamb_list = [0.1, 0.01]
	kernel_list = [
		lambda X1, X2 : linearKernel(X1, X2), 
		lambda X1, X2 : polyKernel(X1, X2, 3), 
		lambda X1, X2 : gaussKernel(X1, X2, 1.0)
		]

	cv_acc, best_lamb, best_kernel = A2codes.cvMnist(current_dir, lamb_list, kernel_list)

	print(cv_acc)
	print("Best Lambda: ", best_lamb)
	print("Best Kernel Index: ", kernel_list.index(best_kernel))

	end_time = time.perf_counter()
	execution_time = end_time - start_time
	print(f"\nQ3c Took: {execution_time:.4f} seconds")

	print("\n\n --------------- Running q1d -----------------\n")

	start_time = time.perf_counter()

	train_acc, test_acc = A2codes.synExperimentsRegularize()

	print(train_acc)
	print(test_acc)

	end_time = time.perf_counter()
	execution_time = end_time - start_time
	print(f"\nQ1d Took: {execution_time:.4f} seconds")
	
	print("\n\n --------------- Running q2d -----------------\n")


	start_time = time.perf_counter()
	
	train_acc, test_acc = A2codes.synExperimentsKernel()
	
	print(train_acc)
	print(test_acc)
	
	end_time = time.perf_counter()
	execution_time = end_time - start_time
	print(f"\nQ2d Took: {execution_time:.4f} seconds")

	_plotCls()

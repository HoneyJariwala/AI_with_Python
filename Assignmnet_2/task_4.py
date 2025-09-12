import numpy as np
A = np.array([[1,2,3],[0,1,4],[5,6,0]])
A_inv = np.linalg.inv(A)
ans_1 = np.dot(A, A_inv)
ans_2 = np.dot(A, A_inv)
print("product of A and inv_A\n", ans_1)
print("product of A and A_inv\n", ans_2)
from collections import deque

def BIP(R_original_list: list, R_other_list: list, beta = 0.5):
    # print(len(R_original_list))
    R_original: deque = deque(R_original_list.copy())
    R_other: list[deque] = [deque(oth.copy()) for oth in R_other_list]
    final_result = []

    # print(beta)

    m = int(10 * beta)
    # print(len(R_original))
    for i in range(m):
        if len(R_original) > 0:
            final_result.append(R_original.popleft())

    for i in range(m, 10):
        l = len(R_other)
        curr_queue = R_other[(i-m)%l]
        while len(curr_queue) > 0 and curr_queue[0] in final_result:
            curr_queue.popleft()

        if len(curr_queue) > 0:
            final_result.append(curr_queue.popleft())
        elif len(R_original) > 0:
                final_result.append(R_original.popleft())


    # if(len(final_result) < min(10, len(R_original_list))):
    #     raise Exception("Incorrect result set")
    
    # if(len(final_result) < 10):
    #     print("beta: ", beta, end=" ")
    #     print("Warning: Less than 10 results", end=" ")
    #     print("len R_original: ", len(R_original_list), end=" ")
    #     print("no of results: ", len(final_result))

    return final_result
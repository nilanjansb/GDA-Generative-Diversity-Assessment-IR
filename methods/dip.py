from collections import deque

def DIP(R_original_list: list, R_other_list: list, delta=1):
    R_original: deque = deque(R_original_list.copy())
    R_other: list[deque] = [deque(oth.copy()) for oth in R_other_list]
    final_result = []

    while len(final_result) < 10 and len(R_original) > 0:

        for i in range(delta):
            final_result.append(R_original.popleft())

        for other in R_other:
            for i in range(delta):
                # other is not copy, but orginal object. so modifying object
                # will modify also R_other.
                while len(other) > 0 and other[0] in final_result:
                    other.popleft()

                if len(other) > 0:
                    final_result.append(other.popleft())
                elif len(R_original) > 0:
                    final_result.append(R_original.popleft())


    if(len(final_result) < min(10, len(R_original_list))):
        raise Exception("Incorrect result set")
    
    return final_result
          

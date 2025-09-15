'''
Written by @MineQihang
'''

class GPU:
    def __init__(self, rank, size):
        self.rank = rank
        self.size = size
        self.buffers = {
            "input": [0] * size,
            "output": [0] * size,
            "scratch": [0] * size
        }
        self.next_tb = 0
        self.tbs = dict()
    
    def put_send_step(self, recv_rank, ch=0):
        if (-1, recv_rank, ch) not in self.tbs:
            self.tbs[(-1, recv_rank, ch)] = self.next_tb
            self.next_tb += 1
        return self.tbs[(-1, recv_rank, ch)]

    def put_recv_step(self, send_rank, ch=0):
        if (send_rank, -1, ch) not in self.tbs:
            self.tbs[(send_rank, -1, ch)] = self.next_tb
            self.next_tb += 1
        return self.tbs[(send_rank, -1, ch)]

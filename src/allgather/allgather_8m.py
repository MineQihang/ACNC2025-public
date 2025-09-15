'''
Written by @MineQihang
'''
import argparse
from msccl.language import *
from msccl.topologies import *
from msccl.language.collectives import AllGather

from utils import *


GPUS_PER_NODE = 8
NUM_GPUS = 128
PROTOCOL = "Simple"


def allgather_8m(size, protocol):
    topology = fully_connected(size)
    collective = AllGather(size, 1, False)
    with MSCCLProgram(f"allgather_8m", topology, collective, 1,
         protocol=protocol, threadblock_policy=ThreadblockPolicy.manual):
        gpus = [GPU(i, size) for i in range(size)]
        node_num = size // GPUS_PER_NODE

        # intranode gather (P2P)
        for machine in range(0, node_num):
            for i in range(GPUS_PER_NODE):
                channel = 1
                for j in range(GPUS_PER_NODE):
                    rank = i + machine * GPUS_PER_NODE
                    next_rank = j + machine * GPUS_PER_NODE
                    index = i + machine * GPUS_PER_NODE
                    sendtb = gpus[rank].put_send_step(next_rank)
                    recvtb = gpus[next_rank].put_recv_step(rank)
                    c = chunk(rank, Buffer.input, 0, size=1)
                    c = c.copy(next_rank, Buffer.output, index, sendtb=sendtb, recvtb=recvtb, ch=0)
                    channel += 1
        
        # internode dispatch
        for machine in range(0, node_num):
            i = machine % GPUS_PER_NODE
            for next_machine in range(0, node_num):
                if machine == next_machine:
                    i = (i + 1) % GPUS_PER_NODE
                    continue
                index = machine * GPUS_PER_NODE
                rank = machine * GPUS_PER_NODE + i
                next_rank = next_machine * GPUS_PER_NODE + i
                c = chunk(rank, Buffer.output, index, size=GPUS_PER_NODE)
                sendtb = gpus[rank].put_send_step(next_rank)
                recvtb = gpus[next_rank].put_recv_step(rank)
                c = c.copy(next_rank, Buffer.output, index, sendtb=sendtb, recvtb=recvtb, ch=0)

                # intranode gather (p2p)
                channel = 1
                for k in range(0, GPUS_PER_NODE):
                    if i == k:
                        continue
                    next_rank_ = next_machine * GPUS_PER_NODE + k
                    c = chunk(next_rank, Buffer.output, index, size=GPUS_PER_NODE)
                    sendtb = gpus[next_rank].put_send_step(next_rank_)
                    recvtb = gpus[next_rank_].put_recv_step(next_rank)
                    c = c.copy(next_rank_, Buffer.output, index, sendtb=sendtb, recvtb=recvtb, ch=0)
                    channel += 1
                i = (i + 1) % GPUS_PER_NODE

        XML()
        # Check()




if __name__ == '__main__':
    allgather_8m(size=NUM_GPUS, protocol=PROTOCOL)
